//! Integration tests for HTTP liveness/readiness probes (`/livez`, `/readyz`)
//! and optional OpenTelemetry OTLP trace export (issue #3524).

mod common;

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use prost::Message;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use turbo_kserve::AuthConfig;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::otel::proto::{ExportTraceServiceRequest, Span, any_value};
use turbo_kserve::otel::{OtlpConfig, OtlpProtocol};
use turbo_kserve::proto::{ModelReadyRequest, ServerReadyRequest};
use turbo_kserve::{Serve, Server};

use common::{NAME, cpu, kserve, texts_req, tiny};

fn model_cfg() -> ModelConfig {
    ModelConfig {
        bundle: tiny().to_str().unwrap().to_string(),
        name: None,
        device: Device::Index(cpu()),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    }
}

async fn http_raw(addr: SocketAddr, method: &str, path: &str) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let text = String::from_utf8(raw).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").expect("HTTP response head");
    let status: u16 = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, head.to_owned(), body.to_owned())
}

#[tokio::test]
async fn livez_and_readyz_match_grpc_readiness_on_both_listeners_without_auth() {
    let auth = AuthConfig::from_tokens(["secret-token"], ["admin-token"]).unwrap();
    let serve = Serve {
        auth: Some(auth),
        metrics_listen: Some("127.0.0.1:0".parse().unwrap()),
        http_listen: Some("127.0.0.1:0".parse().unwrap()),
        ..Serve::default()
    };
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![model_cfg()], MAX, serve).await.unwrap();
    let m_addr = s.metrics_addr().unwrap();
    let h_addr = s.http_addr().unwrap();
    let mut c = kserve(&s).await;

    let check_grpc = |c: &mut common::Kserve| {
        let mut c = c.clone();
        async move {
            let mut sr = tonic::Request::new(ServerReadyRequest {});
            sr.metadata_mut().insert("authorization", "Bearer secret-token".parse().unwrap());
            let server_ready = c.server_ready(sr).await.unwrap().into_inner().ready;
            let mut mr = tonic::Request::new(ModelReadyRequest { name: NAME.into(), version: String::new() });
            mr.metadata_mut().insert("authorization", "Bearer secret-token".parse().unwrap());
            let model_ready = c.model_ready(mr).await.unwrap().into_inner().ready;
            (server_ready, model_ready)
        }
    };

    // Before load: ServerReady=false, ModelReady=false -> /livez=200, /readyz=503.
    assert_eq!(check_grpc(&mut c).await, (false, false));
    for addr in [m_addr, h_addr] {
        let (st, head, body) = http_raw(addr, "GET", "/livez").await;
        assert_eq!((st, body.as_str()), (200, "ok\n"));
        assert!(head.to_ascii_lowercase().contains("text/plain"));
        let (st, _, body) = http_raw(addr, "GET", "/readyz").await;
        assert_eq!((st, body.as_str()), (503, "not ready\n"));
        let (st, _, body) = http_raw(addr, "GET", &format!("/readyz?model={NAME}")).await;
        assert_eq!((st, body.as_str()), (503, "not ready\n"));
        assert!(!body.contains(NAME), "probe must not leak model name");
    }

    // After load: ServerReady=true, ModelReady=true -> /readyz=200, unknown model=503.
    s.load().await.unwrap();
    assert_eq!(check_grpc(&mut c).await, (true, true));
    for addr in [m_addr, h_addr] {
        let (st, _, body) = http_raw(addr, "GET", "/livez").await;
        assert_eq!((st, body.as_str()), (200, "ok\n"));
        let (st, _, body) = http_raw(addr, "GET", "/readyz").await;
        assert_eq!((st, body.as_str()), (200, "ready\n"));
        let (st, _, body) = http_raw(addr, "GET", &format!("/readyz?model={NAME}")).await;
        assert_eq!((st, body.as_str()), (200, "ready\n"));
        let (st, _, body) = http_raw(addr, "GET", "/readyz?model=unknown").await;
        assert_eq!((st, body.as_str()), (503, "not ready\n"));
        // HEAD returns headers with empty body; POST returns 405.
        let (st, _, body) = http_raw(addr, "HEAD", "/readyz").await;
        assert_eq!((st, body.as_str()), (200, ""));
        let (st, _, _) = http_raw(addr, "POST", "/readyz").await;
        assert_eq!(st, 405);
    }

    // During drain: ServerReady=false, ModelReady=false -> /livez=200, /readyz=503.
    s.drain();
    assert_eq!(check_grpc(&mut c).await, (false, false));
    for addr in [m_addr, h_addr] {
        let (st, _, body) = http_raw(addr, "GET", "/livez").await;
        assert_eq!((st, body.as_str()), (200, "ok\n"));
        let (st, _, body) = http_raw(addr, "GET", "/readyz").await;
        assert_eq!((st, body.as_str()), (503, "not ready\n"));
        let (st, _, body) = http_raw(addr, "GET", &format!("/readyz?model={NAME}")).await;
        assert_eq!((st, body.as_str()), (503, "not ready\n"));
    }

    s.stop().await;
}

/// Minimal in-process OTLP/HTTP protobuf collector stand-in.
async fn start_otlp_http_collector() -> (SocketAddr, Arc<Mutex<Vec<Span>>>, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let collected: Arc<Mutex<Vec<Span>>> = Arc::new(Mutex::new(Vec::new()));
    let store = Arc::clone(&collected);
    let task = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let store = Arc::clone(&store);
            tokio::spawn(async move {
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let mut content_len = None;
                let mut body_start = None;
                loop {
                    let n = match stream.read(&mut buf).await {
                        Ok(n) if n > 0 => n,
                        _ => break,
                    };
                    raw.extend_from_slice(&buf[..n]);
                    if body_start.is_none()
                        && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        let head = std::str::from_utf8(&raw[..pos]).unwrap_or("");
                        for line in head.lines().skip(1) {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                            {
                                content_len = v.trim().parse::<usize>().ok();
                            }
                        }
                        body_start = Some(pos + 4);
                    }
                    if let (Some(start), Some(len)) = (body_start, content_len)
                        && raw.len() >= start + len
                    {
                        let req = ExportTraceServiceRequest::decode(&raw[start..start + len]).unwrap();
                        let mut guard = store.lock().unwrap();
                        for rs in req.resource_spans {
                            for ss in rs.scope_spans {
                                guard.extend(ss.spans);
                            }
                        }
                        break;
                    }
                }
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
            });
        }
    });
    (addr, collected, task)
}

fn span_attr_str<'a>(span: &'a Span, key: &str) -> Option<&'a str> {
    span.attributes.iter().find(|kv| kv.key == key).and_then(|kv| match kv.value.as_ref()?.value.as_ref()? {
        any_value::Value::StringValue(s) => Some(s.as_str()),
        _ => None,
    })
}

fn span_attr_int(span: &Span, key: &str) -> Option<i64> {
    span.attributes.iter().find(|kv| kv.key == key).and_then(|kv| match kv.value.as_ref()?.value.as_ref()? {
        any_value::Value::IntValue(i) => Some(*i),
        _ => None,
    })
}

#[tokio::test]
async fn otlp_http_exports_model_infer_spans_with_traceparent_and_no_request_text() {
    let (collector_addr, collected, collector_task) = start_otlp_http_collector().await;
    let otlp = OtlpConfig {
        endpoint: format!("http://{collector_addr}"),
        protocol: OtlpProtocol::HttpProtobuf,
        service_name: "turbo-kserve-test".into(),
    };
    let s = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model_cfg()],
        MAX,
        Serve { otlp: Some(otlp), ..Serve::default() },
    )
    .await
    .unwrap();
    s.load().await.unwrap();
    let mut c = kserve(&s).await;

    let sentinel = "SENTINEL_SECRET_PAYLOAD_3524";
    let trace_hex = "4bf92f3577b34da6a3ce929d0e0e4736";
    let parent_hex = "00f067aa0ba902b7";
    let mut req = tonic::Request::new(texts_req(NAME, &[sentinel.as_bytes()]));
    req.metadata_mut().insert("traceparent", format!("00-{trace_hex}-{parent_hex}-01").parse().unwrap());
    c.model_infer(req).await.unwrap();

    // Also trigger a failure to verify turbo.code attribute on error spans.
    let mut bad = tonic::Request::new(texts_req("no-such-model", &[sentinel.as_bytes()]));
    bad.metadata_mut().insert("traceparent", format!("00-{trace_hex}-{parent_hex}-01").parse().unwrap());
    assert!(c.model_infer(bad).await.is_err());

    // Stop server to flush exporter cleanly.
    s.stop().await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    collector_task.abort();

    let spans = collected.lock().unwrap().clone();
    assert!(!spans.is_empty(), "expected exported spans");

    let want_trace: Vec<u8> = (0..16).map(|i| u8::from_str_radix(&trace_hex[2 * i..2 * i + 2], 16).unwrap()).collect();
    let want_parent: Vec<u8> = (0..8).map(|i| u8::from_str_radix(&parent_hex[2 * i..2 * i + 2], 16).unwrap()).collect();

    // No sentinel text may appear anywhere in any exported span.
    for span in &spans {
        assert!(!span.name.contains(sentinel), "sentinel in span name");
        if let Some(st) = &span.status {
            assert!(!st.message.contains(sentinel), "sentinel in span status");
        }
        for kv in &span.attributes {
            assert!(!kv.key.contains(sentinel), "sentinel in attr key");
            if let Some(any_value::Value::StringValue(v)) = kv.value.as_ref().and_then(|v| v.value.as_ref()) {
                assert!(!v.contains(sentinel), "sentinel leaked in attr {}: {v}", kv.key);
            }
        }
    }

    let ok_server = spans
        .iter()
        .find(|sp| sp.name == "inference.GRPCInferenceService/ModelInfer" && sp.status.is_none())
        .expect("server span for successful ModelInfer");
    assert_eq!(ok_server.trace_id, want_trace);
    assert_eq!(ok_server.parent_span_id, want_parent);
    assert_eq!(span_attr_str(ok_server, "model.name"), Some(NAME));
    assert!(span_attr_str(ok_server, "model.revision").is_some());
    assert_eq!(span_attr_str(ok_server, "device.backend"), Some("cpu"));
    assert!(span_attr_str(ok_server, "device.precision").is_some());

    for child_name in ["priority_queue_wait", "session_acquire", "tokenization", "device_execution", "result_encoding"]
    {
        let child = spans
            .iter()
            .find(|sp| sp.name == child_name && sp.parent_span_id == ok_server.span_id)
            .unwrap_or_else(|| panic!("missing child span {child_name}"));
        assert_eq!(child.trace_id, want_trace);
        assert!(child.end_time_unix_nano >= child.start_time_unix_nano);
        if child_name == "device_execution" {
            assert_eq!(span_attr_str(child, "device.backend"), Some("cpu"));
            assert!(span_attr_str(child, "device.name").is_some());
            assert_eq!(span_attr_int(child, "batch.size"), Some(1));
        }
    }

    let err_server = spans
        .iter()
        .find(|sp| sp.name == "inference.GRPCInferenceService/ModelInfer" && sp.status.is_some())
        .expect("error server span");
    assert_eq!(err_server.trace_id, want_trace);
    assert_eq!(err_server.parent_span_id, want_parent);
    assert!(span_attr_str(err_server, "turbo.code").is_some(), "expected turbo.code on failure span");
}
