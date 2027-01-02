//! Integration tests for HTTP liveness/readiness probes (`/livez`, `/readyz`)
//! and optional OpenTelemetry OTLP trace export (issue #3524).

#[path = "http_probes_and_otel/collectors.rs"]
mod collectors;
use crate::common;

use std::net::SocketAddr;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use turbo_kserve::AuthConfig;
use turbo_kserve::config::{BatchingConfig, DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::otel::proto::{Span, any_value};
use turbo_kserve::otel::{OtlpConfig, OtlpProtocol};
use turbo_kserve::proto::model_infer_request::InferInputTensor;
use turbo_kserve::proto::{InferTensorContents, ModelInferRequest, ModelReadyRequest, ServerReadyRequest};
use turbo_kserve::{Serve, Server};

use collectors::{start_otlp_grpc_collector, start_otlp_http_collector};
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
        for bad in ["model=", "model", "model=bad%ZZ", "model=%FF"] {
            let (st, _, body) = http_raw(addr, "GET", &format!("/readyz?{bad}")).await;
            assert_eq!((st, body.as_str()), (503, "not ready\n"), "{bad}");
        }
        // HEAD returns the GET body's length and no bytes; POST returns 405.
        let (st, head, body) = http_raw(addr, "HEAD", "/livez").await;
        assert_eq!((st, body.as_str()), (200, ""));
        assert!(head.to_ascii_lowercase().contains("content-length: 3"), "{head}");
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

fn metric_samples<'a>(body: &'a str, name: &str) -> Vec<&'a str> {
    body.lines().filter(|line| line.starts_with(name) && line[name.len()..].starts_with(['{', ' '])).collect()
}

/// `/livez` and `/readyz` are not model calls: they do not move RPC or
/// session counters, on either listener, and they do not need a token.
#[tokio::test]
async fn probes_are_not_model_calls_and_need_no_token() {
    let auth = AuthConfig::from_tokens(["secret-token"], ["admin-token"]).unwrap();
    let serve = Serve {
        auth: Some(auth),
        metrics_listen: Some("127.0.0.1:0".parse().unwrap()),
        http_listen: Some("127.0.0.1:0".parse().unwrap()),
        ..Serve::default()
    };
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![model_cfg()], MAX, serve).await.unwrap();
    s.load().await.unwrap();
    let metrics = s.metrics_addr().unwrap();
    let http = s.http_addr().unwrap();
    let before = http_raw(metrics, "GET", "/metrics").await.2;
    for addr in [metrics, http] {
        let (st, _, body) = http_raw(addr, "GET", "/livez").await;
        assert_eq!((st, body.as_str()), (200, "ok\n"));
        let (st, _, body) = http_raw(addr, "GET", "/readyz").await;
        assert_eq!((st, body.as_str()), (200, "ready\n"));
    }
    let after = http_raw(metrics, "GET", "/metrics").await.2;
    assert_eq!(
        metric_samples(&before, "turbo_kserve_rpc_requests_total"),
        metric_samples(&after, "turbo_kserve_rpc_requests_total")
    );
    assert_eq!(
        metric_samples(&before, "turbo_kserve_model_session_requests_total"),
        metric_samples(&after, "turbo_kserve_model_session_requests_total")
    );
    // The API path still demands a token. The probes above did not send one.
    let (st, _, _) = http_raw(http, "POST", turbo_kserve::edge::EMBEDDINGS).await;
    assert_eq!(st, 401);
    s.stop().await;
}

/// A collector that refuses connections does not fail an inference that
/// would otherwise succeed. Export stays off until an endpoint is set
/// (`OtlpConfig::resolve` returns `None`).
#[tokio::test]
async fn a_bad_otlp_endpoint_does_not_fail_inference() {
    let otlp = OtlpConfig {
        endpoint: "http://127.0.0.1:1".into(),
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
    c.model_infer(texts_req(NAME, &[b"hello"])).await.unwrap();
    s.stop().await;
}

fn bytes_input(name: &str, rows: &[&str]) -> InferInputTensor {
    InferInputTensor {
        name: name.into(),
        datatype: "BYTES".into(),
        shape: vec![rows.len() as i64],
        parameters: Default::default(),
        contents: Some(InferTensorContents {
            bytes_contents: rows.iter().map(|row| row.as_bytes().to_vec()).collect(),
            ..Default::default()
        }),
    }
}

fn trace_bytes(hex_str: &str) -> Vec<u8> {
    (0..hex_str.len() / 2).map(|i| u8::from_str_radix(&hex_str[2 * i..2 * i + 2], 16).unwrap()).collect()
}

fn server_by_trace<'a>(spans: &'a [Span], trace_hex: &str) -> &'a Span {
    let want = trace_bytes(trace_hex);
    spans
        .iter()
        .find(|sp| sp.name == "inference.GRPCInferenceService/ModelInfer" && sp.trace_id == want)
        .unwrap_or_else(|| panic!("missing server span for {trace_hex}"))
}

fn assert_phase_spans(spans: &[Span], server: &Span, batch: i64) {
    let mut queue = None;
    let mut session = None;
    for child_name in ["priority_queue_wait", "session_acquire", "tokenization", "device_execution", "result_encoding"]
    {
        let child = spans
            .iter()
            .find(|sp| sp.name == child_name && sp.parent_span_id == server.span_id)
            .unwrap_or_else(|| panic!("missing child span {child_name}"));
        assert_eq!(child.trace_id, server.trace_id);
        assert!(child.end_time_unix_nano >= child.start_time_unix_nano);
        match child_name {
            "priority_queue_wait" => queue = Some(child),
            "session_acquire" => session = Some(child),
            "device_execution" => {
                assert!(span_attr_str(child, "device.backend").is_some());
                assert!(span_attr_str(child, "device.name").is_some());
                assert_eq!(span_attr_int(child, "batch.size"), Some(batch));
            }
            _ => {}
        }
    }
    let (queue, session) = (queue.unwrap(), session.unwrap());
    // The queue span closes when the grant starts. They are not one interval twice.
    assert!(queue.end_time_unix_nano <= session.start_time_unix_nano);
}

/// Batched embed and direct rerank each export the five child spans.
/// An unsampled traceparent exports nothing.
#[tokio::test]
async fn batched_embed_and_rerank_export_child_spans_and_unsampled_is_dropped() {
    let (collector_addr, collected, collector_task) = start_otlp_http_collector().await;
    let rerank_bundle = common::make_rerank_bundle("PAIR_BERT");
    let rerank = ModelConfig {
        bundle: rerank_bundle.0.to_str().unwrap().to_string(),
        name: Some("rerank".into()),
        device: Device::Index(cpu()),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    };
    let otlp = OtlpConfig {
        endpoint: format!("http://{collector_addr}"),
        protocol: OtlpProtocol::HttpProtobuf,
        service_name: "turbo-kserve-test".into(),
    };
    let serve = Serve {
        otlp: Some(otlp),
        batching: vec![BatchingConfig {
            model: Some(NAME.into()),
            max_queue_delay_us: 5_000,
            ..BatchingConfig::default()
        }],
        ..Serve::default()
    };
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![model_cfg(), rerank], MAX, serve).await.unwrap();
    s.load().await.unwrap();
    let mut c = kserve(&s).await;

    let embed_trace = "11111111111111111111111111111111";
    let embed_parent = "2222222222222222";
    let sentinel = "SENTINEL_SECRET_PAYLOAD_3524";
    let mut embed = tonic::Request::new(texts_req(NAME, &[sentinel.as_bytes()]));
    embed.metadata_mut().insert("traceparent", format!("00-{embed_trace}-{embed_parent}-01").parse().unwrap());
    c.model_infer(embed).await.unwrap();

    let rerank_trace = "33333333333333333333333333333333";
    let rerank_parent = "4444444444444444";
    let mut rerank_req = tonic::Request::new(ModelInferRequest {
        model_name: "rerank".into(),
        inputs: vec![bytes_input("query", &[sentinel]), bytes_input("passages", &["a short passage"])],
        ..Default::default()
    });
    rerank_req.metadata_mut().insert("traceparent", format!("00-{rerank_trace}-{rerank_parent}-01").parse().unwrap());
    c.model_infer(rerank_req).await.unwrap();

    let dropped_trace = "55555555555555555555555555555555";
    let dropped_parent = "6666666666666666";
    let mut dropped = tonic::Request::new(texts_req(NAME, &[b"still served"]));
    dropped.metadata_mut().insert("traceparent", format!("00-{dropped_trace}-{dropped_parent}-00").parse().unwrap());
    c.model_infer(dropped).await.unwrap();

    s.stop().await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    collector_task.abort();

    let spans = collected.lock().unwrap().clone();
    for span in &spans {
        for kv in &span.attributes {
            if let Some(any_value::Value::StringValue(v)) = kv.value.as_ref().and_then(|v| v.value.as_ref()) {
                assert!(!v.contains(sentinel), "sentinel leaked in attr {}: {v}", kv.key);
            }
        }
        if let Some(st) = &span.status {
            assert!(!st.message.contains(sentinel), "sentinel in span status");
        }
    }
    let embed_server = server_by_trace(&spans, embed_trace);
    assert_phase_spans(&spans, embed_server, 1);
    let queue =
        spans.iter().find(|sp| sp.name == "priority_queue_wait" && sp.parent_span_id == embed_server.span_id).unwrap();
    assert!(queue.end_time_unix_nano - queue.start_time_unix_nano >= 1_000_000, "batched queue wait was not timed");
    assert_phase_spans(&spans, server_by_trace(&spans, rerank_trace), 1);
    assert!(spans.iter().all(|sp| sp.trace_id != trace_bytes(dropped_trace)), "unsampled trace was exported");
}

/// A direct extractive QA call exports the five child spans, with the
/// window count on the device span.
#[tokio::test]
async fn extractive_qa_exports_child_spans() {
    let (collector_addr, collected, collector_task) = start_otlp_http_collector().await;
    let qa_bundle = common::make_qa_bundle();
    let qa = ModelConfig {
        bundle: qa_bundle.0.to_str().unwrap().to_string(),
        name: Some("qa".into()),
        device: Device::Index(cpu()),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    };
    let otlp = OtlpConfig {
        endpoint: format!("http://{collector_addr}"),
        protocol: OtlpProtocol::HttpProtobuf,
        service_name: "turbo-kserve-test".into(),
    };
    let serve = Serve { otlp: Some(otlp), ..Serve::default() };
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![qa], MAX, serve).await.unwrap();
    s.load().await.unwrap();
    let mut c = kserve(&s).await;

    let trace = "77777777777777777777777777777777";
    let mut req = tonic::Request::new(ModelInferRequest {
        model_name: "qa".into(),
        inputs: vec![
            bytes_input("question", &["What does the tiny encoder test?"]),
            bytes_input("context", &["The tiny encoder tests extractive question answering spans."]),
        ],
        ..Default::default()
    });
    req.metadata_mut().insert("traceparent", format!("00-{trace}-8888888888888888-01").parse().unwrap());
    c.model_infer(req).await.unwrap();

    s.stop().await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    collector_task.abort();

    let spans = collected.lock().unwrap().clone();
    let server = server_by_trace(&spans, trace);
    assert_phase_spans(&spans, server, 1);
    // The decode and the reply are encoded after the device run ends.
    let child = |name: &str| spans.iter().find(|sp| sp.name == name && sp.parent_span_id == server.span_id).unwrap();
    assert!(child("tokenization").end_time_unix_nano <= child("device_execution").start_time_unix_nano);
    assert!(child("device_execution").end_time_unix_nano <= child("result_encoding").start_time_unix_nano);
}

async fn http_post_json(addr: SocketAddr, path: &str, traceparent: &str, json_body: &str) -> u16 {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\ntraceparent: {traceparent}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json_body}",
        json_body.len()
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let text = String::from_utf8(raw).unwrap();
    text.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap()
}

#[tokio::test]
async fn otlp_grpc_exports_spans_and_http_listen_propagates_traceparent() {
    let https_grpc = OtlpConfig {
        endpoint: "https://127.0.0.1:4317".into(),
        protocol: OtlpProtocol::Grpc,
        service_name: "turbo-kserve-test".into(),
    };
    let refused = match Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model_cfg()],
        MAX,
        Serve { otlp: Some(https_grpc), ..Serve::default() },
    )
    .await
    {
        Ok(_) => panic!("expected https:// OTLP/gRPC to be refused at startup"),
        Err(err) => err,
    };
    assert!(refused.contains("http://") && refused.contains("http/protobuf"), "{refused}");

    let (collector_addr, collected, collector_task) = start_otlp_grpc_collector().await;
    let otlp = OtlpConfig {
        endpoint: format!("http://{collector_addr}"),
        protocol: OtlpProtocol::Grpc,
        service_name: "turbo-kserve-grpc-test".into(),
    };
    let serve = Serve { otlp: Some(otlp), http_listen: Some("127.0.0.1:0".parse().unwrap()), ..Serve::default() };
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![model_cfg()], MAX, serve).await.unwrap();
    s.load().await.unwrap();
    let http_addr = s.http_addr().unwrap();
    let mut c = kserve(&s).await;

    let sentinel = "SENTINEL_GRPC_AND_HTTP_3524";
    let grpc_trace = "77777777777777777777777777777777";
    let grpc_parent = "8888888888888888";
    let mut req = tonic::Request::new(texts_req(NAME, &[sentinel.as_bytes()]));
    req.metadata_mut().insert("traceparent", format!("00-{grpc_trace}-{grpc_parent}-01").parse().unwrap());
    c.model_infer(req).await.unwrap();

    let http_trace = "99999999999999999999999999999999";
    let http_parent = "aaaaaaaaaaaaaaaa";
    let body = format!("{{\"model\":\"{NAME}\",\"input\":\"{sentinel}\"}}");
    let status =
        http_post_json(http_addr, turbo_kserve::edge::EMBEDDINGS, &format!("00-{http_trace}-{http_parent}-01"), &body)
            .await;
    assert_eq!(status, 200);

    s.stop().await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    collector_task.abort();

    let spans = collected.lock().unwrap().clone();
    for (trace_hex, parent_hex) in [(grpc_trace, grpc_parent), (http_trace, http_parent)] {
        let server = server_by_trace(&spans, trace_hex);
        assert_eq!(server.parent_span_id, trace_bytes(parent_hex));
        assert_phase_spans(&spans, server, 1);
    }
    for span in &spans {
        for kv in &span.attributes {
            if let Some(any_value::Value::StringValue(v)) = kv.value.as_ref().and_then(|v| v.value.as_ref()) {
                assert!(!v.contains(sentinel), "sentinel leaked in attr {}: {v}", kv.key);
            }
        }
    }
}
