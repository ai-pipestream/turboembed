//! Background OTLP trace batch exporter over gRPC and HTTP/protobuf.

use std::time::Duration;

use prost::Message;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc;

use super::proto::{
    AnyValue, ExportTraceServiceRequest, ExportTraceServiceResponse, InstrumentationScope, KeyValue, Resource,
    ResourceSpans, STATUS_CODE_ERROR, ScopeSpans, Span, Status, any_value,
};
use super::{AttrVal, OtlpConfig, OtlpProtocol, SpanRecord};

const EXPORT_TIMEOUT: Duration = Duration::from_secs(5);
const FLUSH_INTERVAL: Duration = Duration::from_millis(200);
const MAX_BATCH: usize = 64;
const OTLP_GRPC_PATH: &str = "/opentelemetry.proto.collector.trace.v1.TraceService/Export";

pub(super) async fn run_exporter(config: OtlpConfig, mut rx: mpsc::Receiver<SpanRecord>) {
    let mut batch = Vec::with_capacity(MAX_BATCH);
    let mut ticker = tokio::time::interval(FLUSH_INTERVAL);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            maybe = rx.recv() => match maybe {
                Some(span) => {
                    batch.push(span);
                    while batch.len() < MAX_BATCH {
                        match rx.try_recv() {
                            Ok(s) => batch.push(s),
                            Err(_) => break,
                        }
                    }
                    if batch.len() >= MAX_BATCH {
                        flush(&config, &mut batch).await;
                    }
                }
                None => {
                    if !batch.is_empty() {
                        flush(&config, &mut batch).await;
                    }
                    break;
                }
            },
            _ = ticker.tick(), if !batch.is_empty() => {
                flush(&config, &mut batch).await;
            }
        }
    }
}

async fn flush(config: &OtlpConfig, batch: &mut Vec<SpanRecord>) {
    let req = build_request(&config.service_name, std::mem::take(batch));
    let _ = tokio::time::timeout(EXPORT_TIMEOUT, async {
        match config.protocol {
            OtlpProtocol::Grpc => send_grpc(&config.endpoint, req).await,
            OtlpProtocol::HttpProtobuf => send_http(&config.endpoint, req).await,
        }
    })
    .await;
}

fn build_request(service_name: &str, spans: Vec<SpanRecord>) -> ExportTraceServiceRequest {
    let proto_spans = spans
        .into_iter()
        .map(|s| Span {
            trace_id: s.trace_id.to_vec(),
            span_id: s.span_id.to_vec(),
            parent_span_id: s.parent_span_id.map_or_else(Vec::new, |p| p.to_vec()),
            name: s.name.to_owned(),
            kind: s.kind,
            start_time_unix_nano: s.start_unix_ns,
            end_time_unix_nano: s.end_unix_ns,
            attributes: s.attrs.into_iter().map(|(k, v)| kv(k, v)).collect(),
            status: s.error.map(|message| Status { message, code: STATUS_CODE_ERROR }),
        })
        .collect();
    ExportTraceServiceRequest {
        resource_spans: vec![ResourceSpans {
            resource: Some(Resource { attributes: vec![kv("service.name", AttrVal::Str(service_name.to_owned()))] }),
            scope_spans: vec![ScopeSpans {
                scope: Some(InstrumentationScope {
                    name: "turbo-kserve".to_owned(),
                    version: env!("CARGO_PKG_VERSION").to_owned(),
                }),
                spans: proto_spans,
            }],
        }],
    }
}

fn kv(key: &str, val: AttrVal) -> KeyValue {
    let value = match val {
        AttrVal::Str(s) => any_value::Value::StringValue(s),
        AttrVal::Int(i) => any_value::Value::IntValue(i),
        AttrVal::Bool(b) => any_value::Value::BoolValue(b),
    };
    KeyValue { key: key.to_owned(), value: Some(AnyValue { value: Some(value) }) }
}

async fn send_grpc(endpoint: &str, req: ExportTraceServiceRequest) -> Result<(), String> {
    let ep = tonic::transport::Endpoint::from_shared(endpoint.to_owned()).map_err(|e| e.to_string())?;
    let channel = ep.connect().await.map_err(|e| e.to_string())?;
    let mut client = tonic::client::Grpc::new(channel);
    client.ready().await.map_err(|e| e.to_string())?;
    let codec = tonic_prost::ProstCodec::<ExportTraceServiceRequest, ExportTraceServiceResponse>::default();
    let path = tonic::codegen::http::uri::PathAndQuery::from_static(OTLP_GRPC_PATH);
    client.unary(tonic::Request::new(req), path, codec).await.map(|_| ()).map_err(|e| e.to_string())
}

async fn send_http(endpoint: &str, req: ExportTraceServiceRequest) -> Result<(), String> {
    let url = http_traces_url(endpoint);
    let body = req.encode_to_vec();
    if let Some(rest) = url.strip_prefix("http://") {
        return post_plain_http(rest, &body).await;
    }
    #[cfg(feature = "catalog-http")]
    if url.starts_with("https://") {
        let url_owned = url.clone();
        return tokio::task::spawn_blocking(move || {
            ureq::post(&url_owned)
                .header("content-type", "application/x-protobuf")
                .send(&body[..])
                .map(|_| ())
                .map_err(|e| e.to_string())
        })
        .await
        .map_err(|e| e.to_string())?;
    }
    Err(format!("unsupported OTLP HTTP endpoint scheme: {url}"))
}

fn http_traces_url(endpoint: &str) -> String {
    let trimmed = endpoint.trim_end_matches('/');
    if trimmed.ends_with("/v1/traces") { trimmed.to_owned() } else { format!("{trimmed}/v1/traces") }
}

async fn post_plain_http(host_and_path: &str, body: &[u8]) -> Result<(), String> {
    let (host, path) = match host_and_path.split_once('/') {
        Some((h, p)) => (h, format!("/{p}")),
        None => (host_and_path, "/v1/traces".to_owned()),
    };
    let mut stream = TcpStream::connect(host).await.map_err(|e| e.to_string())?;
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/x-protobuf\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await.map_err(|e| e.to_string())?;
    stream.write_all(body).await.map_err(|e| e.to_string())?;
    stream.flush().await.map_err(|e| e.to_string())?;
    let mut resp = [0u8; 256];
    let _ = stream.read(&mut resp).await;
    Ok(())
}
