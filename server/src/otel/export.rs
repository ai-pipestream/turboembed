//! Background OTLP trace batch exporter over gRPC and HTTP/protobuf.

use std::time::Duration;

use prost::Message;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tonic::transport::{Channel, Endpoint};

use super::proto::{
    AnyValue, ExportTraceServiceRequest, ExportTraceServiceResponse, InstrumentationScope, KeyValue, Resource,
    ResourceSpans, STATUS_CODE_ERROR, ScopeSpans, Span, Status, any_value,
};
use super::{AttrVal, OtlpConfig, OtlpProtocol, SpanRecord};

const EXPORT_TIMEOUT: Duration = Duration::from_secs(5);
const FLUSH_INTERVAL: Duration = Duration::from_millis(200);
const MAX_BATCH: usize = 64;
const OTLP_GRPC_PATH: &str = "/opentelemetry.proto.collector.trace.v1.TraceService/Export";

/// Where finished batches go. The gRPC channel is built once and
/// reconnects on its own, so a steady stream of flushes rides one HTTP/2
/// connection instead of dialing the collector on every flush.
enum Destination {
    Grpc(Channel),
    Http(String),
}

impl Destination {
    fn new(config: &OtlpConfig) -> Result<Self, String> {
        match config.protocol {
            OtlpProtocol::Grpc => Endpoint::from_shared(config.endpoint.clone())
                .map(|endpoint| Self::Grpc(endpoint.connect_lazy()))
                .map_err(|e| format!("OTLP gRPC endpoint {:?}: {e}", config.endpoint)),
            OtlpProtocol::HttpProtobuf => Ok(Self::Http(http_traces_url(&config.endpoint))),
        }
    }

    async fn send(&self, req: ExportTraceServiceRequest) -> Result<(), String> {
        match self {
            Self::Grpc(channel) => send_grpc(channel.clone(), req).await,
            Self::Http(url) => send_http(url, req).await,
        }
    }
}

pub(super) async fn run_exporter(config: OtlpConfig, mut rx: mpsc::Receiver<SpanRecord>) {
    let destination = match Destination::new(&config) {
        Ok(destination) => destination,
        Err(e) => {
            // Dropping the receiver makes every later span a counted drop.
            eprintln!("turbo-kserve: OTLP export disabled: {e}");
            return;
        }
    };
    let service_name = config.service_name.as_str();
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
                        flush(&destination, service_name, &mut batch).await;
                    }
                }
                None => {
                    if !batch.is_empty() {
                        flush(&destination, service_name, &mut batch).await;
                    }
                    break;
                }
            },
            _ = ticker.tick(), if !batch.is_empty() => {
                flush(&destination, service_name, &mut batch).await;
            }
        }
    }
}

async fn flush(destination: &Destination, service_name: &str, batch: &mut Vec<SpanRecord>) {
    let req = build_request(service_name, std::mem::take(batch));
    let result = tokio::time::timeout(EXPORT_TIMEOUT, destination.send(req)).await;
    match result {
        Ok(Ok(())) => {}
        Ok(Err(e)) => eprintln!("turbo-kserve: OTLP export failed: {e}"),
        Err(_) => eprintln!("turbo-kserve: OTLP export timed out after {} ms", EXPORT_TIMEOUT.as_millis()),
    }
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
    };
    KeyValue { key: key.to_owned(), value: Some(AnyValue { value: Some(value) }) }
}

async fn send_grpc(channel: Channel, req: ExportTraceServiceRequest) -> Result<(), String> {
    let mut client = tonic::client::Grpc::new(channel);
    client.ready().await.map_err(|e| e.to_string())?;
    let codec = tonic_prost::ProstCodec::<ExportTraceServiceRequest, ExportTraceServiceResponse>::default();
    let path = tonic::codegen::http::uri::PathAndQuery::from_static(OTLP_GRPC_PATH);
    client.unary(tonic::Request::new(req), path, codec).await.map(|_| ()).map_err(|e| e.to_string())
}

/// Posts one batch to `url`, the collector's full `/v1/traces` URL.
async fn send_http(url: &str, req: ExportTraceServiceRequest) -> Result<(), String> {
    let body = req.encode_to_vec();
    if let Some(rest) = url.strip_prefix("http://") {
        return post_plain_http(rest, &body).await;
    }
    #[cfg(feature = "catalog-http")]
    if url.starts_with("https://") {
        let url_owned = url.to_owned();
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
    let read = stream.read(&mut resp).await.map_err(|e| format!("OTLP HTTP response read failed: {e}"))?;
    let text = String::from_utf8_lossy(&resp[..read]);
    let status = text
        .split_ascii_whitespace()
        .nth(1)
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or("OTLP HTTP response has no status")?;
    if !(200..300).contains(&status) {
        return Err(format!("OTLP HTTP collector returned status {status}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::net::TcpListener;

    async fn http_answer(status: &str) -> Result<(), String> {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let response = format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 1024];
            let _ = socket.read(&mut request).await.unwrap();
            socket.write_all(response.as_bytes()).await.unwrap();
        });
        let result = send_http(&http_traces_url(&format!("http://{addr}")), empty_request()).await;
        server.await.unwrap();
        result
    }

    fn empty_request() -> ExportTraceServiceRequest {
        ExportTraceServiceRequest { resource_spans: Vec::new() }
    }

    #[tokio::test]
    async fn plain_http_checks_the_collector_status() {
        let error = http_answer("500 Internal Server Error").await.unwrap_err();
        assert!(error.contains("500"), "{error}");
        http_answer("200 OK").await.unwrap();
    }

    /// A collector stand-in that accepts and holds connections without
    /// answering: every export times out, and the accept count says how
    /// many connections the exporter dialed.
    #[tokio::test]
    async fn grpc_export_dials_the_collector_once_across_flushes() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let accepted = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&accepted);
        let server = tokio::spawn(async move {
            let mut held = Vec::new();
            loop {
                let (socket, _) = listener.accept().await.unwrap();
                counter.fetch_add(1, Ordering::SeqCst);
                held.push(socket);
            }
        });
        let config =
            OtlpConfig { endpoint: format!("http://{addr}"), protocol: OtlpProtocol::Grpc, service_name: "t".into() };
        let destination = Destination::new(&config).unwrap();
        for _ in 0..3 {
            let sent = tokio::time::timeout(Duration::from_millis(200), destination.send(empty_request())).await;
            assert!(sent.is_err(), "a silent collector cannot answer");
        }
        server.abort();
        assert_eq!(accepted.load(Ordering::SeqCst), 1, "each flush dialed a new connection");
    }
}
