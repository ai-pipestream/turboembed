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

const DEFAULT_HTTP_PORT: u16 = 80;
const DEFAULT_TRACES_PATH: &str = "/v1/traces";
const EXPORT_TIMEOUT: Duration = Duration::from_secs(5);
const FLUSH_INTERVAL: Duration = Duration::from_millis(200);
const MAX_BATCH: usize = 64;
const OTLP_GRPC_PATH: &str = "/opentelemetry.proto.collector.trace.v1.TraceService/Export";

/// Where finished batches go. The gRPC channel is built once and
/// reconnects on its own, so a steady stream of flushes rides one HTTP/2
/// connection instead of dialing the collector on every flush.
pub(super) enum Destination {
    Grpc(Channel),
    Http(String),
}

impl Destination {
    pub(super) fn new(config: &OtlpConfig) -> Result<Self, String> {
        config.validate()?;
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

pub(super) async fn run_exporter(destination: Destination, service_name: String, mut rx: mpsc::Receiver<SpanRecord>) {
    let service_name = service_name.as_str();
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
    if url.starts_with("http://") {
        return post_plain_http(url, &body).await;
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
    if trimmed.ends_with(DEFAULT_TRACES_PATH) { trimmed.to_owned() } else { format!("{trimmed}{DEFAULT_TRACES_PATH}") }
}

#[derive(Debug, PartialEq, Eq)]
struct PlainHttpTarget {
    connect_host: String,
    port: u16,
    host_header: String,
    path: String,
}

fn plain_http_target(url: &str) -> Result<PlainHttpTarget, String> {
    let full = if url.starts_with("http://") { url.to_owned() } else { format!("http://{url}") };
    let after_scheme = full.strip_prefix("http://").unwrap_or(&full);
    let has_explicit_path = after_scheme.contains('/');
    let uri: tonic::codegen::http::Uri = full.parse().map_err(|e| format!("OTLP HTTP endpoint {url:?}: {e}"))?;
    let authority = uri.authority().ok_or_else(|| format!("OTLP HTTP endpoint {url:?} has no host"))?;
    let raw_host = uri.host().unwrap_or("");
    let connect_host = raw_host.strip_prefix('[').and_then(|h| h.strip_suffix(']')).unwrap_or(raw_host);
    if connect_host.is_empty() {
        return Err(format!("OTLP HTTP endpoint {url:?} has no host"));
    }
    let port = uri.port_u16().unwrap_or(DEFAULT_HTTP_PORT);
    let path = match uri.path_and_query() {
        Some(pq) if has_explicit_path => pq.as_str().to_owned(),
        _ => DEFAULT_TRACES_PATH.to_owned(),
    };
    Ok(PlainHttpTarget {
        connect_host: connect_host.to_owned(),
        port,
        host_header: authority.as_str().to_owned(),
        path,
    })
}

async fn post_plain_http(url: &str, body: &[u8]) -> Result<(), String> {
    let target = plain_http_target(url)?;
    let mut stream =
        TcpStream::connect((target.connect_host.as_str(), target.port)).await.map_err(|e| e.to_string())?;
    let head = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/x-protobuf\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        target.path,
        target.host_header,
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

    #[tokio::test]
    async fn plain_http_defaults_portless_urls_to_port_80_and_handles_ipv6() {
        use std::net::{SocketAddr, ToSocketAddrs};

        let host_only = plain_http_target(&http_traces_url("http://otel-collector")).unwrap();
        assert_eq!(
            host_only,
            PlainHttpTarget {
                connect_host: "otel-collector".into(),
                port: 80,
                host_header: "otel-collector".into(),
                path: "/v1/traces".into(),
            }
        );
        assert_eq!(plain_http_target("http://otel-collector").unwrap(), host_only);

        let ipv6_portless = plain_http_target(&http_traces_url("http://[::1]")).unwrap();
        assert_eq!(
            ipv6_portless,
            PlainHttpTarget {
                connect_host: "::1".into(),
                port: 80,
                host_header: "[::1]".into(),
                path: "/v1/traces".into(),
            }
        );
        let resolved: SocketAddr =
            (ipv6_portless.connect_host.as_str(), ipv6_portless.port).to_socket_addrs().unwrap().next().unwrap();
        assert_eq!(resolved, "[::1]:80".parse().unwrap());

        if let Ok(listener) = TcpListener::bind("[::1]:0").await {
            let port = listener.local_addr().unwrap().port();
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = [0u8; 1024];
                let n = socket.read(&mut request).await.unwrap();
                let head = String::from_utf8_lossy(&request[..n]).into_owned();
                socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await.unwrap();
                head
            });
            send_http(&http_traces_url(&format!("http://[::1]:{port}")), empty_request()).await.unwrap();
            let head = server.await.unwrap();
            assert!(head.contains(&format!("Host: [::1]:{port}\r\n")), "{head}");
        }
    }

    #[derive(Clone)]
    struct TraceCollector(Arc<AtomicUsize>);

    impl tonic::server::NamedService for TraceCollector {
        const NAME: &'static str = "opentelemetry.proto.collector.trace.v1.TraceService";
    }

    impl tonic::server::UnaryService<ExportTraceServiceRequest> for TraceCollector {
        type Response = ExportTraceServiceResponse;
        type Future = std::future::Ready<Result<tonic::Response<Self::Response>, tonic::Status>>;

        fn call(&mut self, _req: tonic::Request<ExportTraceServiceRequest>) -> Self::Future {
            self.0.fetch_add(1, Ordering::SeqCst);
            std::future::ready(Ok(tonic::Response::new(ExportTraceServiceResponse {})))
        }
    }

    impl tower::Service<tonic::codegen::http::Request<tonic::body::Body>> for TraceCollector {
        type Response = tonic::codegen::http::Response<tonic::body::Body>;
        type Error = std::convert::Infallible;
        type Future = std::pin::Pin<Box<dyn std::future::Future<Output = Result<Self::Response, Self::Error>> + Send>>;

        fn poll_ready(&mut self, _: &mut std::task::Context<'_>) -> std::task::Poll<Result<(), Self::Error>> {
            std::task::Poll::Ready(Ok(()))
        }

        fn call(&mut self, req: tonic::codegen::http::Request<tonic::body::Body>) -> Self::Future {
            let svc = self.clone();
            Box::pin(async move {
                if req.uri().path() != OTLP_GRPC_PATH {
                    return Ok(tonic::Status::unimplemented("unknown path").into_http());
                }
                let codec = tonic_prost::ProstCodec::<ExportTraceServiceResponse, ExportTraceServiceRequest>::default();
                Ok(tonic::server::Grpc::new(codec).unary(svc, req).await)
            })
        }
    }

    #[tokio::test]
    async fn grpc_export_answers_trace_service_and_reuses_one_connection() {
        let https_cfg = OtlpConfig {
            endpoint: "https://127.0.0.1:4317".into(),
            protocol: OtlpProtocol::Grpc,
            service_name: "t".into(),
        };
        assert!(Destination::new(&https_cfg).is_err());

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let accepted = Arc::new(AtomicUsize::new(0));
        let exported = Arc::new(AtomicUsize::new(0));
        let acc = Arc::clone(&accepted);
        let exp = Arc::clone(&exported);
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        let accept_task = tokio::spawn(async move {
            while let Ok((socket, _)) = listener.accept().await {
                acc.fetch_add(1, Ordering::SeqCst);
                if tx.send(Ok::<_, std::io::Error>(socket)).await.is_err() {
                    break;
                }
            }
        });
        let incoming = tokio_stream::wrappers::ReceiverStream::new(rx);
        let server = tokio::spawn(async move {
            let _ = tonic::transport::Server::builder()
                .add_service(TraceCollector(exp))
                .serve_with_incoming(incoming)
                .await;
        });

        let config =
            OtlpConfig { endpoint: format!("http://{addr}"), protocol: OtlpProtocol::Grpc, service_name: "t".into() };
        let destination = Destination::new(&config).unwrap();
        for _ in 0..3 {
            destination.send(build_request("t", Vec::new())).await.unwrap();
        }
        accept_task.abort();
        server.abort();
        assert_eq!(exported.load(Ordering::SeqCst), 3);
        assert_eq!(accepted.load(Ordering::SeqCst), 1, "each flush dialed a new connection");
    }
}
