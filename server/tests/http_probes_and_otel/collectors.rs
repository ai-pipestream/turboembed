//! Minimal in-process OTLP/HTTP and OTLP/gRPC collector stand-ins for
//! `http_probes_and_otel` integration tests.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use prost::Message;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use turbo_kserve::otel::proto::{ExportTraceServiceRequest, ExportTraceServiceResponse, Span};

pub async fn start_otlp_http_collector() -> (SocketAddr, Arc<Mutex<Vec<Span>>>, tokio::task::JoinHandle<()>) {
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
                        record_spans(&store, req);
                        break;
                    }
                }
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
            });
        }
    });
    (addr, collected, task)
}

fn record_spans(store: &Mutex<Vec<Span>>, req: ExportTraceServiceRequest) {
    let mut guard = store.lock().unwrap();
    for rs in req.resource_spans {
        for ss in rs.scope_spans {
            guard.extend(ss.spans);
        }
    }
}

#[derive(Clone)]
struct GrpcTraceCollector(Arc<Mutex<Vec<Span>>>);

impl tonic::server::NamedService for GrpcTraceCollector {
    const NAME: &'static str = "opentelemetry.proto.collector.trace.v1.TraceService";
}

impl tonic::server::UnaryService<ExportTraceServiceRequest> for GrpcTraceCollector {
    type Response = ExportTraceServiceResponse;
    type Future = std::future::Ready<Result<tonic::Response<Self::Response>, tonic::Status>>;

    fn call(&mut self, req: tonic::Request<ExportTraceServiceRequest>) -> Self::Future {
        record_spans(&self.0, req.into_inner());
        std::future::ready(Ok(tonic::Response::new(ExportTraceServiceResponse {})))
    }
}

impl tower::Service<tonic::codegen::http::Request<tonic::body::Body>> for GrpcTraceCollector {
    type Response = tonic::codegen::http::Response<tonic::body::Body>;
    type Error = std::convert::Infallible;
    type Future = std::pin::Pin<Box<dyn std::future::Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _: &mut std::task::Context<'_>) -> std::task::Poll<Result<(), Self::Error>> {
        std::task::Poll::Ready(Ok(()))
    }

    fn call(&mut self, req: tonic::codegen::http::Request<tonic::body::Body>) -> Self::Future {
        let svc = self.clone();
        Box::pin(async move {
            if req.uri().path() != "/opentelemetry.proto.collector.trace.v1.TraceService/Export" {
                return Ok(tonic::Status::unimplemented("unknown path").into_http());
            }
            let codec = tonic_prost::ProstCodec::<ExportTraceServiceResponse, ExportTraceServiceRequest>::default();
            Ok(tonic::server::Grpc::new(codec).unary(svc, req).await)
        })
    }
}

pub async fn start_otlp_grpc_collector() -> (SocketAddr, Arc<Mutex<Vec<Span>>>, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let collected = Arc::new(Mutex::new(Vec::new()));
    let svc = GrpcTraceCollector(Arc::clone(&collected));
    let incoming = tonic::transport::server::TcpIncoming::from(listener);
    let task = tokio::spawn(async move {
        let _ = tonic::transport::Server::builder().add_service(svc).serve_with_incoming(incoming).await;
    });
    (addr, collected, task)
}
