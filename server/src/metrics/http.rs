//! Tower gRPC metrics/deadline middleware. The call labels follow the
//! OpenTelemetry RPC semantic conventions (docs/metrics.md).

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use bytes::Bytes;
use http_body::{Body, Frame, SizeHint};
use tonic::Code;
use tonic::codegen::http::{HeaderMap, Request, Response};

use super::Metrics;
use crate::deadline::{Deadline, deadline_status};

/// Tower layer instrumenting every gRPC request with Prometheus metrics and
/// `grpc-timeout` deadline propagation.
#[derive(Clone)]
pub(crate) struct MetricsLayer {
    metrics: Arc<Metrics>,
}

impl MetricsLayer {
    pub(crate) fn new(metrics: Arc<Metrics>) -> Self {
        Self { metrics }
    }
}

impl<S> tower::Layer<S> for MetricsLayer {
    type Service = MetricsService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        MetricsService { inner, metrics: Arc::clone(&self.metrics) }
    }
}

#[derive(Clone)]
pub(crate) struct MetricsService<S> {
    inner: S,
    metrics: Arc<Metrics>,
}

impl<S, ReqBody, ResBody> tower::Service<Request<ReqBody>> for MetricsService<S>
where
    S: tower::Service<Request<ReqBody>, Response = Response<ResBody>> + Clone + Send + 'static,
    S::Future: Send + 'static,
    ResBody: Body<Data = Bytes> + Default + Send + 'static,
{
    type Response = Response<MetricsBody<ResBody>>;
    type Error = S::Error;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut req: Request<ReqBody>) -> Self::Future {
        let start = Instant::now();
        let method = rpc_method(req.uri().path());
        let metrics = Arc::clone(&self.metrics);

        let deadline = match Deadline::from_headers(req.headers()) {
            Ok(d) => d,
            Err(status) => {
                let res = status_response(status, Arc::clone(&metrics), method, start);
                return Box::pin(async move { Ok(res) });
            }
        };
        if deadline.is_expired() {
            metrics.record_cancelled_before_exec();
            let res = status_response(deadline_status(), Arc::clone(&metrics), method, start);
            return Box::pin(async move { Ok(res) });
        }
        req.extensions_mut().insert(deadline.clone());
        let hard_at = deadline.hard_at();
        let fut = self.inner.call(req);

        Box::pin(async move {
            let mut cancel_guard = CallCancelGuard {
                metrics: Arc::clone(&metrics),
                deadline: deadline.clone(),
                method,
                start,
                disarmed: false,
            };
            let res = match hard_at {
                Some(at) => tokio::select! {
                    biased;
                    r = fut => r,
                    () = tokio::time::sleep_until(at) => {
                        deadline.trip();
                        cancel_guard.disarmed = true;
                        return Ok(status_response(deadline_status(), metrics, method, start));
                    }
                },
                None => fut.await,
            };
            let res = match res {
                Ok(r) => {
                    cancel_guard.disarmed = true;
                    r
                }
                Err(e) => {
                    cancel_guard.disarmed = true;
                    metrics.record_rpc(method, Code::Unknown, start.elapsed());
                    return Err(e);
                }
            };
            let res = crate::ceiling::too_large(res);
            let initial_code = parse_grpc_status(res.headers());
            Ok(res.map(|body| MetricsBody {
                inner: Box::pin(body),
                metrics,
                method,
                start,
                code: initial_code,
                recorded: false,
            }))
        })
    }
}

struct CallCancelGuard {
    metrics: Arc<Metrics>,
    deadline: Deadline,
    method: &'static str,
    start: Instant,
    disarmed: bool,
}

impl Drop for CallCancelGuard {
    fn drop(&mut self) {
        if !self.disarmed {
            self.deadline.trip();
            self.metrics.record_rpc(self.method, Code::Cancelled, self.start.elapsed());
        }
    }
}

fn status_response<B: Default>(
    status: tonic::Status,
    metrics: Arc<Metrics>,
    method: &'static str,
    start: Instant,
) -> Response<MetricsBody<B>> {
    let code = status.code();
    let http_res: Response<B> = status.into_http();
    metrics.record_rpc(method, code, start.elapsed());
    http_res.map(|body| MetricsBody { inner: Box::pin(body), metrics, method, start, code: Some(code), recorded: true })
}

/// Response body wrapper that inspects gRPC trailers and records RPC count and
/// latency when the response finishes or drops.
pub(crate) struct MetricsBody<B> {
    inner: Pin<Box<B>>,
    metrics: Arc<Metrics>,
    method: &'static str,
    start: Instant,
    code: Option<Code>,
    recorded: bool,
}

impl<B> MetricsBody<B> {
    fn finish(&mut self, default_code: Code) {
        if !self.recorded {
            self.recorded = true;
            let code = self.code.unwrap_or(default_code);
            self.metrics.record_rpc(self.method, code, self.start.elapsed());
        }
    }
}

impl<B> Drop for MetricsBody<B> {
    fn drop(&mut self) {
        self.finish(Code::Cancelled);
    }
}

impl<B: Body<Data = Bytes>> Body for MetricsBody<B> {
    type Data = Bytes;
    type Error = B::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.inner.as_mut().poll_frame(cx) {
            Poll::Ready(Some(Ok(mut frame))) => {
                if let Some(trailers) = frame.trailers_mut() {
                    // A stream's trailers get the same mapping as headers,
                    // so the wire status and the recorded one agree.
                    crate::ceiling::too_large_status(trailers);
                    if let Some(c) = parse_grpc_status(trailers) {
                        self.code = Some(c);
                    }
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(Some(Err(e))) => {
                self.finish(Code::Unknown);
                Poll::Ready(Some(Err(e)))
            }
            Poll::Ready(None) => {
                self.finish(Code::Cancelled);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

include!(concat!(env!("OUT_DIR"), "/grpc_methods.rs"));

/// What `rpc_method` reads for a path the protos do not define, as the
/// OpenTelemetry RPC conventions name it.
pub(super) const OTHER_METHOD: &str = "_OTHER";

/// The `rpc_method` label of a gRPC path: the fully-qualified
/// `package.Service/Method` of a method the protos define, else
/// `_OTHER`, so a client cannot add series by sending junk paths.
fn rpc_method(path: &str) -> &'static str {
    match GRPC_METHODS.binary_search(&path) {
        Ok(i) => &GRPC_METHODS[i][1..],
        Err(_) => OTHER_METHOD,
    }
}

fn parse_grpc_status(headers: &HeaderMap) -> Option<Code> {
    let val = headers.get("grpc-status")?.to_str().ok()?;
    let n: i32 = val.parse().ok()?;
    Some(Code::from_i32(n))
}

pub(super) fn code_name(code: Code) -> &'static str {
    match code {
        Code::Ok => "OK",
        Code::Cancelled => "CANCELLED",
        Code::Unknown => "UNKNOWN",
        Code::InvalidArgument => "INVALID_ARGUMENT",
        Code::DeadlineExceeded => "DEADLINE_EXCEEDED",
        Code::NotFound => "NOT_FOUND",
        Code::AlreadyExists => "ALREADY_EXISTS",
        Code::PermissionDenied => "PERMISSION_DENIED",
        Code::ResourceExhausted => "RESOURCE_EXHAUSTED",
        Code::FailedPrecondition => "FAILED_PRECONDITION",
        Code::Aborted => "ABORTED",
        Code::OutOfRange => "OUT_OF_RANGE",
        Code::Unimplemented => "UNIMPLEMENTED",
        Code::Internal => "INTERNAL",
        Code::Unavailable => "UNAVAILABLE",
        Code::DataLoss => "DATA_LOSS",
        Code::Unauthenticated => "UNAUTHENTICATED",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_defined_methods_get_their_own_label() {
        assert!(GRPC_METHODS.windows(2).all(|w| w[0] < w[1]), "binary search needs the list sorted");
        for path in [
            "/inference.GRPCInferenceService/ServerReady",
            "/grpc.health.v1.Health/Check",
            "/grpc.reflection.v1.ServerReflection/ServerReflectionInfo",
            "/grpc.reflection.v1alpha.ServerReflection/ServerReflectionInfo",
        ] {
            assert_eq!(rpc_method(path), &path[1..]);
        }
        for junk in [
            "/inference.GRPCInferenceService/Nope",
            "/junk.Svc/x",
            "/",
            "",
            "/a/b/c",
            "inference.GRPCInferenceService/ServerReady",
        ] {
            assert_eq!(rpc_method(junk), OTHER_METHOD, "{junk:?}");
        }
    }
}
