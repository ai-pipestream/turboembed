//! The external HTTP/JSON edge (`--http-listen`, off by default;
//! docs/http-json.md): third-party wire formats for callers outside the
//! system, each route a thin adapter over one gRPC call the server
//! already answers. `POST /v1/embeddings` is ModelInfer and
//! `GET /v1/models` is Capabilities, in the OpenAI spelling.
//!
//! The rules (AGENTS.md): the gRPC API comes first, so a route adds no
//! feature and computes nothing, and what it needs from a call is in the
//! call's own answer. Requests are read and answers written by hand
//! (edge/json.rs), with no serde and no JSON form of a proto message.
//! Nothing in the workspace calls a route: services talk gRPC
//! (bench/tests/tree/json_edge.rs).
//!
//! A request is held to what its gRPC call is held to: the same bearer
//! tokens, TLS and client certificates, message and reply limits,
//! `x-turbo-priority` lanes and `grpc-timeout` deadlines, and it is
//! counted in the metrics as that call.

mod embeddings;
mod error;
mod json;
mod listen;
mod models;

use std::convert::Infallible;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{HeaderMap, Method, Request, Response, StatusCode, header};
use http_body::Body as _;
use prost::Message;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tonic::Code;
use tonic::metadata::MetadataMap;

use self::error::Refusal;
use crate::auth::AuthConfig;
use crate::deadline::{Deadline, GRPC_TIMEOUT_HEADER, deadline_status};
use crate::kserve::Inference;
use crate::priority::PRIORITY_HEADER;
use crate::proto::grpc_inference_service_server::GrpcInferenceService;
use crate::proto::{ModelInferRequest, ModelInferResponse};
use crate::state::State;
use crate::tls::TlsConfig;

/// `POST`: an OpenAI embeddings request, answered by ModelInfer.
pub const EMBEDDINGS: &str = "/v1/embeddings";

/// `GET`: the OpenAI model list, read from Capabilities. `GET` of a name
/// under it answers that one model.
pub const MODELS: &str = "/v1/models";

/// Every route the edge answers. The tree check that nothing in the
/// workspace calls the edge reads this list.
pub const ROUTES: [&str; 2] = [EMBEDDINGS, MODELS];

/// The gRPC calls the routes make: what a request's bearer token is
/// checked for, and what it is counted as.
const MODEL_INFER: &str = "/inference.GRPCInferenceService/ModelInfer";
const CAPABILITIES: &str = "/turbo.result.v1.AnalysisService/Capabilities";

pub(crate) const JSON: &str = "application/json";

/// How long a request body may go without a byte arriving.
const BODY_IDLE: Duration = Duration::from_secs(30);

/// What a request asks for.
enum Route {
    Embeddings,
    Models,
    /// The percent-decoded name under `/v1/models/`.
    Model(String),
    /// An OpenAI generation or media route this server does not serve
    /// (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
    /// `/v1/audio/*`, `/v1/images/*`).
    UnsupportedOpenAi,
    /// A route's path with a method it does not take, and the one it does.
    WrongMethod(&'static str),
    Unknown,
}

fn is_unsupported_openai(path: &str) -> bool {
    matches!(path, "/v1/chat/completions" | "/v1/completions" | "/v1/responses")
        || path.strip_prefix("/v1/audio/").is_some_and(|rest| !rest.is_empty())
        || path.strip_prefix("/v1/images/").is_some_and(|rest| !rest.is_empty())
}

impl Route {
    fn of(method: &Method, path: &str) -> Route {
        if is_unsupported_openai(path) {
            return Route::UnsupportedOpenAi;
        }
        let model = path.strip_prefix(MODELS).and_then(|rest| rest.strip_prefix('/')).filter(|id| !id.is_empty());
        let (route, takes) = match (path, model) {
            (EMBEDDINGS, _) => (Route::Embeddings, Method::POST),
            (MODELS, _) => (Route::Models, Method::GET),
            (_, Some(id)) => match models::percent_decode(id) {
                Some(id) => (Route::Model(id), Method::GET),
                None => return Route::Unknown,
            },
            _ => return Route::Unknown,
        };
        if *method == takes {
            route
        } else if takes == Method::POST {
            Route::WrongMethod("POST")
        } else {
            Route::WrongMethod("GET")
        }
    }

    /// The gRPC call a request for this route makes; none for a request
    /// that makes no call, which still needs a bearer token when the
    /// server has any.
    fn grpc_path(&self) -> &'static str {
        match self {
            Route::Embeddings => MODEL_INFER,
            Route::Models | Route::Model(_) => CAPABILITIES,
            Route::UnsupportedOpenAi | Route::WrongMethod(_) | Route::Unknown => "",
        }
    }
}

/// What the routes answer from.
pub(crate) struct Edge {
    state: Arc<State>,
    auth: Option<AuthConfig>,
    /// The most bytes a request body, and the ModelInfer message made of
    /// it, may be: gRPC's message limit, under the stream ceiling.
    max_request_bytes: usize,
    /// The most bytes the ModelInfer answer may be, as gRPC would send it.
    max_reply_bytes: usize,
}

impl Edge {
    pub(crate) fn new(state: Arc<State>, auth: Option<AuthConfig>, max_message_bytes: usize, ceiling: u64) -> Edge {
        Edge {
            state,
            auth,
            max_request_bytes: max_message_bytes.min(usize::try_from(ceiling).unwrap_or(usize::MAX)),
            max_reply_bytes: crate::config::max_reply_bytes(max_message_bytes),
        }
    }

    async fn answer(&self, req: Request<Body>) -> Response<Body> {
        let (parts, body) = req.into_parts();
        let route = Route::of(&parts.method, parts.uri.path());
        let call = route.grpc_path();
        if let Some(auth) = &self.auth
            && let Err(status) = auth.check(&parts.headers, call)
        {
            return self.counted(call, Instant::now(), Err(Refusal::from_status(&status)));
        }
        let start = Instant::now();
        let mut gone = Gone { edge: self, call, start, deadline: None, answered: false };
        let out = match route {
            Route::Embeddings => self.embeddings(&parts.headers, body, &mut gone).await,
            Route::Models => self.capabilities().map(|caps| models::list(&caps)),
            Route::Model(id) => self.capabilities().and_then(|caps| models::one(&caps, &id)),
            Route::UnsupportedOpenAi => {
                let message = format!(
                    "{} is not implemented: text generation, chat completions and media endpoints are not served by turbo-kserve (see README.md, Scope and non-goals, and docs/http-json.md); supported routes are POST {EMBEDDINGS} and GET {MODELS}",
                    parts.uri.path()
                );
                // Read the body first. A client that sends it before reading
                // otherwise gets a reset once the unread bytes pass the
                // socket buffer, and never sees this 501.
                self.discard_body(body).await.and(Err(Refusal::not_implemented(message)))
            }
            Route::WrongMethod(takes) => Err(Refusal::method(takes)),
            Route::Unknown => Err(Refusal::not_found(format!(
                "no route {} {}; the routes are POST {EMBEDDINGS} and GET {MODELS}",
                parts.method,
                parts.uri.path()
            ))),
        };
        gone.answered = true;
        self.counted(call, start, out)
    }

    /// The response of `out`, counted as one `call` when the request was
    /// for a route.
    fn counted(&self, call: &'static str, start: Instant, out: Result<String, Refusal>) -> Response<Body> {
        let (code, response) = match out {
            Ok(json) => (Code::Ok, ok(json)),
            Err(refusal) => (refusal.grpc, refusal.response()),
        };
        if !call.is_empty() {
            self.state.metrics.record_rpc(&call[1..], code, start.elapsed());
        }
        response
    }

    fn capabilities(&self) -> Result<crate::proto::result::CapabilitiesResponse, Refusal> {
        crate::capabilities::listing(&self.state).map_err(|f| Refusal::from_status(&crate::status::to_status(&f, &[])))
    }

    async fn embeddings(&self, headers: &HeaderMap, body: Body, gone: &mut Gone<'_>) -> Result<String, Refusal> {
        let body = self.read_body(headers, body).await?;
        let request = embeddings::parse(&body)?;
        drop(body);
        let encoding = request.encoding;
        let infer = request.into_infer();
        if infer.encoded_len() > self.max_request_bytes {
            return Err(Refusal::too_large("the request as a ModelInfer message", self.max_request_bytes));
        }
        let answer = self.model_infer(headers, infer, gone).await?;
        if answer.encoded_len() > self.max_reply_bytes {
            return Err(Refusal::reply_too_large(self.max_reply_bytes));
        }
        // Writing a large batch's numbers takes a while: off the async workers.
        tokio::task::spawn_blocking(move || embeddings::render(&answer, encoding))
            .await
            .map_err(|e| Refusal::internal(format!("the answer's task failed: {e}")))?
    }

    /// One ModelInfer, made as the gRPC handler is called over the wire:
    /// the request's `x-turbo-priority` as its metadata, and its
    /// `grpc-timeout` as the deadline the handler reads and the call is
    /// cut at.
    async fn model_infer(
        &self,
        headers: &HeaderMap,
        infer: ModelInferRequest,
        gone: &mut Gone<'_>,
    ) -> Result<ModelInferResponse, Refusal> {
        let refused = |status: tonic::Status| Refusal::from_status(&status);
        let mut metadata = HeaderMap::new();
        for name in [PRIORITY_HEADER, GRPC_TIMEOUT_HEADER] {
            if let Some(value) = headers.get(name) {
                metadata.insert(name, value.clone());
            }
        }
        let deadline = Deadline::from_headers(&metadata).map_err(refused)?;
        if deadline.is_expired() {
            self.state.metrics.record_cancelled_before_exec();
            return Err(refused(deadline_status()));
        }
        gone.deadline = Some(deadline.clone());
        let mut call = tonic::Request::from_parts(MetadataMap::from_headers(metadata), Default::default(), infer);
        call.extensions_mut().insert(deadline.clone());
        let inference = Inference { state: self.state.clone() };
        let answered = inference.model_infer(call);
        let out = match deadline.hard_at() {
            Some(at) => tokio::select! {
                biased;
                out = answered => out,
                () = tokio::time::sleep_until(at) => {
                    deadline.trip();
                    Err(deadline_status())
                }
            },
            None => answered.await,
        };
        out.map(tonic::Response::into_inner).map_err(refused)
    }

    /// Discards a refused route's body, up to the message limit. The bytes
    /// are not parsed and no model is called. They have to be read so a
    /// client that writes the body before it reads can still receive the
    /// answer; leaving them unread resets the connection once they pass
    /// what the socket has buffered.
    async fn discard_body(&self, mut body: Body) -> Result<(), Refusal> {
        let limit = self.max_request_bytes;
        let mut seen = 0usize;
        loop {
            let frame = std::future::poll_fn(|cx| Pin::new(&mut body).poll_frame(cx));
            match tokio::time::timeout(BODY_IDLE, frame).await {
                Err(_) => return Err(Refusal::body_timeout()),
                Ok(None) => return Ok(()),
                Ok(Some(Err(e))) => return Err(Refusal::bad_request(format!("the request body was cut short: {e}"))),
                Ok(Some(Ok(frame))) => {
                    let Ok(data) = frame.into_data() else { continue };
                    if seen.saturating_add(data.len()) > limit {
                        return Err(Refusal::too_large("the request body", limit));
                    }
                    seen += data.len();
                }
            }
        }
    }

    /// The whole request body, refused once it passes the request limit.
    async fn read_body(&self, headers: &HeaderMap, mut body: Body) -> Result<Vec<u8>, Refusal> {
        let limit = self.max_request_bytes;
        let json = headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).is_some_and(|v| {
            let media = v.split(';').next().unwrap_or_default().trim();
            media.eq_ignore_ascii_case(JSON)
        });
        if !json {
            return Err(Refusal::unsupported_media());
        }
        let too_large = || Refusal::too_large("the request body", limit);
        if body.size_hint().lower() > limit as u64 {
            return Err(too_large());
        }
        let mut out = Vec::new();
        loop {
            let frame = std::future::poll_fn(|cx| Pin::new(&mut body).poll_frame(cx));
            match tokio::time::timeout(BODY_IDLE, frame).await {
                Err(_) => return Err(Refusal::body_timeout()),
                Ok(None) => return Ok(out),
                Ok(Some(Err(e))) => return Err(Refusal::bad_request(format!("the request body was cut short: {e}"))),
                Ok(Some(Ok(frame))) => {
                    let Ok(data) = frame.into_data() else { continue };
                    if out.len() + data.len() > limit {
                        return Err(too_large());
                    }
                    out.extend_from_slice(&data);
                }
            }
        }
    }
}

/// Trips a request's deadline and counts it CANCELLED when its client
/// goes away before the answer, as the gRPC listener does for a call
/// that is dropped: a waiter in a priority lane leaves its lane.
struct Gone<'a> {
    edge: &'a Edge,
    call: &'static str,
    start: Instant,
    deadline: Option<Deadline>,
    answered: bool,
}

impl Drop for Gone<'_> {
    fn drop(&mut self) {
        if self.answered {
            return;
        }
        if let Some(deadline) = &self.deadline {
            deadline.trip();
        }
        if !self.call.is_empty() {
            self.edge.state.metrics.record_rpc(&self.call[1..], Code::Cancelled, self.start.elapsed());
        }
    }
}

fn ok(json: String) -> Response<Body> {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, JSON)
        .body(Body::from(json))
        .expect("static header names and values")
}

/// The edge's listener while it serves.
pub(crate) struct Listener {
    pub(crate) addr: SocketAddr,
    stop: Option<oneshot::Sender<()>>,
    task: JoinHandle<()>,
}

/// Binds `listen` and answers the routes on it, over TLS when the gRPC
/// listener is.
pub(crate) async fn start(listen: SocketAddr, edge: Edge, tls: Option<&TlsConfig>) -> Result<Listener, String> {
    let tcp = TcpListener::bind(listen).await.map_err(|e| format!("HTTP listen on {listen}: {e}"))?;
    let addr = tcp.local_addr().map_err(|e| format!("HTTP listen on {listen}: {e}"))?;
    let edge = Arc::new(edge);
    let router = axum::Router::new().fallback_service(tower::service_fn(move |req: Request<Body>| {
        let edge = edge.clone();
        async move { Ok::<_, Infallible>(edge.answer(req).await) }
    }));
    let (stop, stopped) = oneshot::channel::<()>();
    let task = listen::spawn(tcp, tls, router, async move {
        let _ = stopped.await;
    })?;
    Ok(Listener { addr, stop: Some(stop), task })
}

impl Listener {
    /// Stops accepting; requests in flight go on.
    pub(crate) fn close(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
    }

    /// Waits for the requests in flight, up to `grace`, then cuts them.
    /// Answers whether every request ended by itself.
    pub(crate) async fn finish(mut self, grace: Duration) -> bool {
        self.close();
        let clean = tokio::time::timeout(grace, &mut self.task).await.is_ok();
        if !clean {
            self.task.abort();
            let _ = (&mut self.task).await;
        }
        clean
    }
}
