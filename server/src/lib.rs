//! The Open Inference Protocol (KServe v2), the analysis result layer
//! and the model catalog over gRPC, served from the library's C interface as
//! docs/kserve.md and docs/grpc-analysis.md map them. Without the `full`
//! feature it is the light build (docs/kserve-lite.md): KServe v2, Health,
//! the catalog and ProjectChunks, every other call UNIMPLEMENTED.

// The light build compiles the modules both builds share whole, and what
// only a full-only call reaches in them is unused there. Each such module
// carries an allow for the light build alone, so a module with no
// full-only half (`lite`, `config`, `edge` and the rest) is linted in full
// by the light lane, and the full build keeps these lints everywhere.

#[cfg(feature = "full")]
pub mod analysis;
pub mod api;
pub mod auth;
mod batching;
pub mod capabilities;
pub mod catalog;
mod ceiling;
pub mod config;
pub mod deadline;
pub mod device;
pub mod edge;
#[cfg(feature = "full")]
pub mod format;
#[cfg(feature = "full")]
mod full;
mod health;
mod infer;
mod infer_outputs;
mod infer_ranges;
pub mod inspect;
mod kserve;
#[cfg(not(feature = "full"))]
mod lite;
pub mod metrics;
pub mod offsets;
pub mod otel;
#[cfg(feature = "full")]
pub mod pii_policy;
pub mod priority;
pub mod probe;
mod probes;
#[cfg(feature = "full")]
pub mod progressive;
mod reflection;
#[cfg(feature = "full")]
pub mod release;
mod reload;
/// The value forms the disclosure decision names, all the light build
/// keeps of the release.
#[cfg(not(feature = "full"))]
pub mod release {
    #[allow(dead_code)]
    pub mod caps;
}
pub mod results;
pub mod runtime_log;
#[cfg(feature = "full")]
pub mod search;
#[cfg(feature = "full")]
pub mod sink;
pub mod state;
pub mod status;
pub mod stream;
pub mod tasks;
pub mod tls;
#[cfg(feature = "full")]
mod training;
#[cfg(feature = "full")]
pub mod vocabulary;

pub use crate::auth::AuthConfig;
pub use crate::priority::{MAX_INTERACTIVE_BURST, MAX_QUEUE_DEPTH, PRIORITY_HEADER, Priority};
pub use crate::reload::Reloaded;
pub use crate::state::Held;
pub use crate::tls::TlsConfig;

/// The messages and services of the protos.
pub mod proto;

use std::net::SocketAddr;
#[cfg(feature = "full")]
use std::path::PathBuf;
use std::sync::Arc;

use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tonic::transport::server::TcpIncoming;

use crate::config::ModelConfig;
use crate::proto::grpc_inference_service_server::GrpcInferenceServiceServer;
use crate::proto::health::health_server::HealthServer;
use crate::proto::result::analysis_service_server::AnalysisServiceServer;
#[cfg(feature = "full")]
use crate::proto::search::turbo_search_service_server::TurboSearchServiceServer;
#[cfg(feature = "full")]
use crate::proto::sink::turbo_sink_service_server::TurboSinkServiceServer;
use crate::proto::training::turbo_catalog_service_server::TurboCatalogServiceServer;
#[cfg(feature = "full")]
use crate::proto::training::turbo_training_service_server::TurboTrainingServiceServer;
#[cfg(feature = "full")]
use crate::proto::vocabulary::turbo_vocabulary_service_server::TurboVocabularyServiceServer;
#[cfg(feature = "full")]
use crate::sink::{SinkConfig, SinkForwarder, SinkReceiver, SinkStats};
use crate::state::State;

/// How long [`Server::stop`] waits for calls in flight before cutting them.
pub const STOP_GRACE: std::time::Duration = std::time::Duration::from_secs(5);

/// A server answering gRPC on its listener: the Open Inference Protocol
/// and the analysis result layer on one port. Models are loaded by
/// `load`, until which ServerLive is true and ServerReady false; the
/// analysis service adds and removes bundles while serving.
pub struct Server {
    state: Arc<State>,
    #[cfg(feature = "full")]
    search_registry: Arc<search::SearchRegistry>,
    addr: SocketAddr,
    metrics_addr: Option<SocketAddr>,
    stop: Option<oneshot::Sender<()>>,
    task: JoinHandle<std::result::Result<(), tonic::transport::Error>>,
    metrics_stop: Option<oneshot::Sender<()>>,
    metrics_task: Option<JoinHandle<()>>,
    http: Option<edge::Listener>,
    #[cfg(feature = "full")]
    sink: Option<Arc<SinkForwarder>>,
    tracer: Option<otel::TracerHandle>,
}

/// What the server serves beyond inference and analysis. `admin` is the
/// explicit opt-in this listener needs before any client may add or remove
/// bundles or vocabulary artifacts, record a licence acceptance or install
/// a model. `vocabulary` is the vocabulary store's directory; without one
/// the store holds nothing and refuses writes. `catalog` is the model
/// catalog, which refuses every call when absent. `training` is the
/// directory static models are trained into; without one only
/// ListTeachers is served. `sink` forwards every
/// document an analysis stream completes to a downstream TurboSinkService;
/// `sink_receiver` serves that service here, handing it each accepted item.
/// The light build has no field for what only a full-only service reads.
#[derive(Debug, Clone, Default)]
pub struct Serve {
    pub admin: bool,
    /// Whether to sync persisted search snapshots; the registry defaults to off.
    #[cfg(feature = "full")]
    pub search_snapshot_sync: Option<bool>,
    /// Zoo mode, which needs a catalog: any user records their own
    /// acceptance and installs, a read fetches a permitted artifact not yet
    /// cached, and the server starts with no model (docs/grpc-catalog.md).
    pub zoo: bool,
    /// Installs every permissive artifact in the background at start,
    /// which needs a catalog (docs/grpc-catalog.md, Prefetch).
    pub prefetch: bool,
    #[cfg(feature = "full")]
    pub vocabulary: Option<PathBuf>,
    pub catalog: Option<catalog::Catalog>,
    /// Google sign-in for users' Drive sources (docs/grpc-catalog.md).
    pub drive: Option<catalog::DriveSignIn>,
    #[cfg(feature = "full")]
    pub training: Option<PathBuf>,
    /// How long a TrainComponent upload may go without a message before
    /// it is refused and the training slot freed (docs/grpc-training.md);
    /// one minute when `None`.
    #[cfg(feature = "full")]
    pub upload_idle: Option<std::time::Duration>,
    #[cfg(feature = "full")]
    pub sink: Option<SinkConfig>,
    #[cfg(feature = "full")]
    pub sink_search_projection: Option<sink::SinkSearch>,
    #[cfg(feature = "full")]
    pub sink_receiver: Option<SinkReceiver>,
    /// What a request's PiiOutputOptions may turn on
    /// (`--pii-output-allow`, docs/grpc-analysis.md, PII output).
    pub pii_output: results::disclosure::PiiOutputPolicy,
    /// PII value release to granted services (`--pii-grant`, #1909); none
    /// withholds every value.
    #[cfg(feature = "full")]
    pub pii_release: Option<release::ReleaseConfig>,
    /// The encryption keys of the redaction policies' AES-256-GCM and FF1
    /// arms on a server with no `pii_release` (#2111); with one, its
    /// `encryption_keys` serve and this must be empty.
    #[cfg(feature = "full")]
    pub pii_encryption_keys: Vec<release::keys::TokenKeyFile>,
    /// The most bytes one call's request may carry in all, frames
    /// included; `config::DEFAULT_MAX_STREAM_BYTES` when `None`.
    pub max_stream_bytes: Option<u64>,
    pub tls: Option<TlsConfig>,
    pub auth: Option<AuthConfig>,
    pub metrics_listen: Option<SocketAddr>,
    /// Where the external HTTP/JSON edge listens (`--http-listen`,
    /// docs/http-json.md): the OpenAI-style routes, each an adapter over a
    /// gRPC call, under this server's TLS and bearer tokens. Off when `None`.
    pub http_listen: Option<SocketAddr>,
    /// Which models gather concurrent `ModelInfer` calls into one device
    /// batch (`--batching`, docs/grpc.md, Request batching); none is no
    /// batching.
    pub batching: Vec<config::BatchingConfig>,
    /// The encoded redaction policies `turbo-pii:redact` serves by name
    /// (`--pii-policy`), converted at start: their key references resolve
    /// through `pii_release`'s token keys or the encryption keys, their
    /// dictionary references through the vocabulary store, and a bad
    /// reference fails start.
    #[cfg(feature = "full")]
    pub pii_policies: pii_policy::PolicyFiles,
    /// Optional OTLP trace export (`--otlp-endpoint` or `OTEL_EXPORTER_OTLP_*`); off when `None`.
    pub otlp: Option<otel::OtlpConfig>,
    /// The operator's analysis profiles (the config file's `profiles`,
    /// #3523), served by `AnalyzeDocumentProgressive` by name once `load`
    /// has checked each against the loaded models.
    #[cfg(feature = "full")]
    pub profiles: Vec<config::ProfileConfig>,
    /// The `--config` file a reload reads again (SIGHUP, ReloadConfig).
    pub reload: Option<config::Reload>,
}

impl Server {
    /// Binds `listen` and answers gRPC, with nothing loaded yet. A bundle
    /// path that names no bundle, or two models of one name, is refused. A
    /// request message over `max_message_bytes` is refused by gRPC with
    /// RESOURCE_EXHAUSTED before it is read; a request whose frames pass
    /// `serve.max_stream_bytes` in all is refused the same way at the frame
    /// that passes it. A reply message over `config::max_reply_bytes` is
    /// not sent. `serve.admin` opts in to the admin calls LoadBundle, UnloadBundle, RecordLicenceAcceptance,
    /// InstallModel, TrainStaticModel and DeleteStaticModel; off, they
    /// refuse UNIMPLEMENTED.
    pub async fn start(
        listen: SocketAddr,
        models: Vec<ModelConfig>,
        max_message_bytes: usize,
        serve: Serve,
    ) -> std::result::Result<Server, String> {
        if serve.zoo && serve.catalog.is_none() {
            return Err("zoo mode needs a model catalog".into());
        }
        if serve.prefetch && serve.catalog.is_none() {
            return Err("prefetch needs a model catalog".into());
        }
        let names = config::names_with(&models, serve.admin || serve.zoo)?;
        config::distinct_batching(&serve.batching)?;
        #[cfg(feature = "full")]
        config::check_profiles(&serve.profiles)?;
        let builder = tls::configure_server(tonic::transport::Server::builder(), serve.tls.as_ref())?;
        let listener = TcpListener::bind(listen).await.map_err(|e| format!("listen on {listen}: {e}"))?;
        let addr = listener.local_addr().map_err(|e| format!("listen on {listen}: {e}"))?;
        #[cfg(feature = "full")]
        let store = match &serve.vocabulary {
            Some(dir) => Some(Arc::new(vocabulary::Store::open(dir).map_err(|e| format!("vocabulary store: {e}"))?)),
            None => None,
        };
        #[cfg(feature = "full")]
        let token_keys = serve.pii_release.as_ref().map_or(&[][..], |r| &r.token_keys[..]);
        #[cfg(feature = "full")]
        let encryption_keys = match &serve.pii_release {
            Some(_) if !serve.pii_encryption_keys.is_empty() => {
                return Err("encryption keys go in the release config when there is one".into());
            }
            Some(r) => &r.encryption_keys[..],
            None => {
                release::keys::distinct("--pii-encryption-key", &serve.pii_encryption_keys)?;
                &serve.pii_encryption_keys[..]
            }
        };
        #[cfg(feature = "full")]
        let mut resolver = pii_policy::ServerResolver::load(token_keys, encryption_keys, store.clone())?;
        // Without a release no caller need be authenticated, so a key
        // loaded on its own serves the operator's named policies only: an
        // inline FF1 arm choosing its own tweak would be an oracle (#2111).
        #[cfg(feature = "full")]
        if serve.pii_release.is_none() {
            resolver = resolver.named_only_encryption();
        }
        #[cfg(feature = "full")]
        let sink_served = serve.sink_receiver.is_some();
        #[cfg(not(feature = "full"))]
        let sink_served = false;
        let (tracer, tracer_handle) = otel::Tracer::start_configured(serve.otlp.clone())?;
        let state = State::new(names, models)
            .with_batching(serve.batching.clone())
            .with_reload(serve.reload.clone(), serve.catalog.clone())
            .with_methods(capabilities::methods(sink_served))
            .with_tracer(tracer);
        #[cfg(feature = "full")]
        let state = state
            .with_pii_policies(
                pii_policy::NamedPolicies::from_files(&serve.pii_policies, &resolver)?,
                resolver.shared(),
            )
            .with_vocabulary(store.clone());
        let state = Arc::new(state);
        #[cfg(feature = "full")]
        state.profiles.set_pending(serve.profiles);
        let ceiling = serve.max_stream_bytes.unwrap_or(config::DEFAULT_MAX_STREAM_BYTES);
        let max_reply_bytes = config::max_reply_bytes(max_message_bytes);
        let kserve = GrpcInferenceServiceServer::new(kserve::Inference { state: state.clone() })
            .max_decoding_message_size(max_message_bytes)
            .max_encoding_message_size(max_reply_bytes);
        #[cfg(feature = "full")]
        let search_registry = Arc::new(search::SearchRegistry::new());
        #[cfg(feature = "full")]
        if let Some(sync) = serve.search_snapshot_sync {
            search_registry.snapshot_sync.store(sync, std::sync::atomic::Ordering::Relaxed);
        }
        #[cfg(feature = "full")]
        let search = TurboSearchServiceServer::new(search::SearchService {
            state: state.clone(),
            registry: search_registry.clone(),
            snapshot_writers: Default::default(),
            admin: serve.admin,
        })
        .max_decoding_message_size(max_message_bytes)
        .max_encoding_message_size(max_reply_bytes);
        let health = HealthServer::new(health::HealthService { state: state.clone() })
            .max_decoding_message_size(max_message_bytes)
            .max_encoding_message_size(max_reply_bytes);
        #[cfg(feature = "full")]
        let training = match &serve.training {
            Some(dir) => Some(training::open(dir).map_err(|e| format!("training directory: {e}"))?),
            None => None,
        };
        let (metrics_addr, metrics_stop, metrics_task) = match serve.metrics_listen {
            Some(m_listen) => {
                let (m_addr, m_stop, m_task) = metrics::start_http_listener(m_listen, state.clone()).await?;
                (Some(m_addr), Some(m_stop), Some(m_task))
            }
            None => (None, None, None),
        };
        let http = match serve.http_listen {
            Some(listen) => {
                let edge = edge::Edge::new(state.clone(), serve.auth.clone(), max_message_bytes, ceiling);
                Some(edge::start(listen, edge, serve.tls.as_ref()).await?)
            }
            None => None,
        };
        // The forwarder spawns its drain, so it starts after every step that
        // can refuse the start: a refused start leaves no task behind.
        #[cfg(feature = "full")]
        if let Some(s) = &serve.sink
            && !serve.pii_output.allows(&s.pii_output)
        {
            return Err("the sink's PII output asks for more than the server's PII output policy allows".into());
        }
        #[cfg(feature = "full")]
        let release = release::Release::start_with(
            serve.pii_release.as_ref(),
            serve.tls.as_ref(),
            state.pii_policies.clone(),
            state.pii_resolver.clone(),
        )?;
        #[cfg(feature = "full")]
        let sink_sp = serve.sink_search_projection;
        #[cfg(feature = "full")]
        let sink = serve.sink.as_ref().map(|c| SinkForwarder::start_with(c, sink_sp)).transpose()?;
        #[cfg(feature = "full")]
        if let Some(s) = &sink {
            state.metrics.bind_sink(s.clone());
        }
        #[cfg(feature = "full")]
        let analysis = Arc::new(analysis::Analysis {
            state: state.clone(),
            admin: serve.admin,
            sink: sink.clone(),
            catalog: serve.catalog.clone(),
            pii_policy: serve.pii_output,
            release,
        });
        #[cfg(not(feature = "full"))]
        let analysis = Arc::new(lite::Analysis { state: state.clone(), pii_policy: serve.pii_output });
        // The edge's routes over the analysis calls answer from here on.
        if let Some(edge) = &http {
            edge.serve_analysis(analysis.clone());
        }
        let analysis = AnalysisServiceServer::from_arc(analysis)
            .max_decoding_message_size(max_message_bytes)
            .max_encoding_message_size(max_reply_bytes);
        #[cfg(feature = "full")]
        let receiver = serve.sink_receiver.map(|r| {
            TurboSinkServiceServer::new(r)
                .max_decoding_message_size(max_message_bytes)
                .max_encoding_message_size(max_reply_bytes)
        });
        #[cfg(feature = "full")]
        let training = TurboTrainingServiceServer::new(training::TrainingService::new(
            state.clone(),
            store.clone(),
            search_registry.clone(),
            training,
            serve.admin,
            serve.upload_idle.unwrap_or(training::component::UPLOAD_IDLE),
        ))
        .max_decoding_message_size(max_message_bytes)
        .max_encoding_message_size(max_reply_bytes);
        #[cfg(feature = "full")]
        let vocabulary = TurboVocabularyServiceServer::new(vocabulary::Vocabulary::new(store, serve.admin))
            .max_decoding_message_size(max_message_bytes)
            .max_encoding_message_size(max_reply_bytes);
        let catalog = TurboCatalogServiceServer::new(catalog::CatalogService::new(
            serve.catalog,
            serve.admin,
            serve.zoo,
            serve.prefetch,
            serve.drive,
        ))
        .max_decoding_message_size(max_message_bytes)
        .max_encoding_message_size(max_reply_bytes);
        let (refl_v1, refl_v1alpha) = reflection::services(max_message_bytes, max_reply_bytes, sink_served)?;
        let (stop, stopped) = oneshot::channel::<()>();
        // TCP_NODELAY on every accepted socket. The builder's tcp_nodelay
        // does not reach a listener served with serve_with_incoming, and
        // without it a response written in two segments waits for the
        // client's delayed ACK (about 40 ms a ModelInfer).
        let incoming = TcpIncoming::from(listener).with_nodelay(Some(true));
        let mut builder = builder
            .layer(metrics::MetricsLayer::new(state.metrics.clone()))
            .layer(auth::AuthLayer::new(serve.auth))
            .layer(tower::util::MapRequestLayer::new(ceiling::cap(ceiling)));
        // What both builds serve; the full build's own services follow.
        let router = builder
            .add_service(kserve)
            .add_service(health)
            .add_service(catalog)
            .add_service(refl_v1)
            .add_service(refl_v1alpha);
        #[cfg(feature = "full")]
        let router = router
            .add_service(stream::input::marked(analysis))
            .add_service(search)
            .add_service(vocabulary)
            .add_service(training)
            .add_optional_service(receiver);
        #[cfg(not(feature = "full"))]
        let router = router.add_service(analysis);
        let task = tokio::spawn(router.serve_with_incoming_shutdown(incoming, async {
            let _ = stopped.await;
        }));
        Ok(Server {
            state,
            #[cfg(feature = "full")]
            search_registry,
            addr,
            metrics_addr,
            stop: Some(stop),
            task,
            metrics_stop,
            metrics_task,
            http,
            #[cfg(feature = "full")]
            sink,
            tracer: tracer_handle,
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Returns the bound Prometheus `/metrics` HTTP address when `--metrics-listen`
    /// is configured.
    pub fn metrics_addr(&self) -> Option<SocketAddr> {
        self.metrics_addr
    }

    /// The bound address of the HTTP/JSON edge when `--http-listen` is
    /// configured.
    pub fn http_addr(&self) -> Option<SocketAddr> {
        self.http.as_ref().map(|h| h.addr)
    }

    /// Renders the server's Prometheus metrics in text exposition format (`0.0.4`).
    pub fn metrics(&self) -> String {
        self.state.metrics.render(&self.state, metrics::Format::Text)
    }

    /// Loads every model and makes its sessions, then checks the
    /// configured analysis profiles against them. The error names the
    /// model, the call, its status, the field and the library's message,
    /// or the profile and what its check refused.
    pub async fn load(&self) -> std::result::Result<(), String> {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || {
            state.load()?;
            #[cfg(feature = "full")]
            state.profiles.check_pending(&state)?;
            state.mark_started();
            Ok(())
        })
        .await
        .map_err(|e| format!("loading failed: {e}"))?
    }

    /// Takes an idle session of `model` from its pool as a ModelInfer does,
    /// holding it until the returned value is dropped: TURBO_E_BUSY when
    /// every session is held.
    pub fn hold(&self, model: &str) -> api::Result<Held> {
        let (_, loaded) = self.state.ready(model, "")?;
        loaded.take()
    }

    /// Asks for a session of `model` in `priority`'s lane, as a call with
    /// an `x-turbo-priority` header does, and holds it until the value
    /// the future ends in is dropped. The ask has no deadline and joins
    /// its lane when the future is first polled.
    pub fn hold_in_lane(
        &self,
        model: &str,
        priority: Priority,
    ) -> api::Result<impl Future<Output = api::Result<Held>> + Send + 'static> {
        let (_, loaded) = self.state.ready(model, "")?;
        Ok(async move { loaded.acquire_async(priority, &deadline::Deadline::none()).await })
    }

    /// The rows `model`'s request batching holds queued, not yet sealed
    /// into a batch; 0 for a model that does not batch.
    pub fn batching_queued_rows(&self, model: &str) -> api::Result<usize> {
        let (_, loaded) = self.state.ready(model, "")?;
        Ok(loaded.batcher.as_ref().map_or(0, batching::Batcher::queued_rows))
    }

    /// Current `(interactive_queued, bulk_queued)` waiter counts for `model`.
    pub fn priority_queue_depths(&self, model: &str) -> api::Result<(usize, usize)> {
        let (_, loaded) = self.state.ready(model, "")?;
        Ok(loaded.queue_depths())
    }

    /// The streaming bulk analysis call's gauges: model executions
    /// since the server started, and the documents and bytes admitted
    /// and not yet answered across every stream right now, never over
    /// the advertised caps.
    pub fn stream_stats(&self) -> stream::Stats {
        self.state.stream.stats()
    }

    /// Marks the server as draining: `ServerReady` and `ModelReady` turn
    /// false and `grpc.health.v1.Health` reports `NOT_SERVING` on `Check`
    /// and `Watch` while requests in flight finish before `stop`.
    pub fn drain(&self) {
        self.state.drain();
    }

    /// Stops answering and waits for the server to finish, up to
    /// [`STOP_GRACE`], then for the documents queued for the sink, up to
    /// 10 seconds. See [`Self::stop_within`].
    pub async fn stop(self) {
        self.stop_within(STOP_GRACE).await;
    }

    /// [`Self::stop`] with the wait for calls in flight given: every open
    /// watch ends at once, and a call still open after `grace` (a stream
    /// its caller never closes) is cut. Answers whether every call ended
    /// by itself.
    pub async fn stop_within(self, grace: std::time::Duration) -> bool {
        self.stop_reporting(grace).await.clean
    }

    /// [`Self::stop_within`], answering with the sink forwarder's final
    /// counts as well: what the stop left unsent is in them (#2513).
    pub async fn stop_reporting(mut self, grace: std::time::Duration) -> Stopped {
        self.state.shutdown();
        #[cfg(feature = "full")]
        self.search_registry.stopping.send_replace(true);
        if let Some(s) = self.stop.take() {
            let _ = s.send(());
        }
        if let Some(s) = self.metrics_stop.take() {
            let _ = s.send(());
        }
        if let Some(h) = &mut self.http {
            h.close();
        }
        let mut clean = tokio::time::timeout(grace, &mut self.task).await.is_ok();
        if !clean {
            self.task.abort();
            let _ = (&mut self.task).await;
        }
        if let Some(h) = self.http.take() {
            clean &= h.finish(grace).await;
        }
        if let Some(m) = self.metrics_task.take() {
            let _ = m.await;
        }
        #[cfg(feature = "full")]
        let sink = self.close_sink(std::time::Duration::from_secs(10)).await;
        otel::TracerHandle::finish_after(self.tracer.take(), self).await;
        Stopped {
            clean,
            #[cfg(feature = "full")]
            sink,
        }
    }
}

/// How a server stopped.
#[derive(Debug, Clone, PartialEq)]
pub struct Stopped {
    /// Whether every call ended by itself within the grace.
    pub clean: bool,
    /// The sink forwarder's final counts; `None` without a sink.
    #[cfg(feature = "full")]
    pub sink: Option<SinkStats>,
}
