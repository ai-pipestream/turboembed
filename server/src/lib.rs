//! The Open Inference Protocol (KServe v2), the analysis result layer
//! and the model catalog over gRPC, served from the library's C interface as
//! docs/kserve.md and docs/grpc-analysis.md map them. Without the `full`
//! feature it is the light build (docs/kserve-lite.md): KServe v2, Health,
//! the catalog, ProjectChunks and the admin calls LoadBundle, UnloadBundle
//! and ReloadConfig; every other call is UNIMPLEMENTED.

// The light build compiles the modules both builds share whole, and what
// only a full-only call reaches in them is unused there. Each such module
// carries an allow for the light build alone, so a module with no
// full-only half (`lite`, `config`, `edge` and the rest) is linted in full
// by the light lane, and the full build keeps these lints everywhere.

mod admin;
#[cfg(feature = "full")]
pub mod analysis;
pub mod api;
pub mod auth;
mod batching;
pub mod capabilities;
pub mod catalog;
mod ceiling;
#[cfg(feature = "full")]
pub mod concept_schemes;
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
#[cfg(feature = "full")]
pub mod ontology_trainer;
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
mod serve_options;
mod server_ops;
mod shutdown;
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
#[cfg(feature = "workbench")]
pub mod workbench;

pub use crate::auth::AuthConfig;
pub use crate::priority::{MAX_INTERACTIVE_BURST, MAX_QUEUE_DEPTH, PRIORITY_HEADER, Priority};
pub use crate::reload::Reloaded;
pub use crate::serve_options::Serve;
pub use crate::shutdown::Stopped;
pub use crate::state::Held;
pub use crate::tls::TlsConfig;

/// The messages and services of the protos.
pub mod proto;

use std::net::SocketAddr;
use std::sync::Arc;

use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tonic::transport::server::TcpIncoming;

use crate::config::ModelConfig;
use crate::proto::grpc_inference_service_server::GrpcInferenceServiceServer;
use crate::proto::health::health_server::HealthServer;
#[cfg(feature = "full")]
use crate::proto::ontology::turbo_ontology_trainer_service_server::TurboOntologyTrainerServiceServer;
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
use crate::sink::SinkForwarder;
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
    /// The server's own passes on models in doubt ([`state::down`]).
    rounds: JoinHandle<()>,
    metrics_stop: Option<oneshot::Sender<()>>,
    metrics_task: Option<JoinHandle<()>>,
    http: Option<edge::Listener>,
    #[cfg(feature = "workbench")]
    workbench: Option<turbo_web::Demo>,
    #[cfg(feature = "full")]
    sink: Option<Arc<SinkForwarder>>,
    #[cfg(feature = "full")]
    ontology: ontology_trainer::Keeper,
    tracer: Option<otel::TracerHandle>,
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
        #[cfg_attr(not(feature = "workbench"), allow(unused_mut))] mut serve: Serve,
    ) -> std::result::Result<Server, String> {
        if serve.zoo && serve.catalog.is_none() {
            return Err("zoo mode needs a model catalog".into());
        }
        if serve.prefetch && serve.catalog.is_none() {
            return Err("prefetch needs a model catalog".into());
        }
        if serve.catalog_user.is_some() && serve.catalog.is_none() && serve.zoo_home.is_none() {
            return Err("catalog user needs a model catalog or a zoo home".into());
        }
        if let Some(u) = &serve.catalog_user {
            u.parse::<turbo_zoo::UserId>().map_err(|_| config::refused("--catalog-user", u, "a user name"))?;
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
        let ontology_runtime = ontology_trainer::OntologyTrainerRuntime::open(serve.ontology_trainer_dir.as_ref())?;
        #[cfg(feature = "full")]
        let sink_served = serve.sink_receiver.is_some() || serve.ontology_trainer_sink;
        #[cfg(not(feature = "full"))]
        let sink_served = false;
        let (tracer, tracer_handle) = otel::Tracer::start_configured(serve.otlp.clone())?;
        let state = State::new(names, models)
            .with_batching(serve.batching.clone())
            .with_catalog(serve.catalog.clone(), serve.zoo_home.clone(), serve.catalog_user.clone(), serve.accept_terms)
            .with_reload(serve.reload.clone(), serve.catalog.clone())
            .with_methods(capabilities::methods(sink_served))
            .with_tracer(tracer);
        #[cfg(feature = "full")]
        let state = state
            .with_pii_policies(
                pii_policy::NamedPolicies::from_files(&serve.pii_policies, &resolver)?,
                resolver.shared(),
            )
            .with_exchange_rates(serve.exchange_rates)
            .with_vocabulary(store.clone())
            .with_concept_schemes(concept_schemes::ConceptSchemes::from_specs(serve.concept_schemes)?);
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
        #[cfg(feature = "workbench")]
        let workbench = match serve.workbench.take() {
            Some(w) => {
                let limits = turbo_web::Limits {
                    max_request_bytes: max_message_bytes,
                    max_reply_bytes,
                    max_stream_bytes: ceiling,
                };
                Some(w.start(addr, serve.tls.as_ref(), limits).await?)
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
        let analysis = Arc::new(lite::Analysis {
            state: state.clone(),
            admin: serve.admin,
            catalog: serve.catalog.clone(),
            pii_policy: serve.pii_output,
        });
        // The edge's routes over the analysis calls answer from here on.
        if let Some(edge) = &http {
            edge.serve_analysis(analysis.clone());
        }
        let analysis = AnalysisServiceServer::from_arc(analysis)
            .max_decoding_message_size(max_message_bytes)
            .max_encoding_message_size(max_reply_bytes);
        #[cfg(feature = "full")]
        let effective_receiver = if serve.ontology_trainer_sink {
            Some(ontology_trainer::OntologyTrainerRuntime::wrap_sink_receiver(
                Arc::clone(&ontology_runtime),
                Arc::clone(&state),
                serve.sink_receiver,
            ))
        } else {
            serve.sink_receiver
        };
        #[cfg(feature = "full")]
        let receiver = effective_receiver.map(|r| {
            TurboSinkServiceServer::new(r)
                .max_decoding_message_size(max_message_bytes)
                .max_encoding_message_size(max_reply_bytes)
        });
        #[cfg(feature = "full")]
        let ontology = TurboOntologyTrainerServiceServer::new(ontology_trainer::OntologyTrainerService {
            state: state.clone(),
            runtime: Arc::clone(&ontology_runtime),
            admin: serve.admin,
        })
        .max_decoding_message_size(max_message_bytes)
        .max_encoding_message_size(max_reply_bytes);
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
            .add_service(ontology)
            .add_service(training)
            .add_optional_service(receiver);
        #[cfg(not(feature = "full"))]
        let router = router.add_service(analysis);
        let task = tokio::spawn(router.serve_with_incoming_shutdown(incoming, async {
            let _ = stopped.await;
        }));
        let rounds = tokio::spawn(state::down::rounds(Arc::downgrade(&state), state::down::EVERY));
        Ok(Server {
            state,
            #[cfg(feature = "full")]
            search_registry,
            addr,
            metrics_addr,
            stop: Some(stop),
            task,
            rounds,
            metrics_stop,
            metrics_task,
            http,
            #[cfg(feature = "workbench")]
            workbench,
            #[cfg(feature = "full")]
            sink,
            #[cfg(feature = "full")]
            ontology: ontology_trainer::Keeper::start(ontology_runtime),
            tracer: tracer_handle,
        })
    }
}
