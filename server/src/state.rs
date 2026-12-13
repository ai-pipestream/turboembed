//! Loaded models, session pools, and runtime state. Models come and go
//! while serving: the analysis service's LoadBundle and UnloadBundle add
//! and remove entries, and every listing reads the current list.

// The light build reaches only part of this module (lib.rs).
#![cfg_attr(not(feature = "full"), allow(dead_code))]

mod error;
#[cfg(feature = "full")]
pub(crate) mod gliner;
/// The light build serves no GLiNER or relation package: a registration
/// is loaded when its bundle is, and a package is refused by the build's
/// name, as a full-only flag is.
#[cfg(not(feature = "full"))]
pub(crate) mod gliner {
    use super::{Failure, LoadError, PackageKind, Served, TURBO_E_UNSUPPORTED_TASK};

    pub(crate) fn is_loaded(m: &Served) -> bool {
        m.loaded.get().is_some()
    }

    pub(super) fn refuse(m: &Served) -> Result<(), LoadError> {
        let kind = match PackageKind::at(std::path::Path::new(&m.config.bundle)) {
            Some(PackageKind::Gliner) => "a GLiNER package",
            Some(PackageKind::Gliner2) => "a GLiNER2 package",
            None => return Ok(()),
        };
        let what = format!("{}: {kind}", m.config.bundle);
        let failure = Failure::new(TURBO_E_UNSUPPORTED_TASK, 0, crate::config::lite_refusal(&what));
        Err(LoadError { model: m.name.clone(), call: "turbo_model_load", failure, fields: &[] })
    }
}

/// The head package a bundle directory holds, by the files that mark it:
/// a GLiNER package's `gliner.json`, or a GLiNER2 package's tokens beside
/// its DeBERTa encoder. Both builds read a directory the same way.
#[derive(Clone, Copy)]
pub(crate) enum PackageKind {
    Gliner,
    Gliner2,
}

impl PackageKind {
    pub(crate) fn at(path: &std::path::Path) -> Option<Self> {
        if path.join("gliner.json").is_file() {
            Some(Self::Gliner)
        } else if path.join("added_tokens.json").is_file() && path.join("encoder/deberta.json").is_file() {
            Some(Self::Gliner2)
        } else {
            None
        }
    }
}
mod lifecycle;
pub(crate) mod swap;
pub(crate) mod warm;

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use tokio::sync::watch;
use turbo::{
    TURBO_DTYPE_I32, TURBO_PLACE_HOST, TURBO_PLACE_PINNED, TURBO_TASK_EMBED, TURBO_TASK_EXTRACTIVE_QA,
    TURBO_TASK_RERANK, turbo_model_info, turbo_session_desc, turbo_session_info,
};

use crate::api::{self, *};
use crate::config::ModelConfig;
use crate::metrics::Metrics;
pub use crate::priority::Held;
use crate::priority::SessionPool;
use crate::results::over;
use crate::status::SESSION_DESC;
use crate::stream;
pub(crate) use error::LoadError;

/// The stored vocabulary artifacts a registration binds; nothing in the
/// light build, which has no vocabulary store.
#[cfg(feature = "full")]
pub(crate) type BoundVocabulary = crate::vocabulary::ResolvedVocabulary;
#[cfg(not(feature = "full"))]
#[derive(Clone, Default)]
pub(crate) struct BoundVocabulary;

/// One session of a model, with its three I32 buffers for raw token rows,
/// each [max_batch, max_seq], placed by token_input_placement. Fields are
/// dropped in order, children first: the MLM workspace and buffers, then
/// the session.
pub(crate) struct Slot {
    pub(crate) mlm_work: Mutex<turbo::device::mlm::Work>,
    /// ids, mask and types, and their host pointers.
    pub(crate) _buffers: [Buffer; 3],
    pub(crate) ptrs: [*mut u8; 3],
    /// turbo_session_get_info, read once at load: it is fixed at
    /// turbo_session_create.
    pub(crate) info: turbo_session_info,
    pub(crate) desc: turbo_session_desc,
    pub(crate) max_ranges: AtomicU32,
    /// The series of the model this is a session of (#3240).
    pub(crate) series: Arc<crate::metrics::ModelMetrics>,
    pub(crate) session: Session,
}

impl Slot {
    pub(crate) fn max_ranges(&self) -> u32 {
        self.max_ranges.load(Ordering::Acquire)
    }
}

// The pointers are into the slot's own buffers, written only by the request
// that holds the slot.
unsafe impl Send for Slot {}
unsafe impl Sync for Slot {}

/// A loaded model and its sessions, dropped sessions first, then the model.
pub(crate) struct Loaded {
    pub(crate) slots: Vec<Slot>,
    pub(crate) bundle: String,
    pub(crate) model_info: turbo_model_info,
    pub(crate) embed: OnceLock<api::Result<crate::tasks::EmbedModel>>,
    pub(crate) qa: Option<crate::tasks::QaModel>,
    #[cfg(feature = "full")]
    pub(crate) rerank_calibration: crate::results::rerank_highlight::BundleCalibration,
    pub(crate) model: Model,
    pub(crate) task: u32,
    pub(crate) device: u32,
    pub(crate) device_label: crate::metrics::DeviceLabel,
    pub(crate) device_info: turbo::turbo_device_info,
    pub(crate) revision: String,
    /// The default token budget of an embedding text row; 0 for other
    /// tasks (`tasks::truncate_seq`).
    pub(crate) truncate_limit: u32,
    /// The head steps the bundle provides (`progressive::heads::available`).
    #[cfg(feature = "full")]
    pub(crate) head_steps: Vec<String>,
    /// Stored vocabulary artifacts bound to this bundle at LoadBundle (#2013).
    pub(crate) vocabulary: BoundVocabulary,
    pub(crate) pool: SessionPool,
    pub(crate) metrics: Arc<Metrics>,
    /// This model's own series, under its served name (#3240).
    pub(crate) series: Arc<crate::metrics::ModelMetrics>,
    /// Gathers concurrent ModelInfer calls into one batch when the
    /// model's `--batching` settings ask for it (docs/grpc.md).
    pub(crate) batcher: Option<crate::batching::Batcher>,
}

/// A model the server serves: its name, its configuration, and its load
/// once load() has made it.
pub(crate) struct Served {
    pub(crate) name: String,
    pub(crate) config: ModelConfig,
    pub(crate) vocabulary: BoundVocabulary,
    pub(crate) loaded: OnceLock<Arc<Loaded>>,
    #[cfg(feature = "full")]
    pub(crate) gliner: OnceLock<Arc<turbo_gliner::Model>>,
    #[cfg(feature = "full")]
    pub(crate) relations: OnceLock<Arc<turbo_relation::Gliner2Relations>>,
    pub(crate) placement: OnceLock<crate::capabilities::Placement>,
    #[cfg(feature = "full")]
    pub(crate) progressive: crate::progressive::cache::ProgressiveCache,
    /// What a config reload settled before it loads this registration
    /// off the list (`swap.rs`); None for every other registration.
    pub(crate) staged: Option<swap::Staged>,
}

/// Dropped models first, then contexts, then the runtime.
pub(crate) struct State {
    /// The served models, in serve order; LoadBundle and UnloadBundle
    /// add and remove entries while serving.
    pub(crate) models: RwLock<Vec<Arc<Served>>>,
    pub(crate) contexts: Mutex<Vec<(u32, Arc<Context>)>>,
    pub(crate) runtime: OnceLock<Runtime>,
    /// The streaming bulk analysis call's server-wide state, shared by
    /// every stream of this server.
    pub(crate) stream: Arc<stream::Shared>,
    /// Server-wide Prometheus metrics registry.
    pub(crate) metrics: Arc<Metrics>,
    /// Set once the server begins draining before shutdown.
    draining: AtomicBool,
    /// Set once `Server::stop` closes active health watch streams.
    stopping: AtomicBool,
    /// Notifies `grpc.health.v1.Health/Watch` subscribers of state changes.
    health_tx: watch::Sender<u64>,
    /// Serializes load(): one load at a time, so two LoadBundle calls
    /// never load the same new model twice.
    loading: Mutex<()>,
    /// The redaction policies loaded and converted at start, by id.
    #[cfg(feature = "full")]
    pub(crate) pii_policies: crate::pii_policy::NamedPolicies,
    /// What an inline policy's key references resolve through.
    #[cfg(feature = "full")]
    pub(crate) pii_resolver: Arc<crate::pii_policy::ServerResolver>,
    /// Digest-pinned resolver and cache over the vocabulary store (#2013).
    #[cfg(feature = "full")]
    pub(crate) vocabulary_resolver: Arc<crate::vocabulary::VocabularyResolver>,
    /// The analyzers AnalyzeQuery has built, by profile.
    #[cfg(feature = "full")]
    pub(crate) query_analyzers: crate::results::analyze_query::AnalyzerCache,
    /// The operator's analysis profiles from the config file (#3523).
    #[cfg(feature = "full")]
    pub(crate) profiles: crate::progressive::configured::Profiles,
    /// The `--batching` settings a model's load reads its own from; a
    /// config reload replaces them with the file's new ones.
    batching: RwLock<Vec<crate::config::BatchingConfig>>,
    /// Set once `Server::load` has loaded the models given at start and
    /// checked the profiles: a config reload waits for it.
    started: AtomicBool,
    /// Reads the `--config` file again (SIGHUP, ReloadConfig); None
    /// without one.
    pub(crate) reloader: Option<crate::reload::Reloader>,
    /// Optional OTLP trace exporter (`None` when tracing is off).
    pub(crate) tracer: Option<Arc<crate::otel::Tracer>>,
    /// The gRPC methods this server answers (`capabilities::methods`),
    /// which the capability listing reports.
    pub(crate) methods: Vec<String>,
}

pub(crate) fn not_found(name: &str) -> Failure {
    Failure::new(TURBO_E_BUNDLE_NOT_FOUND, 0, format!("no model {name} is served here"))
}

impl Served {
    fn new(name: String, config: ModelConfig, vocabulary: BoundVocabulary) -> Arc<Self> {
        Arc::new(Self {
            name,
            config,
            vocabulary,
            loaded: OnceLock::new(),
            #[cfg(feature = "full")]
            gliner: OnceLock::new(),
            #[cfg(feature = "full")]
            relations: OnceLock::new(),
            placement: OnceLock::new(),
            #[cfg(feature = "full")]
            progressive: Default::default(),
            staged: None,
        })
    }
}

/// The most a server serves: sessions pile up input buffers, and every
/// served name holds a loaded model. LoadBundle refuses past these with
/// TURBO_E_CAPACITY naming the limit; the capability listing shows them.
pub(crate) const MAX_SESSIONS_PER_MODEL: u32 = 32;
pub(crate) const MAX_LOADED_MODELS: usize = 64;

impl State {
    pub(crate) fn new(names: Vec<String>, models: Vec<ModelConfig>) -> Self {
        let (health_tx, _) = watch::channel(0);
        let metrics = Metrics::new();
        Self {
            models: RwLock::new(
                names.into_iter().zip(models).map(|(n, c)| Served::new(n, c, Default::default())).collect(),
            ),
            runtime: OnceLock::new(),
            contexts: Mutex::new(Vec::new()),
            stream: stream::Shared::with_metrics(Arc::clone(&metrics)),
            metrics,
            draining: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            health_tx,
            loading: Mutex::new(()),
            #[cfg(feature = "full")]
            pii_policies: crate::pii_policy::NamedPolicies::default(),
            #[cfg(feature = "full")]
            pii_resolver: Arc::default(),
            #[cfg(feature = "full")]
            vocabulary_resolver: Arc::default(),
            #[cfg(feature = "full")]
            query_analyzers: Default::default(),
            #[cfg(feature = "full")]
            profiles: Default::default(),
            batching: RwLock::default(),
            started: AtomicBool::new(false),
            reloader: None,
            tracer: None,
            methods: Vec::new(),
        }
    }

    /// Attaches an OTLP trace exporter when tracing is enabled.
    pub(crate) fn with_tracer(mut self, tracer: Option<Arc<crate::otel::Tracer>>) -> Self {
        self.tracer = tracer;
        self
    }

    /// This state batching ModelInfer calls as `batching` says.
    pub(crate) fn with_batching(mut self, batching: Vec<crate::config::BatchingConfig>) -> Self {
        self.batching = RwLock::new(batching);
        self
    }

    /// This state listing `methods` as the calls its server answers.
    pub(crate) fn with_methods(mut self, methods: Vec<String>) -> Self {
        self.methods = methods;
        self
    }

    /// This state resolving vocabulary artifacts against `store`.
    #[cfg(feature = "full")]
    pub(crate) fn with_vocabulary(mut self, store: Option<Arc<crate::vocabulary::Store>>) -> Self {
        self.vocabulary_resolver = Arc::new(crate::vocabulary::VocabularyResolver::new(store));
        self
    }

    /// This state serving `policies` by name.
    #[cfg(feature = "full")]
    pub(crate) fn with_pii_policies(
        mut self,
        policies: crate::pii_policy::NamedPolicies,
        resolver: Arc<crate::pii_policy::ServerResolver>,
    ) -> Self {
        self.pii_policies = policies;
        self.pii_resolver = resolver;
        self
    }

    /// The served model and, when it is loaded, its load. The answer is
    /// a snapshot: a load or unload after it returns does not change it.
    /// No name is cloned: the Arc names the registration.
    pub(crate) fn peek(&self, name: &str) -> api::Result<(Arc<Served>, Option<Arc<Loaded>>)> {
        let models = self.models.read().unwrap_or_else(|e| e.into_inner());
        let m = models.iter().find(|m| m.name == name).ok_or_else(|| not_found(name))?;
        Ok((m.clone(), m.loaded.get().cloned()))
    }

    /// A ready registration of any supported kind (`loaded`, `gliner`, or `relations`).
    pub(crate) fn ready_served(&self, name: &str) -> api::Result<Arc<Served>> {
        let (m, _) = self.peek(name)?;
        if !gliner::is_loaded(&m) {
            return Err(Failure::new(TURBO_E_INVALID_STATE, 0, format!("model {} is not loaded yet", m.name)));
        }
        Ok(m)
    }

    /// A ready model, the version empty or its revision.
    pub(crate) fn ready(&self, name: &str, version: &str) -> api::Result<(Arc<Served>, Arc<Loaded>)> {
        let (m, loaded) = self.peek(name)?;
        let l = loaded
            .ok_or_else(|| Failure::new(TURBO_E_INVALID_STATE, 0, format!("model {} is not loaded yet", m.name)))?;
        if !version.is_empty() && version != l.revision {
            let msg = format!("model {} has version {}, not {version}", m.name, l.revision);
            return Err(Failure::new(TURBO_E_BUNDLE_NOT_FOUND, 0, msg));
        }
        Ok((m, l))
    }

    /// The served models as they are now: name, configuration and load,
    /// in serve order.
    pub(crate) fn listing(&self) -> Vec<Arc<Served>> {
        self.models.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Starts serving a model: it lists from here on, not loaded yet, and
    /// load() makes it. The name must not be served already, and the
    /// served-models cap must not be hit. The returned registration is
    /// the caller's identity for loading and for rolling back: the same
    /// name re-registered is a different registration.
    pub(crate) fn add(&self, name: String, config: ModelConfig) -> api::Result<Arc<Served>> {
        self.add_with_vocabulary(name, config, Default::default())
    }

    pub(crate) fn add_with_vocabulary(
        &self,
        name: String,
        config: ModelConfig,
        vocabulary: BoundVocabulary,
    ) -> api::Result<Arc<Served>> {
        let mut models = self.models.write().unwrap_or_else(|e| e.into_inner());
        if models.iter().any(|m| m.name == name) {
            return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, 0, format!("a model named {name} is already served")));
        }
        if models.len() >= MAX_LOADED_MODELS {
            return Err(over("max_loaded_models", "served models", models.len() as u64 + 1));
        }
        let m = Served::new(name, config, vocabulary);
        models.push(m.clone());
        drop(models);
        self.notify_health();
        Ok(m)
    }

    /// Removes the caller's own registration under the write lock when it
    /// is still the entry the caller registered, so a concurrent unload
    /// and re-registration of the same name is never touched.
    pub(crate) fn remove_if(&self, expected: &Arc<Served>) -> api::Result<()> {
        let mut models = self.models.write().unwrap_or_else(|e| e.into_inner());
        let removed = models.iter().position(|m| Arc::ptr_eq(m, expected)).map(|i| models.remove(i)).is_some();
        drop(models);
        if removed {
            self.notify_health();
        }
        Ok(())
    }

    /// Stops serving a name. Sessions a request still holds finish: the
    /// load outlives its entry through the holders' Arcs, and is dropped
    /// with the last of them.
    pub(crate) fn remove(&self, name: &str) -> api::Result<()> {
        let mut models = self.models.write().unwrap_or_else(|e| e.into_inner());
        let i = models.iter().position(|m| m.name == name).ok_or_else(|| not_found(name))?;
        models.remove(i);
        drop(models);
        self.metrics.record_bundle_unload();
        self.notify_health();
        Ok(())
    }

    /// Loads every model in order, stopping at the first failure with the
    /// call, its status, the field it names and the library's message.
    /// One load at a time, so concurrent loads cannot load one new model
    /// twice.
    pub(crate) fn load(&self) -> std::result::Result<(), String> {
        let _one = self.loading.lock().unwrap_or_else(|e| e.into_inner());
        for m in self.listing() {
            if !gliner::is_loaded(&m) {
                self.load_model(&m).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// Loads exactly the registration given; an already loaded one is a
    /// no-op. Every other registration is untouched, and a same-named
    /// replacement is a different registration, so one LoadBundle's
    /// failure cannot fail or roll back another's.
    pub(crate) fn load_one(&self, m: &Arc<Served>) -> std::result::Result<(), LoadError> {
        let _one = self.loading.lock().unwrap_or_else(|e| e.into_inner());
        if !gliner::is_loaded(m) {
            self.load_model(m)?;
        }
        Ok(())
    }

    /// One model's load: its context, model, sessions and input buffers,
    /// published on its entry. The loading mutex is held by the caller, so
    /// this entry cannot load twice.
    fn load_model(&self, m: &Arc<Served>) -> std::result::Result<(), LoadError> {
        let res = self.load_model_inner(m);
        self.metrics.record_bundle_load(res.is_ok());
        if let (Ok(()), Some(p)) = (&res, m.placement.get()) {
            p.log_stderr(&m.name);
        }
        res
    }

    /// The server's runtime, created on first use.
    pub(crate) fn runtime(&self) -> crate::api::Result<&Runtime> {
        match self.runtime.get() {
            Some(rt) => Ok(rt),
            None => {
                let rt = Runtime::create()?;
                Ok(self.runtime.get_or_init(|| rt))
            }
        }
    }

    fn load_model_inner(&self, m: &Arc<Served>) -> std::result::Result<(), LoadError> {
        #[cfg(feature = "full")]
        if gliner::load(self, m)? {
            return Ok(());
        }
        #[cfg(not(feature = "full"))]
        gliner::refuse(m)?;
        let fail = |call: &'static str, fields: &'static [&'static str]| {
            let model = m.name.clone();
            move |failure: Failure| LoadError { model, call, failure, fields }
        };
        let rt = self.runtime().map_err(fail("turbo_runtime_create", &[]))?;
        let c = &m.config;
        let select_task = crate::tasks::peek_task(&c.bundle).map_err(fail("turbo_model_load", &[]))?;
        let call =
            if c.device == crate::config::Device::Select { "turbo_runtime_select" } else { "turbo_context_create" };
        let device = crate::device::resolve(rt, c.device, select_task).map_err(fail(call, &[]))?;
        let ctx = {
            let mut contexts = self.contexts.lock().unwrap_or_else(|e| e.into_inner());
            if !contexts.iter().any(|(d, _)| *d == device) {
                let ctx = rt.context(device).map_err(fail("turbo_context_create", &[]))?;
                contexts.push((device, Arc::new(ctx)));
            }
            contexts.iter().find(|(d, _)| *d == device).unwrap().1.clone()
        };
        let model = ctx.load(&c.bundle).map_err(fail("turbo_model_load", &[]))?;
        let info = model.info().map_err(fail("turbo_model_get_info", &[]))?;
        let device_info = rt.device_info(device).map_err(fail("turbo_runtime_device_info", &[]))?;
        if !matches!(info.task, TURBO_TASK_EMBED | TURBO_TASK_RERANK | TURBO_TASK_EXTRACTIVE_QA) {
            let f = Failure::new(TURBO_E_UNSUPPORTED_TASK, 0, format!("unsupported task {}", info.task));
            return Err(fail("turbo_model_get_info", &[])(f));
        }
        let qa = if info.task == TURBO_TASK_EXTRACTIVE_QA {
            Some(crate::tasks::QaModel::load(&c.bundle).map_err(fail("turbo_model_load", &[]))?)
        } else {
            None
        };
        let max_ranges = if info.task == TURBO_TASK_EXTRACTIVE_QA {
            let mb = if c.max_batch == 0 { info.max_batch } else { c.max_batch };
            let ms = if c.max_seq == 0 { info.max_seq } else { c.max_seq };
            mb.saturating_mul(ms)
        } else {
            0
        };
        let desc = turbo_session_desc {
            struct_size: size_of::<turbo_session_desc>() as u32,
            max_batch: c.max_batch,
            max_seq: c.max_seq,
            precision: c.precision,
            tuning: 0,
            tuning_budget_ms: 0,
            cpu_threads: 0,
            max_ranges,
        };
        let input_placement = token_input_placement(&api::field(&device_info.backend));
        // A reload's replacement keeps the series of the load it replaces.
        let series = m.staged.as_ref().and_then(|s| s.series.clone()).unwrap_or_default();
        let mut slots = Vec::new();
        for _ in 0..c.sessions {
            let session = model.session(&desc).map_err(fail("turbo_session_create", &SESSION_DESC))?;
            let si = session.info().map_err(fail("turbo_session_get_info", &[]))?;
            let slot_ranges = if desc.max_ranges == 0 { si.max_batch } else { desc.max_ranges };
            let alloc = || {
                let b = ctx
                    .alloc(input_placement, TURBO_DTYPE_I32, si.max_batch, si.max_seq)
                    .map_err(fail("turbo_buffer_alloc", &[]))?;
                Ok::<_, LoadError>((b.host_ptr().map_err(fail("turbo_buffer_host_ptr", &[]))?, b))
            };
            let ((a, ids), (b, mask), (t, types)) = (alloc()?, alloc()?, alloc()?);
            slots.push(Slot {
                mlm_work: Mutex::new(turbo::device::mlm::Work::default()),
                _buffers: [ids, mask, types],
                ptrs: [a, b, t],
                info: si,
                desc,
                max_ranges: AtomicU32::new(slot_ranges),
                series: Arc::clone(&series),
                session,
            });
        }
        #[cfg(feature = "full")]
        let head_steps = crate::progressive::heads::available(&c.bundle).map_err(fail("turbo_model_load", &[]))?;
        let truncate_limit = crate::tasks::truncate_seq(&c.bundle, &info).map_err(fail("turbo_model_load", &[]))?;
        #[cfg(feature = "full")]
        let rerank_calibration =
            crate::results::rerank_highlight::BundleCalibration::load_for_task(info.task, &c.bundle, &info);
        let placement = crate::capabilities::Placement::from_runtime(
            device,
            &device_info,
            slots[0].info.precision,
            slots[0].info.compute_dtype,
        )
        .map_err(fail("turbo_session_get_info", &[]))?;
        let device_label = placement.label;
        let pool = SessionPool::new(slots.len());
        let all = self.batching.read().unwrap_or_else(|e| e.into_inner());
        let batching = match &m.staged {
            Some(s) => s.batching.as_ref(),
            None => crate::config::BatchingConfig::for_model(&all, &m.name),
        };
        let batcher = crate::batching::Batcher::new(batching, slots[0].info.max_batch);
        drop(all);
        let loaded = Loaded {
            slots,
            bundle: c.bundle.clone(),
            model_info: info,
            embed: OnceLock::new(),
            qa,
            #[cfg(feature = "full")]
            rerank_calibration,
            model,
            task: info.task,
            device,
            device_label,
            device_info,
            revision: api::field(&info.revision),
            truncate_limit,
            #[cfg(feature = "full")]
            head_steps,
            vocabulary: m.vocabulary.clone(),
            pool,
            metrics: Arc::clone(&self.metrics),
            series,
            batcher,
        };
        // The caller holds the loading mutex: no other load can have set
        // this entry's load.
        let _ = m.placement.set(placement);
        let _ = m.loaded.set(Arc::new(loaded));
        self.notify_health();
        Ok(())
    }
}

/// The placement of a session's raw token buffers. The Intel NPU and
/// Hailo allocators take TURBO_PLACE_HOST only; every other backend gets
/// pinned host memory.
fn token_input_placement(backend: &str) -> u32 {
    if matches!(backend, "npu" | "hailo") { TURBO_PLACE_HOST } else { TURBO_PLACE_PINNED }
}

#[cfg(test)]
mod tests;
