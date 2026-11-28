//! Loaded models, session pools, and runtime state. Models come and go
//! while serving: the analysis service's LoadBundle and UnloadBundle add
//! and remove entries, and every listing reads the current list.

pub(crate) mod gliner;

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use tokio::sync::watch;
use turbo::{
    TURBO_DTYPE_I32, TURBO_PLACE_PINNED, TURBO_TASK_EMBED, TURBO_TASK_EXTRACTIVE_QA, TURBO_TASK_RERANK,
    turbo_model_info, turbo_session_desc, turbo_session_info,
};

use crate::api::{self, *};
use crate::config::ModelConfig;
use crate::metrics::Metrics;
pub use crate::priority::Held;
use crate::priority::SessionPool;
use crate::results::over;
use crate::status::{SESSION_DESC, describe};
use crate::stream;

/// One session of a model, with its three pinned I32 buffers for raw token
/// rows, each [max_batch, max_seq]. Fields are dropped in order, children
/// first: the buffers, then the session.
pub(crate) struct Slot {
    /// ids, mask and types, and their host pointers.
    pub(crate) _buffers: [Buffer; 3],
    pub(crate) ptrs: [*mut u8; 3],
    /// turbo_session_get_info, read once at load: it is fixed at
    /// turbo_session_create.
    pub(crate) info: turbo_session_info,
    pub(crate) desc: turbo_session_desc,
    pub(crate) max_ranges: AtomicU32,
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
    pub(crate) rerank_calibration: crate::results::rerank_highlight::BundleCalibration,
    pub(crate) model: Model,
    pub(crate) task: u32,
    pub(crate) device: u32,
    pub(crate) device_info: turbo::turbo_device_info,
    pub(crate) revision: String,
    /// The head steps the bundle provides (`progressive::heads::available`).
    pub(crate) head_steps: Vec<String>,
    /// Stored vocabulary artifacts bound to this bundle at LoadBundle (#2013).
    pub(crate) vocabulary: crate::vocabulary::ResolvedVocabulary,
    pub(crate) pool: SessionPool,
    pub(crate) metrics: Arc<Metrics>,
}

/// A model the server serves: its name, its configuration, and its load
/// once load() has made it.
pub(crate) struct Served {
    pub(crate) name: String,
    pub(crate) config: ModelConfig,
    pub(crate) vocabulary: crate::vocabulary::ResolvedVocabulary,
    pub(crate) loaded: OnceLock<Arc<Loaded>>,
    pub(crate) gliner: OnceLock<Arc<turbo_gliner::Model>>,
    pub(crate) relations: OnceLock<Arc<turbo_relation::Gliner2Relations>>,
    pub(crate) progressive: crate::progressive::cache::ProgressiveCache,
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
    pub(crate) pii_policies: crate::pii_policy::NamedPolicies,
    /// What an inline policy's key references resolve through.
    pub(crate) pii_resolver: Arc<crate::pii_policy::ServerResolver>,
    /// Digest-pinned resolver and cache over the vocabulary store (#2013).
    pub(crate) vocabulary_resolver: Arc<crate::vocabulary::VocabularyResolver>,
    /// The analyzers AnalyzeQuery has built, by profile.
    pub(crate) query_analyzers: crate::results::analyze_query::AnalyzerCache,
}

fn not_found(name: &str) -> Failure {
    Failure::new(TURBO_E_BUNDLE_NOT_FOUND, 0, format!("no model {name} is served here"))
}

impl Served {
    fn new(name: String, config: ModelConfig, vocabulary: crate::vocabulary::ResolvedVocabulary) -> Arc<Self> {
        Arc::new(Self {
            name,
            config,
            vocabulary,
            loaded: OnceLock::new(),
            gliner: OnceLock::new(),
            relations: OnceLock::new(),
            progressive: Default::default(),
        })
    }
}

/// The most a server serves: sessions pile up pinned buffers, and every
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
            pii_policies: crate::pii_policy::NamedPolicies::default(),
            pii_resolver: Arc::default(),
            vocabulary_resolver: Arc::default(),
            query_analyzers: Default::default(),
        }
    }

    /// This state resolving vocabulary artifacts against `store`.
    pub(crate) fn with_vocabulary(mut self, store: Option<Arc<crate::vocabulary::Store>>) -> Self {
        self.vocabulary_resolver = Arc::new(crate::vocabulary::VocabularyResolver::new(store));
        self
    }

    /// This state serving `policies` by name.
    pub(crate) fn with_pii_policies(
        mut self,
        policies: crate::pii_policy::NamedPolicies,
        resolver: Arc<crate::pii_policy::ServerResolver>,
    ) -> Self {
        self.pii_policies = policies;
        self.pii_resolver = resolver;
        self
    }

    fn notify_health(&self) {
        self.health_tx.send_modify(|v| *v = v.wrapping_add(1));
    }

    /// True when the server is not draining and every configured model is loaded.
    pub(crate) fn is_ready(&self) -> bool {
        if self.draining.load(Ordering::Acquire) {
            return false;
        }
        self.models.read().unwrap_or_else(|e| e.into_inner()).iter().all(|m| gliner::is_loaded(m))
    }

    /// True when the server is draining.
    pub(crate) fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    /// True when `Server::stop` has been called.
    pub(crate) fn is_stopping(&self) -> bool {
        self.stopping.load(Ordering::Acquire)
    }

    /// Marks the server as draining and notifies health watchers.
    pub(crate) fn drain(&self) {
        if !self.draining.swap(true, Ordering::AcqRel) {
            self.notify_health();
        }
    }

    /// Marks the server as draining and stopping so active health watch
    /// streams emit their final `NOT_SERVING` frame and close cleanly.
    pub(crate) fn shutdown(&self) {
        self.draining.store(true, Ordering::Release);
        self.stopping.store(true, Ordering::Release);
        self.notify_health();
    }

    /// Subscribes to health state transitions.
    pub(crate) fn subscribe_health(&self) -> watch::Receiver<u64> {
        self.health_tx.subscribe()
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
        vocabulary: crate::vocabulary::ResolvedVocabulary,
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

    /// One model's load: its context, model, sessions and pinned buffers,
    /// published on its entry. The loading mutex is held by the caller, so
    /// this entry cannot load twice.
    fn load_model(&self, m: &Arc<Served>) -> std::result::Result<(), LoadError> {
        let res = self.load_model_inner(m);
        self.metrics.record_bundle_load(res.is_ok());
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
        if gliner::load(self, m)? {
            return Ok(());
        }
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
        let mut slots = Vec::new();
        for _ in 0..c.sessions {
            let session = model.session(&desc).map_err(fail("turbo_session_create", &SESSION_DESC))?;
            let si = session.info().map_err(fail("turbo_session_get_info", &[]))?;
            let slot_ranges = if desc.max_ranges == 0 { si.max_batch } else { desc.max_ranges };
            let alloc = || {
                let b = ctx
                    .alloc(TURBO_PLACE_PINNED, TURBO_DTYPE_I32, si.max_batch, si.max_seq)
                    .map_err(fail("turbo_buffer_alloc", &[]))?;
                Ok::<_, LoadError>((b.host_ptr().map_err(fail("turbo_buffer_host_ptr", &[]))?, b))
            };
            let ((a, ids), (b, mask), (t, types)) = (alloc()?, alloc()?, alloc()?);
            slots.push(Slot {
                _buffers: [ids, mask, types],
                ptrs: [a, b, t],
                info: si,
                desc,
                max_ranges: AtomicU32::new(slot_ranges),
                session,
            });
        }
        let head_steps = crate::progressive::heads::available(&c.bundle).map_err(fail("turbo_model_load", &[]))?;
        let rerank_calibration =
            crate::results::rerank_highlight::BundleCalibration::load_for_task(info.task, &c.bundle, &info);
        let pool = SessionPool::new(slots.len());
        let loaded = Loaded {
            slots,
            bundle: c.bundle.clone(),
            model_info: info,
            embed: OnceLock::new(),
            qa,
            rerank_calibration,
            model,
            task: info.task,
            device,
            device_info,
            revision: api::field(&info.revision),
            head_steps,
            vocabulary: m.vocabulary.clone(),
            pool,
            metrics: Arc::clone(&self.metrics),
        };
        // The caller holds the loading mutex: no other load can have set
        // this entry's load.
        let _ = m.loaded.set(Arc::new(loaded));
        self.notify_health();
        Ok(())
    }
}

/// A structured failure from loading a model or creating its sessions,
/// preserving the turbo status code, field index, and field name table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LoadError {
    pub model: String,
    pub call: &'static str,
    pub failure: Failure,
    pub fields: &'static [&'static str],
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "model {}: {}: {}", self.model, self.call, describe(&self.failure, self.fields))
    }
}

impl LoadError {
    /// Converts the load failure to its mapped gRPC Status with `turbo-code`
    /// and `turbo-field` trailing metadata.
    pub fn to_status(&self) -> tonic::Status {
        let msg = format!("model {}: {}: {}", self.model, self.call, self.failure.message);
        crate::status::to_status(&Failure::new(self.failure.code, self.failure.field, msg), self.fields)
    }
}

#[cfg(test)]
mod tests;
