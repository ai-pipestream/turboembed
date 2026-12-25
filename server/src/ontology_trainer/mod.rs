//! `TurboOntologyTrainerService` implementation and `TurboSinkService`
//! incremental vocabulary evidence receiver + automatic threshold trainer.

#![cfg(feature = "full")]

mod auto;
mod convert;
mod keep;
mod records;
mod typed_ingest;
mod typed_tokens;

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use tonic::{Request, Response, Status};
use turbo::TURBO_TASK_EMBED;
use turbo_entity_linker::ConceptProviderOptions;
use turbo_entity_linker::vocabulary_capture::{
    ConceptEmbeddingSet, ConceptStatus, OntologyRevision, OntologyTrainer, PiiFilterConfig, TrainerConfig,
    VocabularyEvidenceStore,
};

use crate::api::{
    Failure, TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INTERNAL, TURBO_E_INVALID_ARGUMENT, TURBO_E_UNSUPPORTED_TASK,
};
use crate::kserve::Reply;
use crate::progressive::served_encoder_options;
use crate::proto::ontology::turbo_ontology_trainer_service_server::TurboOntologyTrainerService;
use crate::proto::ontology::{
    ConfigureOntologyEvidenceRequest, ConfigureOntologyEvidenceResponse, GetOntologyRevisionRequest,
    GetOntologyRevisionResponse, GetVocabularyEvidenceStatusRequest, GetVocabularyEvidenceStatusResponse,
    ListOntologyRevisionsRequest, ListOntologyRevisionsResponse, OntologyRevisionSummary, TrainOntologyRequest,
    TrainOntologyResponse, VocabularyEvidenceStatus,
};
use crate::proto::sink::DocumentSinkItem;
use crate::sink::SinkReceiver;
use crate::state::State;
use crate::status::to_status;

use auto::AutoRuns;
pub(crate) use keep::Keeper;
use keep::SnapshotFile;
use records::{AutoSettings, StoredRevision};

const MAX_STORED_REVISIONS: usize = 64;

struct RuntimeInner {
    store: VocabularyEvidenceStore,
    /// Whether the store changed since its file was last written. Without a
    /// file nothing reads it.
    unsaved: bool,
    /// Why the last save failed.
    snapshot_error: Option<String>,
    /// Why the last automatic training run failed.
    auto_train_error: Option<String>,
    /// Why the last save of the revisions and settings failed.
    records_error: Option<String>,
    revisions: Vec<StoredRevision>,
    /// The numbers of revisions no longer stored whose files are still there.
    dropped_revisions: Vec<u64>,
    /// Whether the settings below changed since they were last written.
    settings_unsaved: bool,
    /// The call that set them.
    auto_request: ConfigureOntologyEvidenceRequest,
    auto: AutoRuns,
    auto_train_interval: u64,
    auto_train_model: Option<String>,
    auto_train_config: Option<TrainerConfig>,
    auto_train_seed: Option<OntologyRevision>,
    last_auto_train_docs: u64,
}

/// Server-wide runtime holding the incremental [`VocabularyEvidenceStore`],
/// optional persistent snapshot path, automatic threshold trainer settings,
/// and generated [`OntologyRevision`] history.
pub struct OntologyTrainerRuntime {
    inner: Mutex<RuntimeInner>,
    /// Where the store is kept; `None` keeps it in memory only.
    file: Option<SnapshotFile>,
    /// The thread of the automatic training run, the last one or the one that goes.
    training: Mutex<Option<JoinHandle<()>>>,
}

impl OntologyTrainerRuntime {
    /// Opens or initializes an [`OntologyTrainerRuntime`], loading an existing
    /// `evidence.tevs` binary snapshot when `dir` is provided and already contains one,
    /// and the revisions and automatic training settings kept beside it.
    pub(crate) fn open(dir: Option<&PathBuf>) -> Result<Arc<Self>, String> {
        let path = dir.map(|d| d.join("evidence.tevs"));
        let store = match &path {
            Some(path) if path.is_file() => {
                VocabularyEvidenceStore::load_from_path(path).map_err(|e| format!("ontology evidence store: {e}"))?
            }
            Some(path) => {
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("ontology trainer dir '{}': {e}", parent.display()))?;
                }
                VocabularyEvidenceStore::with_default_pii_filter()
            }
            None => VocabularyEvidenceStore::with_default_pii_filter(),
        };
        let docs = store.documents_ingested();
        let mut inner = RuntimeInner {
            store,
            unsaved: false,
            snapshot_error: None,
            auto_train_error: None,
            records_error: None,
            revisions: Vec::new(),
            dropped_revisions: Vec::new(),
            settings_unsaved: false,
            auto_request: ConfigureOntologyEvidenceRequest::default(),
            auto: AutoRuns::default(),
            auto_train_interval: 0,
            auto_train_model: None,
            auto_train_config: None,
            auto_train_seed: None,
            last_auto_train_docs: docs,
        };
        if let Some(dir) = dir {
            inner.load_records(dir)?;
        }
        Ok(Arc::new(Self { inner: Mutex::new(inner), file: path.map(SnapshotFile::new), training: Mutex::new(None) }))
    }

    fn lock(&self) -> MutexGuard<'_, RuntimeInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Ingests an accepted `DocumentSinkItem` into the vocabulary evidence store
    /// and starts an automatic training run when `auto_train_document_interval` is
    /// reached. The run goes on a thread of its own, and [`Keeper`] writes the
    /// store's file, so the sink waits for neither.
    pub(crate) fn ingest_sink_item(self: &Arc<Self>, state: &Arc<State>, item: &DocumentSinkItem) {
        {
            let mut guard = self.lock();
            typed_ingest::ingest_sink_item(&mut guard.store, item);
            guard.unsaved = true;
        }
        if let Some(file) = &self.file {
            file.wake();
        }
        self.start_run_when_due(state);
    }

    /// Builds a [`SinkReceiver`] feeding accepted `TurboSinkService.StreamDocuments`
    /// items into `runtime` (and forwarding them to `chained` when present).
    pub(crate) fn wrap_sink_receiver(
        runtime: Arc<Self>,
        state: Arc<State>,
        chained: Option<SinkReceiver>,
    ) -> SinkReceiver {
        SinkReceiver::new(move |item: DocumentSinkItem| {
            runtime.ingest_sink_item(&state, &item);
            if let Some(next) = &chained {
                next.deliver(item);
            }
        })
    }

    fn status_snapshot(guard: &RuntimeInner) -> VocabularyEvidenceStatus {
        VocabularyEvidenceStatus {
            snapshot_version: guard.store.snapshot_version(),
            documents_ingested: guard.store.documents_ingested(),
            distinct_terms: guard.store.len() as u64,
            pii_filter: Some(convert::pii_filter_to_proto(guard.store.pii_filter())),
            revisions_count: guard.revisions.len() as u64,
            latest_revision_id: guard.revisions.last().map(|r| r.trained.0.revision_id.clone()),
            auto_train_document_interval: guard.auto_train_interval,
            snapshot_error: guard.snapshot_error.clone().or_else(|| guard.records_error.clone()),
            auto_train_error: guard.auto_train_error.clone(),
        }
    }
}

/// Tonic gRPC service wrapper for `TurboOntologyTrainerService`.
pub(crate) struct OntologyTrainerService {
    pub(crate) state: Arc<State>,
    pub(crate) runtime: Arc<OntologyTrainerRuntime>,
    pub(crate) admin: bool,
}

fn plain(f: Failure) -> Status {
    to_status(&f, &[])
}

fn require_admin(admin: bool, rpc: &str) -> Result<(), Status> {
    if admin {
        Ok(())
    } else {
        Err(Status::unimplemented(format!("{rpc} is an admin call; start turbo-kserve with --admin to serve it")))
    }
}

#[tonic::async_trait]
impl TurboOntologyTrainerService for OntologyTrainerService {
    async fn configure_ontology_evidence(
        &self,
        req: Request<ConfigureOntologyEvidenceRequest>,
    ) -> Reply<ConfigureOntologyEvidenceResponse> {
        require_admin(self.admin, "ConfigureOntologyEvidence")?;
        let req = req.into_inner();
        let new_pii: Option<PiiFilterConfig> =
            req.pii_filter.as_ref().map(|p| convert::pii_filter_from_proto(p, 1)).transpose().map_err(plain)?;
        let auto = AutoSettings::from_request(&req).map_err(plain)?;

        if req.auto_train_document_interval > 0 {
            let model_ok = req.auto_train_model.as_deref().map(str::trim).is_some_and(|s| !s.is_empty());
            if !model_ok {
                return Err(plain(Failure::new(
                    TURBO_E_INVALID_ARGUMENT,
                    4,
                    "auto_train_model is required when auto_train_document_interval > 0",
                )));
            }
            if !auto.has_config() {
                return Err(plain(Failure::new(
                    TURBO_E_INVALID_ARGUMENT,
                    5,
                    "auto_train_config is required when auto_train_document_interval > 0",
                )));
            }
        }

        // Every refusal comes before the first change, so a refused call leaves the
        // PII filter, the language and the automatic training as they were. The
        // filter is set first and is the only step below that can still refuse.
        if req.default_language.as_deref().is_some_and(|lang| lang.trim().is_empty()) {
            return Err(plain(Failure::new(
                TURBO_E_INVALID_ARGUMENT,
                2,
                "default_language must not be empty or blank",
            )));
        }

        {
            let mut guard = self.runtime.lock();
            guard.unsaved = true;
            if let Some(pii) = new_pii {
                guard.store.set_pii_filter(pii).map_err(|e| plain(convert::map_trainer_error(e, 1)))?;
            }
            if let Some(lang) = &req.default_language {
                guard.store.set_default_language(lang).map_err(|e| plain(convert::map_trainer_error(e, 2)))?;
            }
            guard.set_auto_train(req, auto);
            guard.settings_unsaved = true;
            guard.auto.settings += 1;
            guard.auto_train_error = None;
            guard.last_auto_train_docs = guard.store.documents_ingested();
        }
        // Saved before the answer: a filter turned back on stays on when the
        // server is killed right after.
        self.runtime.save_off_thread().await;
        let status = OntologyTrainerRuntime::status_snapshot(&self.runtime.lock());
        Ok(Response::new(ConfigureOntologyEvidenceResponse { status: Some(status) }))
    }

    async fn get_vocabulary_evidence_status(
        &self,
        _: Request<GetVocabularyEvidenceStatusRequest>,
    ) -> Reply<GetVocabularyEvidenceStatusResponse> {
        let guard = self.runtime.lock();
        let status = OntologyTrainerRuntime::status_snapshot(&guard);
        Ok(Response::new(GetVocabularyEvidenceStatusResponse { status: Some(status) }))
    }

    async fn train_ontology(&self, req: Request<TrainOntologyRequest>) -> Reply<TrainOntologyResponse> {
        require_admin(self.admin, "TrainOntology")?;
        let req = req.into_inner();
        let model_name = req.model.trim().to_owned();
        if model_name.is_empty() {
            return Err(plain(Failure::new(TURBO_E_INVALID_ARGUMENT, 1, "model: embedding bundle name is required")));
        }
        let Some(raw_cfg) = &req.config else {
            return Err(plain(Failure::new(TURBO_E_INVALID_ARGUMENT, 2, "config: OntologyTrainerConfig is required")));
        };
        let cfg = convert::trainer_config_from_proto(raw_cfg, 2).map_err(plain)?;
        if req.seed_revision.is_some() && req.seed_loaded_scheme.as_deref().is_some_and(|s| !s.trim().is_empty()) {
            return Err(plain(Failure::new(
                TURBO_E_INVALID_ARGUMENT,
                3,
                "specify at most one of seed_revision or seed_loaded_scheme",
            )));
        }

        let seed = if let Some(sr) = &req.seed_revision {
            Some(convert::revision_from_proto(sr, 3, "seed_revision").map_err(plain)?)
        } else if let Some(scheme_name) = req.seed_loaded_scheme.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let reg = self.state.concept_schemes.resolve(scheme_name, 4).map_err(plain)?;
            Some(OntologyRevision::from_concept_scheme(reg.scheme(), format!("loaded-{scheme_name}")))
        } else {
            None
        };

        let store = self.runtime.lock().store.clone();

        let state = Arc::clone(&self.state);
        let runtime = Arc::clone(&self.runtime);
        let register_scheme = req.register_concept_scheme;
        let register_name = req.register_name.clone();
        let include_proposed = req.include_proposed_in_registered_scheme;

        let (revision, embeddings) = tokio::task::spawn_blocking(move || -> Result<_, Failure> {
            let (rev, emb) = execute_training(&state, &model_name, &cfg, seed.as_ref(), &store.snapshot())?;
            if register_scheme {
                let scheme = rev
                    .to_concept_scheme(include_proposed)
                    .map_err(|e| Failure::new(TURBO_E_INVALID_ARGUMENT, 5, e.to_string()))?;
                state.concept_schemes.register_with_embeddings(
                    register_name.as_deref(),
                    scheme,
                    None,
                    ConceptProviderOptions::default(),
                    &emb,
                )?;
            }
            runtime.lock().push_revision(rev.clone(), emb.clone());
            // Kept before the answer, as the settings are.
            runtime.save_records();
            Ok((rev, emb))
        })
        .await
        .map_err(|e| plain(Failure::new(TURBO_E_INTERNAL, 0, format!("ontology training task failed: {e}"))))?
        .map_err(plain)?;

        Ok(Response::new(TrainOntologyResponse {
            revision: Some(convert::revision_to_proto(&revision)),
            embeddings: Some(convert::embeddings_to_proto(&embeddings)),
        }))
    }

    async fn list_ontology_revisions(
        &self,
        _: Request<ListOntologyRevisionsRequest>,
    ) -> Reply<ListOntologyRevisionsResponse> {
        let guard = self.runtime.lock();
        let revisions = guard
            .revisions
            .iter()
            .map(|stored| {
                let rev = &stored.trained.0;
                let proposed = rev.concepts.iter().filter(|c| c.status == ConceptStatus::Proposed).count() as u32;
                OntologyRevisionSummary {
                    revision_id: rev.revision_id.clone(),
                    parent_revision_id: rev.parent_revision_id.clone(),
                    snapshot_version: rev.snapshot_version,
                    scheme_id: rev.scheme.scheme_id.clone(),
                    total_concepts: rev.concepts.len() as u32,
                    proposed_concepts: proposed,
                }
            })
            .collect();
        Ok(Response::new(ListOntologyRevisionsResponse { revisions }))
    }

    async fn get_ontology_revision(
        &self,
        req: Request<GetOntologyRevisionRequest>,
    ) -> Reply<GetOntologyRevisionResponse> {
        let req = req.into_inner();
        let target = req.revision_id.trim();
        if target.is_empty() {
            return Err(plain(Failure::new(TURBO_E_INVALID_ARGUMENT, 1, "revision_id is required")));
        }
        let trained =
            self.runtime.lock().revisions.iter().map(|r| &r.trained).find(|t| t.0.revision_id == target).cloned();
        let Some(trained) = trained else {
            return Err(plain(Failure::new(
                TURBO_E_BUNDLE_NOT_FOUND,
                1,
                format!("ontology revision {target:?} not found"),
            )));
        };
        Ok(Response::new(GetOntologyRevisionResponse {
            revision: Some(convert::revision_to_proto(&trained.0)),
            embeddings: req.include_embeddings.then(|| convert::embeddings_to_proto(&trained.1)),
        }))
    }
}

fn execute_training(
    state: &State,
    model_name: &str,
    cfg: &TrainerConfig,
    seed: Option<&OntologyRevision>,
    snapshot: &turbo_entity_linker::vocabulary_capture::VocabularyEvidenceSnapshot,
) -> Result<(OntologyRevision, ConceptEmbeddingSet), Failure> {
    let (served, loaded) = state.ready(model_name, "")?;
    if loaded.task != TURBO_TASK_EMBED {
        return Err(Failure::new(
            TURBO_E_UNSUPPORTED_TASK,
            1,
            format!("model {model_name:?} is not an embedding bundle (TASK_EMBED)"),
        ));
    }
    let eo = served_encoder_options(&loaded);
    let mut encoder = served.progressive.concept_encoder(&loaded, &eo)?;
    OntologyTrainer::train(cfg, snapshot, seed, &mut encoder).map_err(|e| convert::map_trainer_error(e, 2))
}
