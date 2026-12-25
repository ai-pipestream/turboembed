//! Concurrent [`VocabularyEvidenceHook`] and [`EvidenceCaptureStep`] pipeline step.

use std::any::Any;
use std::sync::{Arc, RwLock};

use turbo_analysis::annotate::{AnchorUse, Step};
use turbo_analysis::{Document, Edges, Error, Groups, Key, KeyId, Span, View};
use turbo_analysis_layers::{
    Abbreviations, Categories, Concepts, Dependencies, DocumentDate, DocumentEntities, Entities, Language, Lemmas,
    PhraseChunks, Phrases, Pii, PiiCandidates, PosTags, Sentences, Temporals, Terms, Tokens, WordDependencies,
    WordLemmas, WordPosTags, Words,
};
use turbo_coref::Mentions;
use turbo_glossary_layers::GlossaryTerms;
use turbo_keywords::Keywords;

use crate::layer::LinkedEntities;

use super::error::TrainerError;
use super::pii_filter::PiiTag;
use super::store::{VocabularyEvidenceStore, record_entity_on_entry};
use super::types::{ContextSentenceSample, EvidencePointer, VocabularyEvidenceSnapshot};

/// Concurrent hook through which pipeline steps and sink receivers write vocabulary evidence.
#[derive(Clone, Debug)]
pub struct VocabularyEvidenceHook {
    store: Arc<RwLock<VocabularyEvidenceStore>>,
}

impl VocabularyEvidenceHook {
    /// Wraps `store` in a thread-safe [`VocabularyEvidenceHook`].
    pub fn new(store: VocabularyEvidenceStore) -> Self {
        Self { store: Arc::new(RwLock::new(store)) }
    }

    /// Wraps an existing `Arc<RwLock<VocabularyEvidenceStore>>`.
    pub fn from_shared(store: Arc<RwLock<VocabularyEvidenceStore>>) -> Self {
        Self { store }
    }

    /// Borrows the underlying `Arc<RwLock<VocabularyEvidenceStore>>`.
    pub fn shared_store(&self) -> &Arc<RwLock<VocabularyEvidenceStore>> {
        &self.store
    }

    /// Ingests all layers of `doc` under `doc_id`.
    pub fn ingest_document(&self, doc_id: &str, doc: &Document) -> Result<usize, TrainerError> {
        let mut guard = self.store.write().unwrap_or_else(|e| e.into_inner());
        guard.ingest_document(doc_id, doc)
    }

    /// Ingests `doc` as the next document of `prefix`: `"<prefix>-<n>"`, `n`
    /// being the documents counted so far. The number is read under the lock
    /// that counts the document, so a document that is not counted (an empty
    /// one) takes none, and no two counted ones share an id.
    fn ingest_numbered(&self, prefix: &str, doc: &Document) -> Result<usize, TrainerError> {
        let mut guard = self.store.write().unwrap_or_else(|e| e.into_inner());
        let doc_id = format!("{prefix}-{}", guard.documents_ingested());
        guard.ingest_document(&doc_id, doc)
    }

    /// Records a standalone candidate term observation through the hook.
    /// Nothing says whether an observation is new or its document was sent
    /// again, so each one counts, and its document counts once by its id.
    pub fn record_candidate_term(
        &self,
        doc_id: &str,
        span: Span,
        surface: &str,
        language: &str,
        context_sentence: Option<(&str, Span, f64)>,
        pii_tags: &[PiiTag],
    ) {
        let mut guard = self.store.write().unwrap_or_else(|e| e.into_inner());
        let seq = guard.begin_observation(doc_id);
        let ptr = EvidencePointer { doc_id: doc_id.to_owned(), span };
        if let Some(entry) = guard.touch_term(seq, surface, language, Some(ptr), pii_tags, true)
            && let Some((sent, s_span, score)) = context_sentence
        {
            entry.update_context(ContextSentenceSample {
                sentence: sent.to_owned(),
                doc_id: doc_id.to_owned(),
                span: s_span,
                score,
                pii_tags: pii_tags.to_vec(),
            });
        }
    }

    /// Records an entity kind and confidence observation on `(surface, language)`.
    pub fn record_entity_kind(&self, surface: &str, language: &str, entity_kind: &str, score: f64) {
        let mut guard = self.store.write().unwrap_or_else(|e| e.into_inner());
        let seq = guard.current_doc_seq().max(1);
        if let Some(entry) = guard.touch_term(seq, surface, language, None, &[], false) {
            record_entity_on_entry(entry, entity_kind, score);
        }
    }

    /// Captures an immutable [`VocabularyEvidenceSnapshot`] of the current store state.
    pub fn snapshot(&self) -> VocabularyEvidenceSnapshot {
        let guard = self.store.read().unwrap_or_else(|e| e.into_inner());
        guard.snapshot()
    }

    /// Current monotonic `snapshot_version`.
    pub fn snapshot_version(&self) -> u64 {
        let guard = self.store.read().unwrap_or_else(|e| e.into_inner());
        guard.snapshot_version()
    }

    /// Total documents ingested into the underlying store.
    pub fn documents_ingested(&self) -> u64 {
        let guard = self.store.read().unwrap_or_else(|e| e.into_inner());
        guard.documents_ingested()
    }
}

/// [`turbo_analysis::Analyzer`] pipeline step that reads all upstream analysis
/// layers present on each [`Document`] and commits their candidate vocabulary
/// evidence into a [`VocabularyEvidenceHook`].
#[derive(Clone, Debug)]
pub struct EvidenceCaptureStep {
    hook: VocabularyEvidenceHook,
    doc_id_prefix: String,
}

impl EvidenceCaptureStep {
    pub const ID: &'static str = "turbo-entity-linker:vocabulary-evidence";
    pub const VERSION: &'static str = "1";

    /// Creates an [`EvidenceCaptureStep`] writing to `hook`.
    pub fn new(hook: VocabularyEvidenceHook) -> Self {
        Self { hook, doc_id_prefix: "doc".to_owned() }
    }

    /// Sets the correlation prefix used to name documents in `Analyzer::run`
    /// (`"<prefix>-<n>"`, `n` counting the documents the store has counted).
    pub fn with_doc_id_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.doc_id_prefix = prefix.into();
        self
    }

    pub fn hook(&self) -> &VocabularyEvidenceHook {
        &self.hook
    }

    fn optional_reads() -> Vec<KeyId> {
        vec![
            Key::<Sentences>::DEFAULT.id(),
            Key::<Tokens>::DEFAULT.id(),
            Key::<Terms>::DEFAULT.id(),
            Key::<PosTags>::DEFAULT.id(),
            Key::<Lemmas>::DEFAULT.id(),
            Key::<Words>::DEFAULT.id(),
            Key::<WordPosTags>::DEFAULT.id(),
            Key::<WordLemmas>::DEFAULT.id(),
            Key::<Dependencies<Tokens>>::DEFAULT.id(),
            Key::<WordDependencies>::DEFAULT.id(),
            Key::<PhraseChunks>::DEFAULT.id(),
            Key::<Phrases>::DEFAULT.id(),
            Key::<Entities>::DEFAULT.id(),
            Key::<Keywords>::DEFAULT.id(),
            Key::<GlossaryTerms>::DEFAULT.id(),
            Key::<Abbreviations>::DEFAULT.id(),
            Key::<Edges<Abbreviations, Abbreviations>>::DEFAULT.id(),
            Key::<Mentions>::DEFAULT.id(),
            Key::<Groups<Mentions>>::DEFAULT.id(),
            Key::<Groups<Entities>>::DEFAULT.id(),
            Key::<Edges<Entities, Entities>>::DEFAULT.id(),
            Key::<DocumentEntities>::DEFAULT.id(),
            Key::<LinkedEntities>::DEFAULT.id(),
            Key::<Concepts>::DEFAULT.id(),
            Key::<Categories>::DEFAULT.id(),
            Key::<Language>::DEFAULT.id(),
            Key::<DocumentDate>::DEFAULT.id(),
            Key::<Temporals>::DEFAULT.id(),
            Key::<Pii>::DEFAULT.id(),
            Key::<PiiCandidates>::DEFAULT.id(),
        ]
    }
}

impl Step for EvidenceCaptureStep {
    fn id(&self) -> &'static str {
        Self::ID
    }

    fn reads(&self) -> Vec<KeyId> {
        let mut r = vec![Key::<View>::DEFAULT.id()];
        r.extend(Self::optional_reads());
        r
    }

    fn required(&self) -> Vec<bool> {
        let opt = Self::optional_reads();
        let mut req = Vec::with_capacity(1 + opt.len());
        req.push(true);
        req.resize(1 + opt.len(), false);
        req
    }

    fn writes(&self) -> Vec<KeyId> {
        Vec::new()
    }

    fn anchors(&self) -> Vec<AnchorUse> {
        Vec::new()
    }

    fn compute(&self, docs: &[Document]) -> Box<dyn Any + Send> {
        let mut results: Vec<Result<(), Error>> = Vec::with_capacity(docs.len());
        for doc in docs {
            let res = self
                .hook
                .ingest_numbered(&self.doc_id_prefix, doc)
                .map(|_| ())
                .map_err(|e| Error::Annotator { annotator: Self::ID, detail: e.to_string() });
            results.push(res);
        }
        Box::new(results)
    }

    fn store(&self, out: Box<dyn Any + Send>, _docs: &mut [Document], status: &mut [Result<(), Error>]) {
        let results = *out.downcast::<Vec<Result<(), Error>>>().expect("EvidenceCaptureStep output");
        for (i, res) in results.into_iter().enumerate() {
            if let Err(err) = res
                && status[i].is_ok()
            {
                status[i] = Err(err);
            }
        }
    }
}
