//! Incremental, versioned [`VocabularyEvidenceStore`] and entry mutation helpers.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use turbo_analysis::Document;

use crate::similarity::fold_alias;

use super::codec::encode_store_bytes;
use super::codec_decode::decode_store_bytes;
use super::error::TrainerError;
use super::extract_doc::ingest_analysis_document;
use super::pii_filter::{PiiFilterConfig, PiiTag};
use super::types::{
    BroaderCueKind, ConceptLinkEvidence, EvidencePointer, MAX_CUES_PER_TERM, RelationEvidence, SyntacticBroaderCue,
    TermEvidenceEntry, TermEvidenceKey, VariantCueKind, VariantSurfaceCue, VocabularyEvidenceSnapshot,
    normalize_lang_tag,
};

/// Incremental, versioned vocabulary evidence store keyed by `(folded_surface, language)`.
///
/// Holds counts, entity kinds, POS/lemmas, dependency cues, coreference/abbreviation
/// variants, relations, existing concept links, categories, dates, keyword scores,
/// bounded `(doc_id, span)` pointers, and at most one context sentence per term.
#[derive(Clone, Debug)]
pub struct VocabularyEvidenceStore {
    snapshot_version: u64,
    documents_ingested: u64,
    next_doc_seq: u64,
    default_language: String,
    pii_filter: PiiFilterConfig,
    entries: BTreeMap<TermEvidenceKey, TermEvidenceEntry>,
}

impl VocabularyEvidenceStore {
    /// Creates a new empty store with validated `pii_filter` and default language `"en"`.
    pub fn new(pii_filter: PiiFilterConfig) -> Result<Self, TrainerError> {
        let pii_filter = pii_filter.normalized()?;
        Ok(Self {
            snapshot_version: 0,
            documents_ingested: 0,
            next_doc_seq: 0,
            default_language: "en".to_owned(),
            pii_filter,
            entries: BTreeMap::new(),
        })
    }

    /// Creates a store with default PII filtering (`enabled = true`, all PII spans excluded).
    pub fn with_default_pii_filter() -> Self {
        Self::new(PiiFilterConfig::default()).expect("default PiiFilterConfig is valid")
    }

    /// Overrides the fallback BCP 47 language tag used when a document carries no `turbo:language` layer.
    pub fn with_default_language(mut self, language: impl Into<String>) -> Result<Self, TrainerError> {
        self.set_default_language(&language.into())?;
        Ok(self)
    }

    /// Changes the fallback language of a store in place. A blank tag is refused and changes nothing.
    pub fn set_default_language(&mut self, language: &str) -> Result<(), TrainerError> {
        if language.trim().is_empty() {
            return Err(TrainerError::InvalidConfig {
                field: "default_language",
                detail: "default_language must not be empty or blank".into(),
            });
        }
        self.default_language = normalize_lang_tag(language);
        Ok(())
    }

    pub fn snapshot_version(&self) -> u64 {
        self.snapshot_version
    }

    pub fn documents_ingested(&self) -> u64 {
        self.documents_ingested
    }

    pub fn default_language(&self) -> &str {
        &self.default_language
    }

    pub fn pii_filter(&self) -> &PiiFilterConfig {
        &self.pii_filter
    }

    /// Updates the store's active [`PiiFilterConfig`] after validating permission references.
    pub fn set_pii_filter(&mut self, pii_filter: PiiFilterConfig) -> Result<(), TrainerError> {
        self.pii_filter = pii_filter.normalized()?;
        self.snapshot_version = self.snapshot_version.saturating_add(1);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &BTreeMap<TermEvidenceKey, TermEvidenceEntry> {
        &self.entries
    }

    pub fn get(&self, key: &TermEvidenceKey) -> Option<&TermEvidenceEntry> {
        self.entries.get(key)
    }

    /// Captures an immutable point-in-time [`VocabularyEvidenceSnapshot`] for [`super::OntologyTrainer`].
    pub fn snapshot(&self) -> VocabularyEvidenceSnapshot {
        VocabularyEvidenceSnapshot {
            snapshot_version: self.snapshot_version,
            documents_ingested: self.documents_ingested,
            pii_filter: self.pii_filter.clone(),
            entries: self.entries.clone(),
        }
    }

    /// Ingests all available analysis layers from `doc` into the store as one atomic document revision.
    pub fn ingest_document(&mut self, doc_id: &str, doc: &Document) -> Result<usize, TrainerError> {
        ingest_analysis_document(self, doc_id, doc)
    }

    /// Opens a scoped [`super::DocumentEvidenceWriter`] for recording pre-projected
    /// document layers (such as a wire `TypedDocumentResult`) as one atomic document batch.
    pub fn begin_document_writer<'a>(
        &'a mut self,
        doc_id: impl Into<String>,
        raw_text: &'a str,
        language: Option<&str>,
        sentences: Vec<turbo_analysis::Span>,
        pii_guard: super::DocumentPiiGuard,
    ) -> super::DocumentEvidenceWriter<'a> {
        super::DocumentEvidenceWriter::new(self, doc_id, raw_text, language, sentences, pii_guard)
    }

    /// Begins a new logical document ingestion transaction and returns its internal sequence stamp.
    pub(crate) fn begin_document_batch(&mut self) -> u64 {
        self.next_doc_seq = self.next_doc_seq.saturating_add(1);
        self.documents_ingested = self.documents_ingested.saturating_add(1);
        self.snapshot_version = self.snapshot_version.saturating_add(1);
        self.next_doc_seq
    }

    pub(crate) fn from_decoded_parts(
        snapshot_version: u64,
        documents_ingested: u64,
        next_doc_seq: u64,
        default_language: String,
        pii_filter: PiiFilterConfig,
        entries: BTreeMap<TermEvidenceKey, TermEvidenceEntry>,
    ) -> Result<Self, TrainerError> {
        let pii_filter = pii_filter.normalized()?;
        Ok(Self { snapshot_version, documents_ingested, next_doc_seq, default_language, pii_filter, entries })
    }

    pub(crate) fn next_doc_seq(&self) -> u64 {
        self.next_doc_seq
    }

    /// Touches or creates an entry for `(surface, language)` inside document `doc_seq`.
    pub(crate) fn touch_term(
        &mut self,
        doc_seq: u64,
        surface: &str,
        language: &str,
        pointer: Option<EvidencePointer>,
        pii_tags: &[PiiTag],
        count_occurrence: bool,
    ) -> Option<&mut TermEvidenceEntry> {
        let folded = fold_alias(surface);
        if !is_worthy_folded_term(&folded) {
            return None;
        }
        let key = TermEvidenceKey::new(folded, language);
        let entry = self.entries.entry(key.clone()).or_insert_with(|| TermEvidenceEntry::new(key));
        entry.add_surface(surface);
        if count_occurrence {
            entry.term_count = entry.term_count.saturating_add(1);
            if entry.last_doc_seq != doc_seq {
                entry.doc_frequency = entry.doc_frequency.saturating_add(1);
                entry.last_doc_seq = doc_seq;
            }
        }
        if let Some(ptr) = pointer {
            entry.add_pointer(ptr);
        }
        entry.add_pii_tags(pii_tags);
        Some(entry)
    }

    /// Encodes the entire store state into deterministic `TEVS0001` binary snapshot bytes.
    pub fn encode_snapshot(&self) -> Vec<u8> {
        encode_store_bytes(self)
    }

    /// Restores a [`VocabularyEvidenceStore`] from `TEVS0001` binary snapshot bytes.
    pub fn decode_snapshot(bytes: &[u8]) -> Result<Self, TrainerError> {
        decode_store_bytes(bytes)
    }

    /// Atomically writes the binary store snapshot to `path`.
    pub fn save_to_path(&self, path: &Path) -> Result<(), TrainerError> {
        Self::write_snapshot(path, &self.encode_snapshot())
    }

    /// Writes the bytes of an [`Self::encode_snapshot`] to `path`, synced under
    /// another name first: `path` holds the old snapshot or the whole new one.
    pub fn write_snapshot(path: &Path, bytes: &[u8]) -> Result<(), TrainerError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| TrainerError::Io { path: parent.display().to_string(), detail: e.to_string() })?;
        }
        let tmp = path.with_extension("tevs.tmp");
        std::fs::File::create(&tmp)
            .and_then(|mut f| f.write_all(bytes).and_then(|()| f.sync_all()))
            .map_err(|e| TrainerError::Io { path: tmp.display().to_string(), detail: e.to_string() })?;
        std::fs::rename(&tmp, path)
            .map_err(|e| TrainerError::Io { path: path.display().to_string(), detail: e.to_string() })
    }

    /// Loads a [`VocabularyEvidenceStore`] from a binary snapshot file at `path`.
    pub fn load_from_path(path: &Path) -> Result<Self, TrainerError> {
        let bytes = std::fs::read(path)
            .map_err(|e| TrainerError::Io { path: path.display().to_string(), detail: e.to_string() })?;
        Self::decode_snapshot(&bytes)
    }
}

pub(crate) fn is_worthy_folded_term(folded: &str) -> bool {
    let trimmed = folded.trim();
    if trimmed.len() < 2 || trimmed.len() > 120 || !trimmed.chars().any(char::is_alphabetic) {
        return false;
    }
    if trimmed.split_whitespace().count() > 7 {
        return false;
    }
    !matches!(
        trimmed,
        "the"
            | "and"
            | "for"
            | "that"
            | "this"
            | "with"
            | "from"
            | "are"
            | "was"
            | "were"
            | "has"
            | "have"
            | "had"
            | "its"
            | "their"
            | "they"
            | "which"
            | "into"
            | "over"
            | "under"
            | "also"
            | "such"
            | "each"
            | "between"
    )
}

pub(crate) fn record_entity_on_entry(entry: &mut TermEvidenceEntry, kind: &str, score: f64) {
    let clean = kind.trim();
    if clean.is_empty() {
        return;
    }
    let clamped = if score.is_finite() { score.clamp(0.0, 1.0) } else { 0.0 };
    let slot = entry.entity_kinds.entry(clean.to_owned()).or_insert((clamped, 0));
    slot.0 = slot.0.max(clamped);
    slot.1 = slot.1.saturating_add(1);
}

pub(crate) fn push_broader_cue(
    entry: &mut TermEvidenceEntry,
    target_surface: &str,
    cue_kind: BroaderCueKind,
    pointer: EvidencePointer,
) {
    let target_folded = fold_alias(target_surface);
    if !is_worthy_folded_term(&target_folded) || target_folded == entry.key.folded_surface {
        return;
    }
    if let Some(existing) =
        entry.broader_cues.iter_mut().find(|c| c.target_folded == target_folded && c.cue_kind == cue_kind)
    {
        existing.count = existing.count.saturating_add(1);
    } else if entry.broader_cues.len() < MAX_CUES_PER_TERM {
        entry.broader_cues.push(SyntacticBroaderCue {
            target_folded,
            target_surface: target_surface.trim().to_owned(),
            cue_kind,
            count: 1,
            pointer,
        });
    }
}

pub(crate) fn push_variant_cue(
    entry: &mut TermEvidenceEntry,
    variant_surface: &str,
    cue_kind: VariantCueKind,
    pointer: EvidencePointer,
) {
    let variant_folded = fold_alias(variant_surface);
    if !is_worthy_folded_term(&variant_folded) || variant_folded == entry.key.folded_surface {
        return;
    }
    if let Some(existing) =
        entry.variant_cues.iter_mut().find(|c| c.variant_folded == variant_folded && c.cue_kind == cue_kind)
    {
        existing.count = existing.count.saturating_add(1);
    } else if entry.variant_cues.len() < MAX_CUES_PER_TERM {
        entry.variant_cues.push(VariantSurfaceCue {
            variant_folded,
            variant_surface: variant_surface.trim().to_owned(),
            cue_kind,
            count: 1,
            pointer,
        });
    }
}

pub(crate) fn push_relation_cue(entry: &mut TermEvidenceEntry, rel: RelationEvidence) {
    if !is_worthy_folded_term(&rel.target_folded) || rel.target_folded == entry.key.folded_surface {
        return;
    }
    if let Some(existing) = entry
        .relations
        .iter_mut()
        .find(|r| r.relation_kind == rel.relation_kind && r.target_folded == rel.target_folded)
    {
        existing.max_score = existing.max_score.max(rel.max_score);
        existing.count = existing.count.saturating_add(1);
    } else if entry.relations.len() < MAX_CUES_PER_TERM {
        entry.relations.push(rel);
    }
}

pub(crate) fn push_concept_link(
    entry: &mut TermEvidenceEntry,
    scheme_id: &str,
    concept_iri: &str,
    score: f64,
    pointer: EvidencePointer,
) {
    let iri = concept_iri.trim();
    if iri.is_empty() {
        return;
    }
    let clamped = if score.is_finite() { score.clamp(0.0, 1.0) } else { 0.0 };
    if let Some(existing) = entry.existing_links.iter_mut().find(|l| l.concept_iri == iri) {
        existing.max_score = existing.max_score.max(clamped);
        existing.count = existing.count.saturating_add(1);
    } else if entry.existing_links.len() < MAX_CUES_PER_TERM {
        entry.existing_links.push(ConceptLinkEvidence {
            scheme_id: scheme_id.trim().to_owned(),
            concept_iri: iri.to_owned(),
            max_score: clamped,
            count: 1,
            pointer,
        });
    }
}
