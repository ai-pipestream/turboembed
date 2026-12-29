//! Incremental, versioned [`VocabularyEvidenceStore`] and entry mutation helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;

use turbo_analysis::Document;

use crate::similarity::fold_alias;

use super::codec::encode_store_bytes;
use super::codec_decode::decode_store_bytes;
use super::error::TrainerError;
use super::extract_doc::ingest_analysis_document;
use super::pii_filter::{PiiFilterConfig, PiiTag};
use super::shards::Shards;
use super::types::{
    BroaderCueKind, ConceptLinkEvidence, EvidencePointer, MAX_CUES_PER_TERM, RelationEvidence, SyntacticBroaderCue,
    TermEvidenceEntry, TermEvidenceKey, VariantCueKind, VariantSurfaceCue, VocabularyEvidenceSnapshot, count_up,
    normalize_lang_tag,
};

/// Incremental, versioned vocabulary evidence store keyed by `(folded_surface, language)`.
///
/// Holds counts, entity kinds, POS/lemmas, dependency cues, coreference/abbreviation
/// variants, relations, existing concept links, categories, dates, keyword scores,
/// bounded `(doc_id, span)` pointers, and at most one context sentence per term.
///
/// A document counts once, by its id: one that is sent again adds what it did
/// not hold before and raises no count. A document without an id cannot be
/// told from another and always counts.
///
/// A clone shares the evidence with the original and is cheap at any size.
#[derive(Clone, Debug)]
pub struct VocabularyEvidenceStore {
    snapshot_version: u64,
    documents_ingested: u64,
    next_doc_seq: u64,
    default_language: String,
    pii_filter: PiiFilterConfig,
    entries: Shards<TermEvidenceKey, TermEvidenceEntry>,
    /// The sequence number of each document id.
    documents: Shards<String, u64>,
    /// The document being read.
    current: CurrentDocument,
}

#[derive(Clone, Debug, Default)]
struct CurrentDocument {
    seq: u64,
    sent_before: bool,
    /// Terms, and counted terms, that a document sent before did not hold then.
    new_terms: BTreeSet<TermEvidenceKey>,
    new_counted: BTreeSet<TermEvidenceKey>,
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
            entries: Shards::new(),
            documents: Shards::new(),
            current: CurrentDocument::default(),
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
        self.entries.len() == 0
    }

    /// Every term in key order.
    pub fn entries(&self) -> BTreeMap<&TermEvidenceKey, &TermEvidenceEntry> {
        self.entries.sorted()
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
            entries: self.entries.sorted().into_iter().map(|(key, entry)| (key.clone(), entry.clone())).collect(),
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

    /// Begins reading the document `doc_id` and returns its sequence number,
    /// which is the one it had when it was sent before.
    pub(crate) fn begin_document_batch(&mut self, doc_id: &str) -> u64 {
        self.snapshot_version = self.snapshot_version.saturating_add(1);
        let known = (!doc_id.trim().is_empty()).then(|| self.documents.get(&doc_id.to_owned()).copied()).flatten();
        let seq = known.unwrap_or_else(|| {
            self.next_doc_seq = self.next_doc_seq.saturating_add(1);
            self.documents_ingested = self.documents_ingested.saturating_add(1);
            if !doc_id.trim().is_empty() {
                self.documents.get_or_insert_with(doc_id.to_owned(), || self.next_doc_seq);
            }
            self.next_doc_seq
        });
        self.current = CurrentDocument { seq, sent_before: known.is_some(), ..CurrentDocument::default() };
        seq
    }

    /// Begins one observation of the document `doc_id` that stands alone,
    /// and returns the document's sequence number. The observation counts
    /// whether or not the document is known, and the document counts once.
    pub(crate) fn begin_observation(&mut self, doc_id: &str) -> u64 {
        let seq = self.begin_document_batch(doc_id);
        self.current.sent_before = false;
        seq
    }

    pub(crate) fn from_decoded_parts(
        snapshot_version: u64,
        documents_ingested: u64,
        next_doc_seq: u64,
        default_language: String,
        pii_filter: PiiFilterConfig,
        documents: BTreeMap<String, u64>,
        entries: BTreeMap<TermEvidenceKey, TermEvidenceEntry>,
    ) -> Result<Self, TrainerError> {
        let pii_filter = pii_filter.normalized()?;
        Ok(Self {
            snapshot_version,
            documents_ingested,
            next_doc_seq,
            default_language,
            pii_filter,
            entries: entries.into_iter().collect(),
            documents: documents.into_iter().collect(),
            current: CurrentDocument { seq: next_doc_seq, ..CurrentDocument::default() },
        })
    }

    pub(crate) fn next_doc_seq(&self) -> u64 {
        self.next_doc_seq
    }

    pub(crate) fn current_doc_seq(&self) -> u64 {
        self.current.seq
    }

    /// Every document id with its sequence number, in id order.
    pub(super) fn documents(&self) -> BTreeMap<&String, &u64> {
        self.documents.sorted()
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
        let entry = self.entries.get_or_insert_with(key.clone(), || TermEvidenceEntry::new(key.clone()));
        let at = entry.docs.binary_search_by_key(&doc_seq, |&(seq, _)| seq);
        let was = at.ok().map(|at| entry.docs[at].1);
        let at = at.unwrap_or_else(|at| {
            entry.docs.insert(at, (doc_seq, false));
            at
        });
        entry.sent_again = false;
        if self.current.sent_before {
            // Known from the time before, not from earlier in this reading.
            let new = if count_occurrence { &mut self.current.new_counted } else { &mut self.current.new_terms };
            let known = if count_occurrence { was == Some(true) } else { was.is_some() };
            entry.sent_again = known && !new.contains(&key);
            if !known {
                new.insert(key);
            }
        }
        entry.add_surface(surface);
        if count_occurrence {
            let step = entry.step();
            count_up(&mut entry.term_count, step);
            if !entry.docs[at].1 {
                entry.docs[at].1 = true;
                entry.doc_frequency = entry.doc_frequency.saturating_add(1);
            }
        }
        if let Some(ptr) = pointer {
            entry.add_pointer(ptr);
        }
        entry.add_pii_tags(pii_tags);
        Some(entry)
    }

    /// Encodes the entire store state into deterministic `TEVS0002` binary snapshot bytes.
    pub fn encode_snapshot(&self) -> Vec<u8> {
        encode_store_bytes(self)
    }

    /// Restores a [`VocabularyEvidenceStore`] from `TEVS0002` binary snapshot bytes.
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
    let step = entry.step();
    let slot = entry.entity_kinds.entry(clean.to_owned()).or_insert((clamped, 0));
    slot.0 = slot.0.max(clamped);
    count_up(&mut slot.1, step);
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
    let step = entry.step();
    if let Some(existing) =
        entry.broader_cues.iter_mut().find(|c| c.target_folded == target_folded && c.cue_kind == cue_kind)
    {
        count_up(&mut existing.count, step);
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
    let step = entry.step();
    if let Some(existing) =
        entry.variant_cues.iter_mut().find(|c| c.variant_folded == variant_folded && c.cue_kind == cue_kind)
    {
        count_up(&mut existing.count, step);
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
    let step = entry.step();
    if let Some(existing) = entry
        .relations
        .iter_mut()
        .find(|r| r.relation_kind == rel.relation_kind && r.target_folded == rel.target_folded)
    {
        existing.max_score = existing.max_score.max(rel.max_score);
        count_up(&mut existing.count, step);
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
    let step = entry.step();
    if let Some(existing) = entry.existing_links.iter_mut().find(|l| l.concept_iri == iri) {
        existing.max_score = existing.max_score.max(clamped);
        count_up(&mut existing.count, step);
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
