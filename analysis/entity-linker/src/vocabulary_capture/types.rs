//! Core data structures for the incremental vocabulary evidence store and snapshots.

use std::collections::BTreeMap;

use turbo_analysis::Span;

use super::pii_filter::{PiiFilterConfig, PiiTag, merge_pii_tags};

/// Maximum representative `(doc_id, span)` pointers retained per term entry.
pub const MAX_POINTERS_PER_TERM: usize = 16;
/// Maximum distinct surface casings tracked per folded term entry.
pub const MAX_SURFACES_PER_TERM: usize = 16;
/// Maximum distinct syntactic, variant, relation, or concept-link cues retained per term entry.
pub const MAX_CUES_PER_TERM: usize = 32;
/// Maximum UTF-8 byte length of the single retained context sentence per term entry.
pub const MAX_CONTEXT_SENTENCE_BYTES: usize = 320;

/// Primary key of a [`TermEvidenceEntry`] in [`super::VocabularyEvidenceStore`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TermEvidenceKey {
    /// Folded (case- and whitespace-normalized) candidate surface.
    pub folded_surface: String,
    /// Normalized lowercase BCP 47 language tag (for example `"en"`).
    pub language: String,
}

impl TermEvidenceKey {
    /// Builds a [`TermEvidenceKey`] from an already-folded surface and BCP 47 language tag.
    pub fn new(folded_surface: impl Into<String>, language: impl Into<String>) -> Self {
        Self { folded_surface: folded_surface.into(), language: normalize_lang_tag(&language.into()) }
    }
}

/// Source document and byte span pointer for an evidence observation.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EvidencePointer {
    /// Caller correlation identifier of the source document.
    pub doc_id: String,
    /// UTF-8 byte span in the document view.
    pub span: Span,
}

/// Syntactic mechanism suggesting a broader (`skos:broader`) concept.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BroaderCueKind {
    /// Head noun or trailing nominal compound of a multi-word noun phrase (`"string inverter"` -> `"inverter"`).
    CompoundHead,
    /// Copula predicate nominal (`"A string inverter is a solar inverter"` -> `"solar inverter"`).
    CopulaPredicate,
    /// Taxonomic relation edge (`is_a`, `subclass_of`, `type_of`, `kind_of`).
    TaxonomicRelation,
}

impl BroaderCueKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CompoundHead => "compound_head",
            Self::CopulaPredicate => "copula_predicate",
            Self::TaxonomicRelation => "taxonomic_relation",
        }
    }

    pub(crate) const fn to_byte(self) -> u8 {
        match self {
            Self::CompoundHead => 1,
            Self::CopulaPredicate => 2,
            Self::TaxonomicRelation => 3,
        }
    }

    pub(crate) const fn from_byte(b: u8) -> Option<Self> {
        match b {
            1 => Some(Self::CompoundHead),
            2 => Some(Self::CopulaPredicate),
            3 => Some(Self::TaxonomicRelation),
            _ => None,
        }
    }
}

/// Recorded syntactic broader-concept cue on a [`TermEvidenceEntry`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyntacticBroaderCue {
    /// Folded surface of the candidate broader term.
    pub target_folded: String,
    /// Observed surface text of the broader term.
    pub target_surface: String,
    /// Syntactic mechanism that produced this cue.
    pub cue_kind: BroaderCueKind,
    /// Number of occurrences across ingested documents.
    pub count: u64,
    /// First representative document pointer.
    pub pointer: EvidencePointer,
}

/// Linguistic mechanism linking two surfaces as lexical variants of one concept.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VariantCueKind {
    /// Shared morphological lemma (`"microinverters"` -> `"microinverter"`).
    InflectedLemma,
    /// Syntactic apposition (`"phasor measurement unit, or synchrophasor"`).
    Apposition,
    /// Explicit abbreviation definition (`"maximum power point tracking (MPPT)"`).
    Abbreviation,
    /// Co-referring nominal or proper mentions in one coreference chain.
    CorefChain,
}

impl VariantCueKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InflectedLemma => "inflected_lemma",
            Self::Apposition => "apposition",
            Self::Abbreviation => "abbreviation",
            Self::CorefChain => "coref_chain",
        }
    }

    pub(crate) const fn to_byte(self) -> u8 {
        match self {
            Self::InflectedLemma => 1,
            Self::Apposition => 2,
            Self::Abbreviation => 3,
            Self::CorefChain => 4,
        }
    }

    pub(crate) const fn from_byte(b: u8) -> Option<Self> {
        match b {
            1 => Some(Self::InflectedLemma),
            2 => Some(Self::Apposition),
            3 => Some(Self::Abbreviation),
            4 => Some(Self::CorefChain),
            _ => None,
        }
    }
}

/// Recorded variant-surface cue linking a term to a lemma, apposition, abbreviation, or coreferent alias.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VariantSurfaceCue {
    /// Folded surface of the linked variant.
    pub variant_folded: String,
    /// Observed surface form of the linked variant.
    pub variant_surface: String,
    /// Linguistic source of the variant link.
    pub cue_kind: VariantCueKind,
    /// Observation count across the document stream.
    pub count: u64,
    /// Representative document pointer.
    pub pointer: EvidencePointer,
}

/// Relation evidence captured from typed or zero-shot relation edges.
#[derive(Clone, Debug, PartialEq)]
pub struct RelationEvidence {
    /// Relation predicate label (for example `"monitors"`, `"protects"`, `"connects_to"`).
    pub relation_kind: String,
    /// Folded surface of the related argument term.
    pub target_folded: String,
    /// Observed surface of the related argument term.
    pub target_surface: String,
    /// Entity kind of the subject argument, if known.
    pub subject_kind: String,
    /// Entity kind of the object argument, if known.
    pub object_kind: String,
    /// Highest relation confidence score observed in `[0.0, 1.0]`.
    pub max_score: f64,
    /// Number of relation occurrences observed.
    pub count: u64,
    /// Representative document pointer.
    pub pointer: EvidencePointer,
}

/// Existing entity-linker or concept-tagger link observed on occurrences of a term.
#[derive(Clone, Debug, PartialEq)]
pub struct ConceptLinkEvidence {
    /// Scheme or provider identifier owning `concept_iri`.
    pub scheme_id: String,
    /// Linked concept IRI (or KB entity identifier).
    pub concept_iri: String,
    /// Highest disambiguation score observed in `[0.0, 1.0]`.
    pub max_score: f64,
    /// Number of linked occurrences observed.
    pub count: u64,
    /// Representative document pointer.
    pub pointer: EvidencePointer,
}

/// Single best extractive context sentence retained for a term entry.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextSentenceSample {
    /// Bounded UTF-8 sentence excerpt containing the candidate term.
    pub sentence: String,
    /// Source document identifier.
    pub doc_id: String,
    /// Sentence byte span in `doc_id`.
    pub span: Span,
    /// Definitional quality score used to keep only the single best sentence.
    pub score: f64,
    /// Any opted-in PII tags overlapping this sentence.
    pub pii_tags: Vec<PiiTag>,
}

/// Aggregated multi-layer analysis evidence for one `(folded_surface, language)` key.
#[derive(Clone, Debug, PartialEq)]
pub struct TermEvidenceEntry {
    pub key: TermEvidenceKey,
    pub surface_counts: BTreeMap<String, u64>,
    pub term_count: u64,
    pub doc_frequency: u64,
    /// The documents this term is in, in ascending order: the sequence number
    /// of each, and whether an occurrence in it was counted.
    pub(crate) docs: Vec<(u64, bool)>,
    /// Whether the document being read had this term when it was sent before.
    pub(crate) sent_again: bool,
    pub pointers: Vec<EvidencePointer>,
    pub best_context: Option<ContextSentenceSample>,
    pub entity_kinds: BTreeMap<String, (f64, u64)>,
    pub lemma_pos: BTreeMap<(String, String), u64>,
    pub broader_cues: Vec<SyntacticBroaderCue>,
    pub variant_cues: Vec<VariantSurfaceCue>,
    pub relations: Vec<RelationEvidence>,
    pub existing_links: Vec<ConceptLinkEvidence>,
    pub categories: BTreeMap<String, (f64, u64)>,
    pub first_seen_epoch_day: Option<i64>,
    pub last_seen_epoch_day: Option<i64>,
    pub yake_score: Option<f64>,
    pub textrank_score: Option<f64>,
    pub noun_chunk_count: u64,
    pub entity_mention_count: u64,
    pub glossary_miss_count: u64,
    pub pii_tags: Vec<PiiTag>,
}

impl TermEvidenceEntry {
    /// Creates an empty [`TermEvidenceEntry`] for `key`.
    pub fn new(key: TermEvidenceKey) -> Self {
        Self {
            key,
            surface_counts: BTreeMap::new(),
            term_count: 0,
            doc_frequency: 0,
            docs: Vec::new(),
            sent_again: false,
            pointers: Vec::new(),
            best_context: None,
            entity_kinds: BTreeMap::new(),
            lemma_pos: BTreeMap::new(),
            broader_cues: Vec::new(),
            variant_cues: Vec::new(),
            relations: Vec::new(),
            existing_links: Vec::new(),
            categories: BTreeMap::new(),
            first_seen_epoch_day: None,
            last_seen_epoch_day: None,
            yake_score: None,
            textrank_score: None,
            noun_chunk_count: 0,
            entity_mention_count: 0,
            glossary_miss_count: 0,
            pii_tags: Vec::new(),
        }
    }

    /// Most frequent observed surface casing.
    pub fn most_frequent_surface(&self) -> &str {
        self.surface_counts
            .iter()
            .max_by(|(sa, ca), (sb, cb)| ca.cmp(cb).then_with(|| sb.cmp(sa)))
            .map_or(self.key.folded_surface.as_str(), |(s, _)| s.as_str())
    }

    /// What an observation adds to a count: nothing when the document was
    /// sent before and counted then.
    pub(crate) fn step(&self) -> u64 {
        u64::from(!self.sent_again)
    }

    pub(crate) fn add_surface(&mut self, surface: &str) {
        let trimmed = surface.trim();
        if trimmed.is_empty() {
            return;
        }
        let step = self.step();
        if let Some(cnt) = self.surface_counts.get_mut(trimmed) {
            *cnt = cnt.saturating_add(step);
        } else if self.surface_counts.len() < MAX_SURFACES_PER_TERM {
            self.surface_counts.insert(trimmed.to_owned(), 1);
        }
    }

    pub(crate) fn add_pointer(&mut self, ptr: EvidencePointer) {
        if self.pointers.len() < MAX_POINTERS_PER_TERM && !self.pointers.contains(&ptr) {
            self.pointers.push(ptr);
        }
    }

    pub(crate) fn update_context(&mut self, mut sample: ContextSentenceSample) {
        sample.sentence = truncate_utf8_clean(sample.sentence.trim(), MAX_CONTEXT_SENTENCE_BYTES);
        if sample.sentence.is_empty() {
            return;
        }
        if self.best_context.as_ref().is_none_or(|cur| sample.score > cur.score + 1e-6) {
            self.best_context = Some(sample);
        }
    }

    pub(crate) fn add_pii_tags(&mut self, tags: &[PiiTag]) {
        merge_pii_tags(&mut self.pii_tags, tags);
    }

    pub(crate) fn observe_date(&mut self, epoch_day: i64) {
        self.first_seen_epoch_day = Some(self.first_seen_epoch_day.map_or(epoch_day, |d| d.min(epoch_day)));
        self.last_seen_epoch_day = Some(self.last_seen_epoch_day.map_or(epoch_day, |d| d.max(epoch_day)));
    }
}

/// Counts an observation that adds `step`. One that is new in a document sent
/// again adds nothing and is still there, so the count is at least one.
pub(crate) fn count_up(count: &mut u64, step: u64) {
    *count = count.saturating_add(step).max(1);
}

/// Immutable point-in-time snapshot of [`super::VocabularyEvidenceStore`] consumed by [`super::OntologyTrainer`].
#[derive(Clone, Debug, PartialEq)]
pub struct VocabularyEvidenceSnapshot {
    pub snapshot_version: u64,
    pub documents_ingested: u64,
    pub pii_filter: PiiFilterConfig,
    pub entries: BTreeMap<TermEvidenceKey, TermEvidenceEntry>,
}

pub(crate) fn normalize_lang_tag(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "en".to_owned();
    }
    let mapped = match trimmed.to_ascii_lowercase().as_str() {
        "eng" => "en",
        "deu" | "ger" => "de",
        "fra" | "fre" => "fr",
        "spa" => "es",
        "ita" => "it",
        "por" => "pt",
        "nld" | "dut" => "nl",
        "rus" => "ru",
        "zho" | "chi" => "zh",
        "jpn" => "ja",
        "kor" => "ko",
        "ara" => "ar",
        "und" => "en",
        other => return other.to_owned(),
    };
    mapped.to_owned()
}

pub(crate) fn truncate_utf8_clean(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].trim_end().to_owned()
}

/// Trims leading and trailing Unicode whitespace from `span` in `text`,
/// advancing `span.start` and retreating `span.end` by exact UTF-8 byte lengths.
///
/// Returns `None` if `span` is out of bounds, does not lie on UTF-8 character
/// boundaries of `text`, or contains only whitespace.
pub fn trim_whitespace_span(text: &str, span: Span) -> Option<(Span, &str)> {
    let raw = text.get(span.range())?;
    let trimmed_end = raw.trim_end();
    if trimmed_end.is_empty() {
        return None;
    }
    let new_end = (span.start as usize).checked_add(trimmed_end.len())?;
    let trimmed = trimmed_end.trim_start();
    let lead_bytes = trimmed_end.len() - trimmed.len();
    let new_start = (span.start as usize).checked_add(lead_bytes)?;
    if new_start >= new_end || !text.is_char_boundary(new_start) || !text.is_char_boundary(new_end) {
        return None;
    }
    let slice = text.get(new_start..new_end)?;
    Some((Span::new(new_start as u32, new_end as u32), slice))
}

/// Trims leading and trailing Unicode whitespace plus any leading English article
/// (`"the"`, `"an"`, `"a"`, case-insensitive) and all following whitespace from a
/// contiguous `span` in `text`, returning the exact UTF-8 byte [`Span`] and `&str` slice.
///
/// Returns `None` if `span` does not slice valid non-whitespace UTF-8 text in `text`.
pub fn trim_determiner_span(text: &str, span: Span) -> Option<(Span, &str)> {
    let (ws_span, trimmed) = trim_whitespace_span(text, span)?;
    let base_start = ws_span.start as usize;
    let end = ws_span.end as usize;
    for det in ["the", "an", "a"] {
        if let Some(after_det) = strip_ascii_case_prefix(trimmed, det) {
            let rest = after_det.trim_start();
            if rest.len() < after_det.len() && !rest.is_empty() {
                let ws_after = after_det.len() - rest.len();
                let new_start = base_start + det.len() + ws_after;
                if new_start < end
                    && text.is_char_boundary(new_start)
                    && text.is_char_boundary(end)
                    && let Some(slice) = text.get(new_start..end)
                {
                    return Some((Span::new(new_start as u32, end as u32), slice));
                }
            }
        }
    }
    Some((ws_span, trimmed))
}

fn strip_ascii_case_prefix<'a>(s: &'a str, ascii_prefix: &str) -> Option<&'a str> {
    let head = s.get(..ascii_prefix.len())?;
    head.eq_ignore_ascii_case(ascii_prefix).then(|| &s[ascii_prefix.len()..])
}
