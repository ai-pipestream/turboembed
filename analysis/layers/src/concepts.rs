//! Linked ontology concept occurrences (`turbo:concepts`).
//!
//! Each item records one text occurrence linked to a validated concept in an
//! ontology or SKOS concept scheme: its byte span (continuous or
//! multi-fragment), the scheme identifier, the canonical RFC 3987 absolute
//! concept IRI, the concept's preferred label, a confidence score in
//! `[0.0, 1.0]`, the provider identifier that produced the candidate, which
//! retrieval path ([`ConceptCandidatePath`]) matched the concept, and which
//! input occurrence family ([`ConceptInputSource`]) supplied the span.

use std::fmt;

use turbo_analysis::{FilterRule, FilterableLayer, Fnv1a, FragmentError, Ix, Layer, Overlap, Span, Spans, ViewId};

use crate::Strs;

/// Candidate retrieval path that matched a linked concept in [`Concepts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ConceptCandidatePath {
    /// Matched via normalized or fuzzy lexical alias lookup only.
    Alias,
    /// Matched via dense nearest-neighbour vector retrieval only.
    Dense,
    /// Matched via both lexical alias lookup and dense vector retrieval.
    Both,
}

impl ConceptCandidatePath {
    /// All variants in canonical wire order.
    pub const ALL: [Self; 3] = [Self::Alias, Self::Dense, Self::Both];

    /// Canonical wire and export identifier (`"alias"`, `"dense"`, `"both"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Alias => "alias",
            Self::Dense => "dense",
            Self::Both => "both",
        }
    }

    /// Parses a wire or export identifier back to a [`ConceptCandidatePath`].
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "alias" => Some(Self::Alias),
            "dense" => Some(Self::Dense),
            "both" => Some(Self::Both),
            _ => None,
        }
    }

    pub(crate) const fn to_byte(self) -> u8 {
        match self {
            Self::Alias => 0,
            Self::Dense => 1,
            Self::Both => 2,
        }
    }

    pub(crate) const fn from_byte(b: u8) -> Option<Self> {
        match b {
            0 => Some(Self::Alias),
            1 => Some(Self::Dense),
            2 => Some(Self::Both),
            _ => None,
        }
    }
}

impl fmt::Display for ConceptCandidatePath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Document occurrence family that supplied an item in [`Concepts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ConceptInputSource {
    /// Occurrence sourced from `turbo:entities` ([`crate::Entities`]).
    Entity,
    /// Occurrence sourced from `turbo:keywords`.
    Keyword,
    /// Occurrence sourced from noun chunks (`NP` spans in `turbo:phrase-chunks`).
    NounChunk,
}

impl ConceptInputSource {
    /// All variants in canonical wire order.
    pub const ALL: [Self; 3] = [Self::Entity, Self::Keyword, Self::NounChunk];

    /// Canonical wire and export identifier (`"entity"`, `"keyword"`, `"noun_chunk"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Entity => "entity",
            Self::Keyword => "keyword",
            Self::NounChunk => "noun_chunk",
        }
    }

    /// Parses a wire or export identifier back to a [`ConceptInputSource`].
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "entity" => Some(Self::Entity),
            "keyword" => Some(Self::Keyword),
            "noun_chunk" => Some(Self::NounChunk),
            _ => None,
        }
    }

    pub(crate) const fn to_byte(self) -> u8 {
        match self {
            Self::Entity => 0,
            Self::Keyword => 1,
            Self::NounChunk => 2,
        }
    }

    pub(crate) const fn from_byte(b: u8) -> Option<Self> {
        match b {
            0 => Some(Self::Entity),
            1 => Some(Self::Keyword),
            2 => Some(Self::NounChunk),
            _ => None,
        }
    }
}

impl fmt::Display for ConceptInputSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Borrowed view of one concept occurrence in [`Concepts`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConceptOccurrence<'a> {
    /// Bounding byte span of the occurrence in `spans.view()`.
    pub span: Span,
    /// Identifier of the concept scheme owning `concept_iri`.
    pub scheme_id: &'a str,
    /// Canonical RFC 3987 absolute IRI of the linked concept.
    pub concept_iri: &'a str,
    /// Preferred display label of the linked concept.
    pub pref_label: &'a str,
    /// Disambiguation score in `[0.0, 1.0]`.
    pub score: f64,
    /// Identifier of the concept provider that produced this link.
    pub provider_id: &'a str,
    /// Retrieval path (`Alias`, `Dense`, or `Both`) that found the concept.
    pub candidate_path: ConceptCandidatePath,
    /// Document occurrence source (`Entity`, `Keyword`, or `NounChunk`).
    pub input_source: ConceptInputSource,
}

/// Linked ontology concept occurrences (`turbo:concepts`), stored by column.
#[derive(Clone, Debug)]
pub struct Concepts {
    pub spans: Spans<Concepts>,
    pub scheme_id: Strs,
    pub concept_iri: Strs,
    pub pref_label: Strs,
    pub score: Vec<f64>,
    pub provider_id: Strs,
    pub candidate_path: Vec<ConceptCandidatePath>,
    pub input_source: Vec<ConceptInputSource>,
}

impl Concepts {
    /// Creates an empty [`Concepts`] layer anchored on `view`.
    pub fn new(view: ViewId) -> Self {
        Self::with_capacity(view, 0)
    }

    /// Creates an empty [`Concepts`] layer anchored on `view` with capacity `cap`.
    pub fn with_capacity(view: ViewId, cap: usize) -> Self {
        Self {
            spans: Spans::with_capacity(view, cap),
            scheme_id: Strs::default(),
            concept_iri: Strs::default(),
            pref_label: Strs::default(),
            score: Vec::with_capacity(cap),
            provider_id: Strs::default(),
            candidate_path: Vec::with_capacity(cap),
            input_source: Vec::with_capacity(cap),
        }
    }

    /// Appends one contiguous concept occurrence and returns its index.
    pub fn push(&mut self, row: ConceptOccurrence<'_>) -> Ix<Concepts> {
        let ix = self.spans.push(row.span);
        self.push_columns(row);
        ix
    }

    /// Appends one concept occurrence over one or more ordered, separated span
    /// fragments (`row.span` is ignored in favour of `fragments`' envelope).
    pub fn try_push_fragments(
        &mut self,
        fragments: &[Span],
        row: ConceptOccurrence<'_>,
    ) -> Result<Ix<Concepts>, FragmentError> {
        let ix = self.spans.try_push_fragments(fragments)?;
        self.push_columns(row);
        Ok(ix)
    }

    fn push_columns(&mut self, row: ConceptOccurrence<'_>) {
        self.scheme_id.push(row.scheme_id);
        self.concept_iri.push(row.concept_iri);
        self.pref_label.push(row.pref_label);
        self.score.push(row.score);
        self.provider_id.push(row.provider_id);
        self.candidate_path.push(row.candidate_path);
        self.input_source.push(row.input_source);
    }

    /// Returns a borrowed [`ConceptOccurrence`] for item `i`.
    pub fn get(&self, i: Ix<Concepts>) -> ConceptOccurrence<'_> {
        let idx = i.get();
        ConceptOccurrence {
            span: self.spans.get(i),
            scheme_id: self.scheme_id.get(idx),
            concept_iri: self.concept_iri.get(idx),
            pref_label: self.pref_label.get(idx),
            score: self.score[idx],
            provider_id: self.provider_id.get(idx),
            candidate_path: self.candidate_path[idx],
            input_source: self.input_source[idx],
        }
    }

    /// Iterates over all concept occurrences in item order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (Ix<Concepts>, ConceptOccurrence<'_>)> + '_ {
        (0..self.spans.len()).map(|i| {
            let ix = Ix::new(i as u32);
            (ix, self.get(ix))
        })
    }

    /// Resolves overlapping concept occurrences into a non-overlapping subset
    /// in text order according to `rule`.
    pub fn filter(&self, rule: FilterRule) -> Concepts {
        let kept = self.spans.filter(Some(&self.score), rule);
        self.retain_indices(&kept)
    }

    pub(crate) fn payload_hash(&self) -> u64 {
        let mut h = Fnv1a::new();
        h.usize(self.spans.len())
            .u64(self.scheme_id.content_hash())
            .u64(self.concept_iri.content_hash())
            .u64(self.pref_label.content_hash())
            .u64(self.provider_id.content_hash());
        for i in 0..self.score.len() {
            h.f64(self.score[i]).u8(self.candidate_path[i].to_byte()).u8(self.input_source[i].to_byte());
        }
        h.finish()
    }
}

impl FilterableLayer for Concepts {
    fn retain_indices(&self, kept: &[Ix<Self>]) -> Self {
        let mut out = Concepts {
            spans: self.spans.retain_indices(kept),
            scheme_id: Strs::default(),
            concept_iri: Strs::default(),
            pref_label: Strs::default(),
            score: Vec::with_capacity(kept.len()),
            provider_id: Strs::default(),
            candidate_path: Vec::with_capacity(kept.len()),
            input_source: Vec::with_capacity(kept.len()),
        };
        for &ix in kept {
            out.push_columns(self.get(ix));
        }
        out
    }
}

impl Layer for Concepts {
    const ID: &'static str = turbo_analysis::ids::CONCEPTS;
    const OVERLAP: Overlap = Overlap::Any;
    positional!(Concepts);

    fn content_hash(&self) -> Option<u64> {
        Some(self.payload_hash())
    }

    fn check(&self) -> Result<(), String> {
        let n = self.spans.len();
        if self.scheme_id.len() != n
            || self.concept_iri.len() != n
            || self.pref_label.len() != n
            || self.score.len() != n
            || self.provider_id.len() != n
            || self.candidate_path.len() != n
            || self.input_source.len() != n
        {
            return Err(
                "scheme_id, concept_iri, pref_label, score, provider_id, candidate_path and input_source must match concept span count"
                    .into(),
            );
        }
        for i in 0..n {
            turbo_analysis::iri::check_scheme_id(self.scheme_id.get(i))
                .map_err(|e| format!("concept {i} scheme_id: {e}"))?;
            turbo_analysis::iri::check_absolute_iri(self.concept_iri.get(i))
                .map_err(|e| format!("concept {i} concept_iri: {e}"))?;
            if self.pref_label.get(i).trim().is_empty() {
                return Err(format!("concept {i} pref_label must not be empty or blank"));
            }
            turbo_analysis::iri::check_scheme_id(self.provider_id.get(i))
                .map_err(|e| format!("concept {i} provider_id: {e}"))?;
            let s = self.score[i];
            if !s.is_finite() || !(0.0..=1.0).contains(&s) {
                return Err(format!("concept {i} score {s} is outside [0.0, 1.0]"));
            }
        }
        self.spans.check(Self::OVERLAP)?;
        Ok(())
    }
}
