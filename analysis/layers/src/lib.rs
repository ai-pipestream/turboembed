//! The shared layers: the types every add-on agrees on, so a lemmatizer
//! from one add-on reads the tags of a tagger from another. An add-on's
//! own layers live in a small schema crate beside it, so another add-on
//! reads them without depending on the code that makes them.
//!
//! Every shared layer's id is in the `turbo:` namespace, from the one
//! table in `turbo_analysis::ids`, so Java, Rust and the wire call it one
//! thing. Phrase chunks (noun and verb groups) are
//! "turbo:phrase-chunks"; retrieval chunks are `Chunks`, "turbo:chunks".

#![deny(
    rustdoc::broken_intra_doc_links,
    rustdoc::private_intra_doc_links,
    rustdoc::bare_urls,
    rustdoc::redundant_explicit_links,
    rustdoc::invalid_html_tags
)]

use turbo_analysis::Ix;
pub use turbo_analysis::{
    Alternative, Alternatives, ConditionalAnnotator, ConditionalStep, Edge, Edges, FilterAnnotator, FilterRule,
    FilterableLayer, FragmentError, Fragments, Groups, LayerStatus, ModeSet, NBest, Overlap, ProjectView,
    ProjectableLayer, SpanFilter, SplitMode, Tag, TagConcept, TagSet, TextSpans, filter_spans, retain_aligned_anchor,
};

pub use abbreviations::{AbbreviationForm, Abbreviations, DEFINITION, MENTION, abbreviation_links};
pub use boilerplate::{Boilerplate, BoilerplateKind, Covered};
pub use calibrated::{Calibrated, CalibratedRow};
pub use categories::{Categories, CategoryRow, CategoryScope};
pub use concepts::{ConceptCandidatePath, ConceptInputSource, ConceptOccurrence, Concepts};
pub use containment::{Containment, ContainmentChain, ContainmentError, PlaceAncestor, PlaceAncestorRef};
pub use country_evidence::{CountryEvidence, CountryNames, CountryVote};
pub use date::{DAY_SECONDS, Date, DateTime, write_year};
pub use dec::Dec;
pub use discourse::{Quotation, Quotations, QuoteKind};
pub use entity_graph::{
    ConsolidatedMention, DocumentEntities, DocumentEntity, EntityRelation, EntitySalience, EntitySalienceScore,
    SyntacticRole, SyntacticRoleCounts,
};
pub use events::{AnchoredLayerKind, ArgumentRole, EventArgument, EventFrame, Events};
pub use generic::{Confidence, Language, TokenVectorWindows, Utf16Spans, Vectors};
pub use heatmap::{DocumentHeatmap, HeatmapLane, HeatmapLaneKind, HeatmapSegment};
pub use language_spans::{LanguageSpan, LanguageSpans, UNDETERMINED};
pub use layout::{LayoutBox, LayoutBoxes, PageBoundingBox};
pub use levels::{Level, Levels, Unit, VectorKind};
pub use matches::Matches;
pub use modality::{DeonticKind, EpistemicStatus, Modality, ModalityTag, Polarity as ModalityPolarity};
pub use money::{CONVERTED_MONEY, Currency, Money, MoneyMention};
pub use money_rates::{ConversionDate, MoneyRates};
pub use money_sources::{CurrencySource, MoneySources, Undecided};
pub use numbers::{DecimalRef, Multiplier, NumberMention, NumberNotation, Numbers, ScaleMarker};
pub use ordinals::{OrdinalBase, OrdinalMention, Ordinals};
pub use pii::{
    CUSTOM_CODE_BASE, ChecksumAlgorithm, CustomKindId, CustomKinds, DetectorError, EvidenceList, KindError, KindRow,
    Pii, PiiConfidence, PiiDetectorRef, PiiDetectors, PiiEvidence, PiiKind, PiiKinds, PiiMention, PiiScore,
    PiiScoreKind, Sensitive, WITHHELD, mention_order,
};
pub use pii_candidates::{AllowRule, AllowScope, PiiCandidate, PiiCandidates, PiiDisposition, RejectReason};
pub use pii_edits::{PiiEdit, PiiEdits, PiiRule, PiiStrategyKind};
pub use pii_plan::PiiPlan;
pub use pii_risk::{
    PiiRisk, PiiRiskKind, PiiRiskLevel, PiiSeverity, PiiSeverityTable, PiiSuggestedRewrite, confidence_weight,
};
pub use place_names::{
    COUNTRY_NAMES, NATIONALITY_TYPE, PLACE_NAMES, PLACE_SCORE, least_entity_score, least_type_score,
};
pub use quality::{
    GrammarCategory, GrammarCheckWork, GrammarChecker, GrammarDiagnostic, GrammarDiagnostics,
    MAX_DIAGNOSTIC_REPLACEMENTS, MAX_RULE_ID_BYTES, QualityFlags, QualityMetrics, QualityPredicate, SpanQuality,
    TextQuality, builtin_rule_id, lexical_quality_gate, lexical_quality_gate_on, quality_gate, quality_gate_on,
};
pub use quantities::{PERCENT, Quantities, QuantityMention};
pub use regions::{InvalidRegionCode, MarginError, RegionCode, RegionVote, Regions, ScoreError, VoteError};
pub use rhetoric::{
    ClaimLinks, ClaimRelationKind, Discourse, DiscourseEdgeLabel, DiscourseRel, Edus, Nuclearity, SentenceClaimLinks,
};
pub use segmentation::{Block, Boundaries, Chunks, Cut, Sentences, Structure, Subwords, Tokens};
pub use sentiment::{
    Aspect, AspectTarget, Aspects, EMOTION_DIMENSIONS, EmotionDimension, EmotionItem, EmotionLayer, EmotionScores,
    EmotionTarget, Incivility, IncivilityItem, IncivilityLabel, IncivilityScores, IncivilityTarget, Incongruity,
    Opinion, Opinions, Polarity, PolarityScores, Pragmatics, PragmaticsItem,
};
pub use source_items::{SourceItem, SourceItems};
pub use sparse::SparseTerms;
pub use syntax::{
    ChunkTags, Dependencies, DependencyGraph, Entities, Lemmas, PhraseChunks, Phrases, PosTags, Stems, TermSlot, Terms,
    WordDependencies, XPOS_INSTANCE,
};
pub use tables::{
    ChunkTableContext, ChunkTableHeaders, ColumnAlign, KeyValuePair, KeyValuePairs, TableCell, TableCellRef, Tables,
};
pub use temporal::{DocumentDate, Granularity, Origin, TemporalMention, TemporalValue, Temporals};
pub use times::{Modifier, Portion, Relation, TimeFlags, TimeGrain, TimeKind, TimeMention, Times};
pub use token_graph::{TokenArc, TokenArcKind, TokenGraph};
pub use token_graph_builder::TokenGraphBuilder;
pub use vector_codes::{CodeKind, VectorCodes};
pub use wordnet::{
    ExpansionRow, LexicalExpansions, SAME_SYNSET, SenseRow, WORDNET_POS, WORDNET_RELATIONS, WordNetSenses,
};
pub use words::{
    MorphFeatures, MorphLemmas, MorphPosTags, MwtLanguage, RuleMwtExpander, TokenExpansion, Word, WordLemmas,
    WordOrTokenAnchor, WordPosTags, Words,
};

/// Strings by column: one buffer and an end offset per item, never a
/// `String` per item. Lemmas, normalized forms, glosses.
#[derive(Clone, Debug, Default)]
pub struct Strs {
    buf: String,
    end: Vec<u32>,
}

impl Strs {
    pub fn push(&mut self, s: &str) {
        self.buf.push_str(s);
        self.end.push(self.buf.len() as u32);
    }

    pub fn get(&self, i: usize) -> &str {
        let start = if i == 0 { 0 } else { self.end[i - 1] as usize };
        &self.buf[start..self.end[i] as usize]
    }

    pub fn len(&self) -> usize {
        self.end.len()
    }

    pub fn is_empty(&self) -> bool {
        self.end.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &str> {
        (0..self.len()).map(|i| self.get(i))
    }

    pub fn content_hash(&self) -> u64 {
        let mut h = turbo_analysis::Fnv1a::new();
        h.usize(self.end.len());
        for s in self.iter() {
            h.str(s);
        }
        h.finish()
    }
}

// What a token costs, column by column: its span (8 bytes), its sentence
// (4), a POS tag (2), a head (4, the root included) and a relation (2).
const _: () = {
    use std::mem::size_of;
    assert!(size_of::<Ix<Sentences>>() == 4);
    assert!(size_of::<Tag>() == 2);
    assert!(size_of::<Option<Ix<Tokens>>>() == 4);
};

/// The contiguous index range of the items of `spans` that overlap `span`, by
/// binary search: for a layer in text order whose items do not overlap
/// ([`Overlap::None`]). Empty when `span` is empty or no item overlaps it.
pub(crate) fn overlapping_in_order<L>(
    spans: &turbo_analysis::Spans<L>,
    span: turbo_analysis::Span,
) -> turbo_analysis::IxRange<L> {
    let (start, end) = spans.columns();
    let lo = end.partition_point(|&e| e <= span.start);
    if span.is_empty() {
        return turbo_analysis::IxRange::new(lo as u32, lo as u32);
    }
    let hi = lo + start[lo..].partition_point(|&s| s < span.end);
    turbo_analysis::IxRange::new(lo as u32, hi as u32)
}

macro_rules! positional {
    ($t:ident) => {
        fn len(&self) -> usize {
            self.spans.len()
        }
        fn text_spans(&self) -> Option<turbo_analysis::TextSpans<'_>> {
            Some(self.spans.text_spans())
        }
    };
}

mod abbreviations;
mod boilerplate;
mod calibrated;
mod categories;
#[cfg(test)]
mod categories_tests;
mod columns;
mod concepts;
#[cfg(test)]
mod concepts_tests;
mod containment;
#[cfg(test)]
mod core_tests;
mod country_evidence;
mod date;
pub mod dec;
mod discourse;
mod entity_graph;
mod events;
mod evidence;
pub mod export;
mod generic;
mod heatmap;
mod language_spans;
mod layout;
mod levels;
mod matches;
pub mod modality;
mod money;
mod money_rates;
mod money_sources;
mod numbers;
mod ordinals;
mod payload_hash;
mod pii;
mod pii_candidates;
mod pii_edits;
mod pii_plan;
mod pii_risk;
mod place_names;
mod predicate;
mod project;
mod quality;
mod quantities;
mod regions;
pub mod rhetoric;
mod segmentation;
mod sentiment;
mod source_items;
mod sparse;
mod splice;
mod syntax;
pub mod tables;
mod temporal;
mod times;
mod token_graph;
mod token_graph_builder;
pub mod unit;
mod vector_codes;
mod wordnet;
mod words;
