//! [`LayerCodec`]s for the shared layers, so a populated pipeline
//! document crosses the graph export boundary in core.
//!
//! [`register_codecs`] registers every codec in this module (plus the
//! abbreviation relations) on a [`Codecs`] set. Each codec writes its
//! layer's columns with the boundary's [`Writer`] and reads them back
//! with [`Reader`], refusing anything that does not hold together:
//! parallel columns must match the span or item count, every tag must
//! index the decoded tag set, every stored index into another layer
//! must resolve against the layers restored before it, and a parent
//! column must point strictly backwards, so no cycle or out-of-bounds
//! reference can be smuggled in through bytes. What a layer's own
//! `check` already proves is then re-proved by `Document::add` on
//! import; the codec checks are the ones that need the graph around
//! the layer.

use turbo_analysis::Evidence;
use turbo_analysis::export::{
    Codecs, ExportCx, ExportError, ImportCx, LayerCodec, LayerRef, NodeRef, Reader, SliceCx, SlicedBody, Writer,
    get_f64s, get_spans, get_spans_raw, get_tagset, get_tagset_concepts, get_u32s, get_variant, get_variants, put_f64s,
    put_spans, put_spans_raw, put_tagset, put_tagset_concepts, put_u32s, put_variant, put_variants,
    slice_spans_payload,
};
use turbo_analysis::{
    Alternatives, Document, Edges, Groups, Ix, IxRange, Key, Layer, ModelRef, NBest, Tag, TagSet, View,
};
use turbo_unicode::Script;

use crate::boilerplate::{Boilerplate, BoilerplateKind};
use crate::categories::{Categories, CategoryScope};
use crate::date::Date;
use crate::language_spans::LanguageSpans;
use crate::temporal::{DocumentDate, Granularity, Origin, Temporals};
use crate::words::{MorphFeatures, WordLemmas, WordOrTokenAnchor, WordPosTags, Words};
use crate::{
    Abbreviations, Aspects, Block, Boundaries, ChunkTags, Chunks, CodeKind, Confidence, Containment, Currency, Cut,
    Dependencies, Entities, Incivility, IncivilityLabel, IncivilityTarget, Incongruity, Language, LayoutBoxes, Lemmas,
    Levels, Matches, Modifier, Money, Multiplier, NumberNotation, Numbers, Opinions, OrdinalBase, Ordinals,
    PhraseChunks, Phrases, Pii, Portion, PosTags, Pragmatics, Quantities, RegionCode, Regions, Relation, ScaleMarker,
    Sentences, Stems, Strs, Structure, Subwords, Terms, TimeGrain, TimeKind, Times, TokenVectorWindows, Tokens, Unit,
    Utf16Spans, VectorCodes, Vectors,
};
use crate::{CustomKinds, KindError, LexicalExpansions, WordNetSenses};

mod boilerplate;
mod calibrated;
mod concepts;
mod core_layers;
mod discourse;
mod emotion;
mod entity_graph;
mod events;
mod helpers;
mod indexes;
mod lexical;
mod modality;
mod money_rates;
mod money_sources;
mod numeric;
mod pii;
mod pii_edits;
mod pii_plan;
mod pii_risk;
mod quality;
mod relations;
mod rhetoric;
mod sentiment;
mod source_items;
mod sparse;
mod structure;
mod tables;
mod temporal;
mod token_graph;
mod vectors;

use helpers::*;
pub use helpers::{get_strs, put_strs};
use indexes::*;

/// Registers the codecs for the shared layers on `codecs`: the core
/// pipeline layers, the sentiment family, the numeric family, the
/// vector, confidence and boilerplate layers at their common scopes, and the
/// abbreviation relations. An add-on's own layer types still refuse to
/// cross until their crates register a codec.
pub fn register_codecs(codecs: &mut Codecs) {
    codecs
        .register::<crate::Calibrated<Categories>>()
        .register::<crate::Calibrated<Tokens>>()
        .register::<crate::Calibrated<Entities>>()
        .register::<Sentences>()
        .register::<Tokens>()
        .register::<crate::TokenGraph>()
        .register::<Words>()
        .register::<Subwords>()
        .register::<TokenVectorWindows>()
        .register::<PosTags>()
        .register::<WordPosTags>()
        .register::<MorphFeatures<Tokens>>()
        .register::<MorphFeatures<Words>>()
        .register::<Lemmas>()
        .register::<WordLemmas>()
        .register::<Stems>()
        .register::<WordNetSenses>()
        .register::<LexicalExpansions>()
        .register::<Terms>()
        .register::<Dependencies<Tokens>>()
        .register::<Dependencies<Words>>()
        .register::<Entities>()
        .register::<crate::Concepts>()
        .register::<crate::Quotations>()
        .register::<crate::DocumentEntities>()
        .register::<crate::EntitySalience>()
        .register::<ChunkTags>()
        .register::<PhraseChunks>()
        .register::<Boundaries>()
        .register::<Structure>()
        .register::<LayoutBoxes>()
        .register::<crate::SourceItems>()
        .register::<crate::Tables>()
        .register::<crate::KeyValuePairs>()
        .register::<crate::ChunkTableHeaders>()
        .register::<Chunks>()
        .register::<Language>()
        .register::<crate::TextQuality>()
        .register::<crate::SpanQuality>()
        .register::<crate::GrammarDiagnostics>()
        .register::<LanguageSpans>()
        .register::<Temporals>()
        .register::<DocumentDate>()
        .register::<Boilerplate<Structure>>()
        .register::<Boilerplate<Sentences>>()
        .register::<Boilerplate<Chunks>>()
        .register::<Categories<View>>()
        .register::<Categories<Sentences>>()
        .register::<Categories<Structure>>()
        .register::<Categories<Chunks>>()
        .register::<Categories<Opinions>>()
        .register::<Categories<Aspects>>()
        .register::<Evidence<Entities>>()
        .register::<Evidence<Categories<View>>>()
        .register::<Evidence<Categories<Sentences>>>()
        .register::<Evidence<Categories<Structure>>>()
        .register::<Evidence<Categories<Chunks>>>()
        .register::<Phrases>()
        .register::<Opinions>()
        .register::<Aspects>();
    register_secondary_codecs(codecs);
}

fn register_secondary_codecs(codecs: &mut Codecs) {
    codecs
        .register::<Incivility>()
        .register::<crate::EmotionLayer>()
        .register::<Pragmatics>()
        .register::<crate::Modality>()
        .register::<Numbers>()
        .register::<Money>()
        .register::<crate::MoneyRates>()
        .register::<crate::MoneySources>()
        .register::<crate::CountryEvidence>()
        .register::<Ordinals>()
        .register::<Quantities>()
        .register::<Times>()
        .register::<crate::Events>()
        .register::<Pii>()
        .register::<crate::PiiCandidates>()
        .register::<crate::PiiEdits>()
        .register::<crate::PiiPlan>()
        .register::<crate::PiiRisk>()
        .register::<Regions>()
        .register::<Matches>()
        .register::<Levels>()
        .register::<crate::SparseTerms<View>>()
        .register::<crate::SparseTerms<Levels>>()
        .register::<Containment>()
        .register::<Vectors<View>>()
        .register::<Vectors<Sentences>>()
        .register::<Vectors<Tokens>>()
        .register::<Vectors<Subwords>>()
        .register::<Vectors<Chunks>>()
        .register::<Vectors<Structure>>()
        .register::<Vectors<Levels>>()
        .register::<VectorCodes<Sentences>>()
        .register::<VectorCodes<Chunks>>()
        .register::<VectorCodes<Levels>>()
        .register::<Confidence<Tokens>>()
        .register::<Confidence<Sentences>>()
        .register::<Confidence<Lemmas>>()
        .register::<Confidence<Entities>>()
        .register::<Utf16Spans<Tokens>>()
        .register::<Utf16Spans<Sentences>>()
        .register::<Abbreviations>()
        .register::<Edges<Abbreviations, Abbreviations>>()
        .register::<crate::Edus>()
        .register::<crate::Discourse>()
        .register::<crate::ClaimLinks>()
        .register::<crate::SentenceClaimLinks>()
        .register::<Groups<Abbreviations>>()
        .register::<Alternatives<Tokens>>()
        .register::<Alternatives<PosTags>>()
        .register::<Alternatives<Sentences>>()
        .register::<Alternatives<Entities>>()
        .register::<NBest<PosTags>>()
        .register::<NBest<ChunkTags>>()
        .register::<NBest<Entities>>()
        .register::<NBest<Sentences>>()
        .register::<NBest<Tokens>>();
}

/// A [`Codecs`] set with the shared layers registered: see
/// [`register_codecs`].
pub fn codecs() -> Codecs {
    let mut codecs = Codecs::new();
    register_codecs(&mut codecs);
    codecs
}
