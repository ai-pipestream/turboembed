//! Block 5 opt-in progressive steps: SaT sentences, PII scanning,
//! per-document risk and masking, and the numeric annotators.
//!
//! These steps are never part of the default profile. A request names
//! them explicitly beside the existing steps. SaT writes the same
//! `Sentences` layer as the rule sentence detector, so one pipeline picks
//! one sentence tier. PII masking writes the named `masked` view and
//! requires the PII layer from the scanning step.

use std::any::Any;
use std::sync::Arc;

use turbo_abbrev::AbbreviationAnnotator;
use turbo_analysis::analyzer::Builder;
use turbo_analysis::annotate::{AnchorUse, Step};
use turbo_analysis::{Annotator, Bound, Document, Error, Key, KeyId, View, ViewId};
use turbo_analysis_layers::{
    Boilerplate, Boundaries, ChunkTableHeaders, Chunks, Concepts, Dependencies, DocumentDate, Entities, KeyValuePairs,
    Language, LayoutBoxes, Lemmas, Levels, Money, MorphFeatures, PhraseChunks, Phrases, PosTags, Quantities, Sentences,
    Stems, Structure, Subwords, Tables, Temporals, Terms, Times, Tokens, Vectors, WordDependencies, WordLemmas,
    WordPosTags, Words,
};
use turbo_chunker::levels::LevelBuilder;
use turbo_chunker::terms::TermIndexer;
use turbo_chunker::{
    ChunkCitationAnnotator, ClauseBoundaries, Costs, LayoutBoundaries, LexicalBoundaries, STRUCTURE,
    StructureBoundaries, TableBoundaryAnnotator, TableHeaderAnnotator, WeighLayoutBoundaries,
};
use turbo_keywords::{Keywords, Stopwords as KeywordStopwords, YakeAnnotator};
use turbo_numeric::{DocumentDateSelector, NumberScanner};
use turbo_pii::rewrite::MaskedView;
use turbo_pii::{Pack, PiiDetector, PiiRiskScorer};
use turbo_stem::{Algorithm, StemAnnotator, TermAnnotator};
use turbo_stopword::{ListChoice, StopwordAnnotator, StopwordLanguage};
use turbo_stopword_layers::Stopwords;
use turbo_structure::LayoutProjector;

use super::super::normalize::{check_required_inputs, store_single};
use super::EmbedContext;
use super::norm::NormState;
use super::subwords::SatStep;
use crate::api::{Failure, TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INVALID_ARGUMENT};
use crate::pii_policy::{REDACT_STEP, RedactStep, Redaction};
use crate::proto::result::VocabularyBinding;
use crate::state::State;
use crate::vocabulary::{ResolvedVocabulary, VocabularyResolver};

/// Registers any layers already present on `initial_doc` as `given` on `builder`.
pub(super) fn register_given_layers(mut builder: Builder, initial_doc: &Document, step_names: &[&str]) -> Builder {
    macro_rules! given {
        ($($L:ty),+) => {
            $(if initial_doc.present(Key::<$L>::DEFAULT.id()) {
                builder = builder.given(Key::<$L>::DEFAULT);
            })+
        };
    }
    given!(
        Structure,
        Tables,
        LayoutBoxes,
        KeyValuePairs,
        Boilerplate<Structure>,
        Sentences,
        Tokens,
        Words,
        PosTags,
        WordPosTags,
        Lemmas,
        WordLemmas,
        Dependencies<Tokens>,
        WordDependencies,
        MorphFeatures<Tokens>,
        MorphFeatures<Words>,
        Entities,
        Vectors<Entities>,
        Phrases,
        Language,
        Subwords,
        Terms,
        Stems,
        Stopwords,
        Boundaries,
        Chunks,
        ChunkTableHeaders,
        Levels,
        Money,
        Quantities,
        Temporals,
        Times,
        DocumentDate
    );
    if initial_doc.present(Key::<Keywords>::DEFAULT.id())
        && !step_names.iter().any(|&s| matches!(s, "turbo-keywords:yake" | "turbo:keywords"))
    {
        builder = builder.given(Key::<Keywords>::DEFAULT);
    }
    if initial_doc.present(Key::<PhraseChunks>::DEFAULT.id())
        && !step_names.iter().copied().any(super::concepts::is_phrase_chunks_step)
    {
        builder = builder.given(Key::<PhraseChunks>::DEFAULT);
    }
    if initial_doc.present(Key::<Concepts>::DEFAULT.id())
        && !step_names.iter().copied().any(super::concepts::is_concepts_step)
    {
        builder = builder.given(Key::<Concepts>::DEFAULT);
    }
    builder
}

/// Whether `name` selects the SaT sentence tier.
pub(super) fn is_sat_step(name: &str) -> bool {
    matches!(name, "turbo-sat:sat" | "turbo:sat" | "sat")
}

/// Whether `name` selects the redact step.
pub(super) fn is_redact_step(name: &str) -> bool {
    matches!(name, REDACT_STEP | "turbo:pii-redact" | "pii-redact")
}

fn is_glossary_step(name: &str) -> bool {
    matches!(name, "turbo-glossary:annotator" | "turbo-glossary:glossary" | "turbo:glossary-terms" | "glossary")
}

/// Appends `"turbo-glossary:annotator"` when a glossary artifact is bound and
/// the pipeline has a tokenizer step but no explicit glossary step yet.
pub(super) fn append_bound_glossary(steps: &mut Vec<&str>, vocabulary: &ResolvedVocabulary) {
    if vocabulary.glossary.is_some()
        && !steps.iter().copied().any(is_glossary_step)
        && steps
            .iter()
            .any(|&s| matches!(s, "turbo-tokenize:uax29-untyped" | "turbo:tokens" | "turbo-tokenize:gliner-words"))
    {
        steps.push("turbo-glossary:annotator");
    }
}

/// Gives `v` the lists of `other` that it has none of.
fn fill(v: &mut ResolvedVocabulary, other: &ResolvedVocabulary) {
    if v.stopwords.is_none() {
        v.stopwords = other.stopwords.clone();
    }
    if v.glossary.is_none() {
        v.glossary = other.glossary.clone();
    }
}

/// Resolves the request's `vocabulary` binding over any vocabulary bound to the
/// bundle(s) actually selected for this request (`model_name`, `relation_model`,
/// or `selected`, where the first that has a list gives it).
pub(super) fn resolve_vocabulary(
    state: Option<&State>,
    model_name: &str,
    relation_model: &str,
    selected: &[&crate::state::Loaded],
    req_vocab: Option<&VocabularyBinding>,
) -> Result<ResolvedVocabulary, Failure> {
    let trimmed = model_name.trim();
    let rel_trimmed = relation_model.trim();
    let base = match state {
        None => ResolvedVocabulary::default(),
        Some(st) => {
            let mut v = if let Some((first, rest)) = selected.split_first() {
                let mut v = first.vocabulary.clone();
                for l in rest {
                    fill(&mut v, &l.vocabulary);
                }
                v
            } else if !trimmed.is_empty() {
                st.ready_served(trimmed).map(|s| s.vocabulary.clone()).unwrap_or_default()
            } else {
                ResolvedVocabulary::default()
            };
            if !rel_trimmed.is_empty()
                && let Ok(rel) = st.ready_served(rel_trimmed)
            {
                fill(&mut v, &rel.vocabulary);
            }
            v
        }
    };
    match state {
        Some(st) => st.vocabulary_resolver.resolve_merged(&base, req_vocab),
        None => VocabularyResolver::default().resolve_merged(&base, req_vocab),
    }
}

fn add_lexical_or_boundary_step(
    builder: Builder,
    name: &str,
    embed_cx: Option<&EmbedContext>,
    has_weigh_layout: bool,
    vocabulary: &ResolvedVocabulary,
) -> Result<(Builder, bool), Failure> {
    let builder = match name {
        _ if is_sat_step(name) => {
            let cx = embed_cx
                .ok_or_else(|| Failure::new(TURBO_E_BUNDLE_NOT_FOUND, 0, "turbo:sat needs a loaded SaT bundle"))?;
            builder.add(cx.scope(SatStep(cx.sat_annotator()?)))
        }
        "turbo-abbrev:schwartz-hearst" | "turbo-abbrev:abbreviations" | "turbo:abbreviations" => {
            builder.add(AbbreviationAnnotator)
        }
        "turbo-stem:terms" | "turbo:terms" => builder.add(TermAnnotator::default()),
        "turbo-stem:stemmer" | "turbo:stems" => builder.add(StemAnnotator::new(Algorithm::Porter)),
        "turbo-stopword:bundled" | "turbo-stopword:stopwords" | "turbo:stopwords" => match &vocabulary.stopwords {
            Some(sw) => builder.add(sw.stopword_annotator()),
            None => builder.add(StopwordAnnotator::new(ListChoice::Fixed(StopwordLanguage::English))),
        },
        "turbo-keywords:yake" | "turbo:keywords" => match &vocabulary.stopwords {
            Some(sw) => builder.add(sw.yake_annotator()),
            None => builder.add(YakeAnnotator::new(KeywordStopwords::bundled(StopwordLanguage::English))),
        },
        _ if is_glossary_step(name) => match &vocabulary.glossary {
            Some(g) => builder.add(g.annotator()),
            None => {
                return Err(Failure::new(
                    TURBO_E_INVALID_ARGUMENT,
                    0,
                    "turbo-glossary:annotator needs a glossary artifact: set vocabulary.glossary",
                ));
            }
        },
        "turbo:structure-boundaries" | "turbo:boundaries" if has_weigh_layout => {
            builder.step(Bound::new(StructureBoundaries { costs: Costs::default() }).write(0, STRUCTURE))
        }
        "turbo:structure-boundaries" | "turbo:boundaries" => {
            builder.add(StructureBoundaries { costs: Costs::default() })
        }
        "turbo:lexical-boundaries" => builder.step(LexicalBoundaries::default().bound()),
        "turbo:clause-boundaries" | "turbo:clause-cuts" => builder.step(ClauseBoundaries::default().bound()),
        "turbo:term-indexer" | "turbo:term-index" => builder.add(TermIndexer),
        "turbo:level-builder" | "turbo:levels" => builder.add(LevelBuilder),
        _ => return Ok((builder, false)),
    };
    Ok((builder, true))
}

fn add_pii_or_numeric_step(
    builder: Builder,
    name: &str,
    redaction: Option<&Redaction>,
    cased_norm_view: Option<&'static str>,
) -> Result<(Builder, bool), Failure> {
    let builder = match name {
        "turbo-pii:pii" | "turbo:pii" | "pii" => match redaction {
            None => builder.add(PiiDetector::pack(Pack::AllStructured)),
            Some(r) => builder.add(
                r.policy
                    .detector(Pack::AllStructured)
                    .map_err(|e| Failure::new(TURBO_E_INVALID_ARGUMENT, 0, format!("turbo-pii:pii: {e}")))?,
            ),
        },
        "turbo-pii:risk" | "turbo:pii-risk" | "pii-risk" => builder.add(PiiRiskScorer::new()),
        "turbo-pii:masked" | "turbo:pii-masked" | "pii-masked" => {
            let masked = MaskedView::by_kind('*')
                .map_err(|e| Failure::new(TURBO_E_INVALID_ARGUMENT, 0, format!("turbo-pii:masked: {e}")))?;
            builder.step(masked.bound())
        }
        REDACT_STEP | "turbo:pii-redact" | "pii-redact" => {
            let r = redaction.ok_or_else(|| {
                Failure::new(TURBO_E_INVALID_ARGUMENT, 0, "turbo-pii:redact needs a policy: set pii_redaction")
            })?;
            let step = RedactStep::new(Arc::clone(&r.policy));
            if r.dry_run { builder.add(step.dry_run()) } else { builder.step(step.bound()) }
        }
        "turbo-numeric:numbers" | "turbo:numbers" | "numbers" => builder.add(NumberScanner::default()),
        _ if super::rule_entities::is_money_step(name) => super::rule_entities::add_money(builder, cased_norm_view),
        _ if super::rule_entities::is_quantities_step(name) => {
            super::rule_entities::add_quantities(builder, cased_norm_view)
        }
        _ if super::rule_entities::is_temporal_step(name) => {
            super::rule_entities::add_temporal(builder, cased_norm_view)
        }
        _ if super::rule_entities::is_times_step(name) => super::rule_entities::add_times(builder, cased_norm_view),
        "turbo-numeric:document-date" | "turbo:document-date" | "document-date" => builder.add(DocumentDateSelector),
        _ => return Ok((builder, false)),
    };
    Ok((builder, true))
}

fn add_layout_or_table_step(builder: Builder, name: &str, norm: &NormState) -> Result<(Builder, bool), Failure> {
    let builder = match name {
        "turbo-structure:project-layout" | "layout_project" => {
            if norm.norm_chain.is_empty() {
                return Err(Failure::new(
                    TURBO_E_INVALID_ARGUMENT,
                    0,
                    "turbo-structure:project-layout requires a preceding normalizer step",
                ));
            }
            builder.given(Key::<LayoutBoxes>::DEFAULT).step(NormalizedLayoutProjectStep {
                norm_chain: norm.norm_chain.clone(),
                source_name: "",
                target_name: "normalized",
            })
        }
        "turbo:layout-boundaries" | "layout_boundaries" => {
            builder.given(Key::<LayoutBoxes>::DEFAULT).step(LayoutBoundaries::default().bound())
        }
        "turbo:weigh-layout-boundaries" | "weigh_layout_boundaries" => {
            builder.step(WeighLayoutBoundaries::default().bound())
        }
        "turbo:chunk-citations" | "chunk_citations" => {
            builder.given(Key::<LayoutBoxes>::DEFAULT).add(ChunkCitationAnnotator)
        }
        "turbo:table-boundaries" | "table_boundaries" => {
            builder.given(Key::<Tables>::DEFAULT).add(TableBoundaryAnnotator::default())
        }
        "turbo:table-headers" | "table_headers" | "turbo:chunk-table-headers" => {
            builder.given(Key::<Tables>::DEFAULT).add(TableHeaderAnnotator)
        }
        _ => return Ok((builder, false)),
    };
    Ok((builder, true))
}

/// Adds one block 5, lexical, PII, numeric, layout, or table step to `builder`
/// when `name` names one.
///
/// Returns the builder and whether the step was handled here.
#[allow(clippy::too_many_arguments)]
pub(super) fn add_step(
    builder: Builder,
    name: &str,
    embed_cx: Option<&EmbedContext>,
    norm: &NormState,
    step_names: &[&str],
    redaction: Option<&Redaction>,
    vocabulary: &ResolvedVocabulary,
) -> Result<(Builder, bool), Failure> {
    let has_weigh_layout =
        step_names.iter().any(|&s| matches!(s, "turbo:weigh-layout-boundaries" | "weigh_layout_boundaries"));
    let (builder, handled) = add_lexical_or_boundary_step(builder, name, embed_cx, has_weigh_layout, vocabulary)?;
    if handled {
        return Ok((builder, true));
    }
    let (builder, handled) = add_pii_or_numeric_step(builder, name, redaction, norm.cased_norm_view)?;
    if handled {
        return Ok((builder, true));
    }
    add_layout_or_table_step(builder, name, norm)
}

struct NormalizedLayoutProjectStep {
    norm_chain: Vec<&'static str>,
    source_name: &'static str,
    target_name: &'static str,
}

impl Step for NormalizedLayoutProjectStep {
    fn id(&self) -> &'static str {
        LayoutProjector::ID
    }

    fn reads(&self) -> Vec<KeyId> {
        let last_view = *self.norm_chain.last().unwrap_or(&"normalized");
        vec![Key::<View>::named(last_view).id(), Key::<LayoutBoxes>::named(self.source_name).id()]
    }

    fn required(&self) -> Vec<bool> {
        vec![true, true]
    }

    fn writes(&self) -> Vec<KeyId> {
        vec![Key::<LayoutBoxes>::named(self.target_name).id()]
    }

    fn anchors(&self) -> Vec<AnchorUse> {
        vec![AnchorUse::None]
    }

    fn compute(&self, docs: &[Document]) -> Box<dyn Any + Send> {
        let req_keys = self.reads();
        let src_key = Key::<LayoutBoxes>::named(self.source_name);
        let out: Vec<Option<Result<LayoutBoxes, Error>>> = docs
            .iter()
            .map(|doc| {
                if let Some(why) = check_required_inputs(doc, &req_keys) {
                    return Some(Err(Error::Skipped(why)));
                }
                let res = (|| {
                    let src = doc.require(&src_key)?;
                    let mut current: Option<LayoutBoxes> = None;
                    for &vname in &self.norm_chain {
                        let view = doc.require(&Key::<View>::named(vname))?;
                        let input = current.as_ref().unwrap_or(src);
                        let (projected,) = LayoutProjector.annotate((view, input))?;
                        current = Some(projected);
                    }
                    let final_layout = current.expect("non-empty norm_chain");
                    if self.target_name.is_empty() {
                        doc.project_layer(&final_layout, ViewId::SOURCE)
                    } else {
                        Ok(final_layout)
                    }
                })();
                Some(res)
            })
            .collect();
        Box::new(out)
    }

    fn store(&self, out: Box<dyn Any + Send>, docs: &mut [Document], status: &mut [Result<(), Error>]) {
        let reads = self.reads();
        store_single(
            out,
            Key::<LayoutBoxes>::named(self.target_name),
            &LayoutProjector,
            move |_| reads.clone(),
            docs,
            status,
        );
    }
}
