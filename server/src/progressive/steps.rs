//! Built-in first-party [`turbo_analysis::Annotator`] step registration for
//! `AnalyzeDocumentProgressive` (issues `#1218`, `#1302`, `#1325`).

use std::marker::PhantomData;
use std::sync::OnceLock;

use turbo_analysis::analyzer::Builder;
use turbo_analysis::{Analyzer, Bound, Document, Key};
use turbo_analysis_layers::{
    Boundaries, Chunks, DocumentDate, Entities, Levels, Money, Quantities, Sentences, Stems, Structure, Subwords,
    Temporals, Terms, Times, Tokens,
};
use turbo_geo::{BundledGazetteer, NameAnnotator, NameFinder};
use turbo_gliner::ExtractionSchema;
use turbo_relation::ZeroShotRelationConfig;
use turbo_sentdetect::RuleSentenceDetector;
use turbo_stopword_layers::Stopwords;
use turbo_structure::{StructureAnnotator, Syntax};
use turbo_tokenize::uax29::UntypedWordTokenizer;

use super::normalize::{
    NormalizedNameStep, NormalizedSourceStep, NormalizedStructureProjectStep, NormalizedTokensStep,
};

mod block5;
pub mod heads;
mod norm;
mod query;
mod relations;
mod rule_entities;

pub(super) use norm::is_normalizer_step;

use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT};
use crate::pii_policy::Redaction;
use crate::proto::result::{ChunkBudget, PipelineQuery, VocabularyBinding};
use crate::state::State;
use crate::vocabulary::ResolvedVocabulary;

pub(crate) const DEFAULT_STEPS: &[&str] = &[
    "turbo-structure:blocks",
    "turbo-sentdetect:rules",
    "turbo-tokenize:uax29-untyped",
    "turbo-abbrev:schwartz-hearst",
    "turbo-stem:terms",
    "turbo-stem:stemmer",
    "turbo-stopword:bundled",
    "turbo-keywords:yake",
    "turbo:structure-boundaries",
    "turbo:lexical-boundaries",
];

pub(crate) const MINIMAL_STEPS: &[&str] = &["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped"];

pub(crate) const CHUNKING_STEPS: &[&str] = &[
    "turbo-structure:blocks",
    "turbo-sentdetect:rules",
    "turbo-tokenize:uax29-untyped",
    "turbo-stem:terms",
    "turbo-stopword:bundled",
    "turbo:structure-boundaries",
    "turbo:lexical-boundaries",
];

fn bad(msg: impl Into<String>) -> Failure {
    Failure::new(TURBO_E_INVALID_ARGUMENT, 0, msg)
}

fn bundled_name_finder() -> NameFinder<'static> {
    static IMAGE: OnceLock<Vec<u8>> = OnceLock::new();
    let bytes = IMAGE.get_or_init(|| BundledGazetteer::get().name_image().expect("bundled gazetteer name image"));
    NameFinder::from_bytes(bytes).expect("valid bundled name image")
}

/// Whether `name` is the redact step, the one step a configured profile
/// fixes a `--pii-policy` for.
pub(crate) fn takes_policy(name: &str) -> bool {
    block5::is_redact_step(&turbo_analysis::ids::canonical_layer_name(name))
}

pub(super) fn step_needs_sparse(name: &str) -> bool {
    matches!(name, "turbo:sparse" | "turbo:sparse-terms" | "sparse_terms")
}

pub(super) fn step_needs_embed(name: &str) -> bool {
    block5::is_sat_step(name)
        || heads::is_head_step(name)
        || step_needs_sparse(name)
        || matches!(
            name,
            "turbo:subwords"
                | "subwords"
                | "turbo:sentence-vectors"
                | "sentence_vectors"
                | "turbo:chunk-vectors"
                | "chunk_vectors"
                | "turbo:sentence-chunk-vectors"
                | "sentence_chunk_vectors"
                | "turbo:subword-vectors"
                | "subword_vectors"
                | "turbo:level-vectors"
                | "level_vectors"
        )
}

fn is_structure_project_step(name: &str) -> bool {
    matches!(name, "turbo-structure:project" | "structure_project")
}

fn is_structure_blocks_step(name: &str) -> bool {
    matches!(name, "turbo-structure:blocks" | "turbo-structure:structure" | "turbo:structure")
}

/// Registers any layers already present on `initial_doc` as `given` on `builder`.
pub(super) fn register_given_layers(mut builder: Builder, initial_doc: &Document) -> Builder {
    macro_rules! given {
        ($($L:ty),+) => {
            $(if initial_doc.present(Key::<$L>::DEFAULT.id()) {
                builder = builder.given(Key::<$L>::DEFAULT);
            })+
        };
    }
    given!(
        Structure,
        Sentences,
        Tokens,
        Entities,
        Subwords,
        Terms,
        Stems,
        Stopwords,
        Boundaries,
        Chunks,
        Levels,
        Money,
        Quantities,
        Temporals,
        Times,
        DocumentDate
    );
    builder
}

mod embed;
mod ensemble;
mod gliner;
mod models;

pub use models::{Models, PLACES, compile_analyzer_with_models};

pub(crate) use embed::{EmbedContext, served_encoder_options};
use embed::{EmbedRequest, resolve_embed_context};

#[derive(Default)]
pub(crate) struct StepOptions<'a> {
    pub(crate) redaction: Option<&'a Redaction>,
    pub(crate) ensemble: Option<&'a crate::proto::result::EntityEnsemble>,
    pub(crate) open_span: Option<ExtractionSchema>,
    pub(crate) relations: Option<ZeroShotRelationConfig>,
    pub(crate) relation_model: &'a str,
    pub(crate) vocabulary: Option<&'a VocabularyBinding>,
    /// The turbo:chunker step's budget, when the request gives one.
    pub(crate) chunk_budget: Option<&'a ChunkBudget>,
    /// The query, and the models, of the query steps (#3523).
    pub(crate) query: Option<&'a PipelineQuery>,
    pub(crate) scope: super::cache::CallScope,
}

/// Builds an [`Analyzer`] from `initial_doc` and the requested `step_names`
/// without model state.
pub fn compile_analyzer(initial_doc: &Document, step_names: &[&str]) -> Result<Analyzer, Failure> {
    compile_analyzer_with_state(initial_doc, step_names, None, "", "", &[], StepOptions::default())
}

/// [`compile_analyzer`] with the redaction policy `turbo-pii:redact` runs.
pub fn compile_analyzer_with_redaction(
    initial_doc: &Document,
    step_names: &[&str],
    redaction: &Redaction,
) -> Result<Analyzer, Failure> {
    let options = StepOptions { redaction: Some(redaction), ..StepOptions::default() };
    compile_analyzer_with_state(initial_doc, step_names, None, "", "", &[], options)
}

/// Builds an [`Analyzer`] from `initial_doc`, resolving model-backed steps and
/// required profile bundles against `state`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_analyzer_with_state(
    initial_doc: &Document,
    step_names: &[&str],
    state: Option<&State>,
    model_name: &str,
    profile_name: &str,
    required_bundles: &[&str],
    options: StepOptions<'_>,
) -> Result<Analyzer, Failure> {
    let StepOptions {
        redaction,
        open_span,
        ensemble,
        relations,
        relation_model,
        vocabulary,
        chunk_budget,
        query,
        scope,
    } = options;
    let redacts = step_names.iter().any(|&s| block5::is_redact_step(s));
    if redaction.is_some() && !redacts {
        return Err(bad("pii_redaction is set but the steps do not include turbo-pii:redact"));
    }
    // A step named by a legacy layer id runs as the step its current id names.
    let canonical: Vec<_> = step_names.iter().map(|&s| turbo_analysis::ids::canonical_layer_name(s)).collect();
    let step_vec: Vec<&str> = canonical.iter().map(|s| s.as_ref()).collect();
    if chunk_budget.is_some() && !step_vec.iter().any(|&s| embed::is_chunker_step(s)) {
        return Err(embed::bad_budget("chunk_budget is set but the steps do not include turbo:chunker"));
    }
    let query = query::resolve(state, &step_vec, query, scope.clone())?;
    let wants_gliner = step_vec.contains(&"turbo:gliner");
    let gliner = if wants_gliner {
        let schema = open_span.ok_or_else(|| bad("turbo:gliner requires open_span labels"))?;
        Some((gliner::open(state, model_name)?, schema))
    } else {
        if open_span.is_some() {
            return Err(bad("open_span is set but the steps do not include turbo:gliner"));
        }
        None
    };
    let voters = ensemble::resolve(ensemble, state, gliner.as_ref().map(|(target, _)| target))?;
    let wants_relations = step_vec.contains(&"turbo:zero-shot-relations");
    let relation = if wants_relations {
        let config = relations.ok_or_else(|| bad("turbo:zero-shot-relations requires relation labels"))?;
        Some((relations::open(state, relation_model)?, config))
    } else {
        if relations.is_some() || !relation_model.trim().is_empty() {
            return Err(bad("relations are set but the steps do not include turbo:zero-shot-relations"));
        }
        None
    };
    let request = EmbedRequest {
        state,
        model_name,
        profile_name,
        required_bundles,
        step_names: &step_vec,
        other_model: gliner.is_some(),
    };
    let embed_cx = resolve_embed_context(request, scope)?;
    let vocab = block5::resolve_vocabulary(
        state,
        model_name,
        relation_model,
        embed_cx.as_ref().map(|cx| &*cx.loaded),
        vocabulary,
    )?;
    let models = Steps { embed_cx, gliner, voters, relation, query };
    compile_pipeline_with(initial_doc, step_names, models, (profile_name, redaction, chunk_budget), &vocab)
}

/// What the model steps of a call run on.
#[derive(Default)]
pub(super) struct Steps {
    embed_cx: Option<EmbedContext>,
    gliner: Option<(gliner::GlinerTarget, ExtractionSchema)>,
    voters: Option<ensemble::Voters>,
    relation: Option<(relations::RelationTarget, ZeroShotRelationConfig)>,
    query: Option<query::QueryPlan>,
}

pub(crate) fn compile_pipeline(
    initial_doc: &Document,
    step_names: &[&str],
    embed_cx: Option<EmbedContext>,
    profile_name: &str,
    redaction: Option<&Redaction>,
    vocabulary: &ResolvedVocabulary,
) -> Result<Analyzer, Failure> {
    let models = Steps { embed_cx, ..Steps::default() };
    compile_pipeline_with(initial_doc, step_names, models, (profile_name, redaction, None), vocabulary)
}

fn compile_pipeline_with(
    initial_doc: &Document,
    step_names: &[&str],
    models: Steps,
    (profile_name, redaction, chunk_budget): (&str, Option<&Redaction>, Option<&ChunkBudget>),
    vocabulary: &ResolvedVocabulary,
) -> Result<Analyzer, Failure> {
    let Steps { embed_cx, gliner, voters, relation, query } = models;
    let redacts = step_names.iter().any(|&s| block5::is_redact_step(s));
    if redaction.is_some() && !redacts {
        return Err(bad("pii_redaction is set but the steps do not include turbo-pii:redact"));
    }
    let canonical: Vec<_> = step_names.iter().map(|&s| turbo_analysis::ids::canonical_layer_name(s)).collect();
    let mut step_vec: Vec<&str> = canonical.iter().map(|s| s.as_ref()).collect();
    block5::append_bound_glossary(&mut step_vec, vocabulary);
    query::with_question(&mut step_vec, query.as_ref());
    let step_names = step_vec.as_slice();
    let step_names = &heads::expand(step_names, embed_cx.as_ref())?[..];
    let who = if profile_name.is_empty() { "pipeline".to_string() } else { format!("profile '{profile_name}'") };
    let head_plan = heads::plan(embed_cx.as_ref(), step_names, &who)?;
    let rule_plan = rule_entities::Plan::resolve(initial_doc, step_names)?;
    // The cased branch is built only for a step that reads cased text.
    let has_cased_reader = step_names.iter().any(|&s| {
        matches!(s, "turbo-sentdetect:rules" | "turbo:sentences" | "turbo-geo:names" | "turbo:entities")
            || rule_entities::reads_cased_view(s)
    });
    let mut norm = norm::NormState::new(step_names, has_cased_reader)?;
    let has_structure_project = step_names.iter().copied().any(is_structure_project_step);
    let has_structure_blocks = step_names.iter().copied().any(is_structure_blocks_step);

    let mut builder = register_given_layers(Analyzer::builder(), initial_doc);

    for &name in step_names {
        if name == "turbo:gliner" {
            let (target, schema) = gliner.as_ref().expect("GLiNER step resolved");
            let instance = rule_entities::Plan::gliner_instance(rule_plan.as_ref());
            builder = match &voters {
                Some(voters) => voters.add(builder, schema, instance),
                None => builder.step(gliner::GlinerStep::new(target.clone(), schema.clone(), instance)),
            };
            continue;
        }
        if name == "turbo:zero-shot-relations" {
            let (model, config) = relation.as_ref().expect("relation step resolved");
            builder = relations::add(builder, model.clone(), config.clone())?;
            continue;
        }
        match norm.add_step(builder, name) {
            Ok(next) => {
                builder = next;
                continue;
            }
            Err(same) => builder = same,
        }
        if rule_entities::is_rule_entities_step(name) {
            let plan = rule_plan.as_ref().expect("rule-entities plan resolved");
            builder = plan.add_step(builder, norm.cased_norm_view);
            continue;
        }

        let (builder_q, handled_q) = query::add_step(builder, name, query.as_ref());
        builder = builder_q;
        if handled_q {
            continue;
        }
        let (next_builder, handled) =
            block5::add_step(builder, name, embed_cx.as_ref(), &norm, step_names, redaction, vocabulary)?;
        let (next_builder, handled) = match handled {
            true => (next_builder, true),
            false => heads::add_step(next_builder, name, head_plan.as_ref()),
        };
        let (next_builder, handled) = match handled {
            true => (next_builder, true),
            false => embed::add_step(
                next_builder,
                name,
                embed_cx.as_ref(),
                norm.active_norm_view,
                gliner.as_ref(),
                chunk_budget,
            )?,
        };
        builder = next_builder;
        if handled {
            continue;
        }

        builder = match name {
            "turbo-structure:blocks" | "turbo-structure:structure" | "turbo:structure" => {
                let ann = StructureAnnotator::new(Syntax::Markdown);
                if has_structure_project && norm.total_norms > 0 {
                    builder.step(Bound::new(ann).write(0, "source"))
                } else if let Some(nv) = norm.active_norm_view {
                    builder.step(NormalizedSourceStep { annotator: ann, norm_view: nv, _marker: PhantomData })
                } else {
                    builder.add(ann)
                }
            }
            "turbo-structure:project" | "structure_project" => {
                if norm.norm_chain.is_empty() {
                    return Err(bad("turbo-structure:project requires a preceding normalizer step"));
                }
                let (src_name, dst_name) = if has_structure_blocks { ("source", "") } else { ("", "normalized") };
                builder.step(NormalizedStructureProjectStep {
                    norm_chain: norm.norm_chain.clone(),
                    source_name: src_name,
                    target_name: dst_name,
                })
            }
            "turbo-sentdetect:rules" | "turbo:sentences" => {
                let ann = RuleSentenceDetector::new("en");
                if let Some(nv) = norm.cased_norm_view {
                    builder.step(NormalizedSourceStep { annotator: ann, norm_view: nv, _marker: PhantomData })
                } else {
                    builder.add(ann)
                }
            }
            "turbo-tokenize:gliner-words" => {
                let ann = turbo_tokenize::gliner::GlinerWordTokenizer;
                if head_plan.as_ref().is_some_and(|p| p.learned_sentences) {
                    builder.step(Bound::new(ann).read(1, heads::UNREAD_SENTENCES))
                } else {
                    builder.add(ann)
                }
            }
            "turbo-tokenize:uax29-untyped" | "turbo:tokens" => {
                let ann = UntypedWordTokenizer::default();
                if head_plan.as_ref().is_some_and(|p| p.learned_sentences) {
                    // The learned sentences read the tokens, not the other way.
                    builder.step(Bound::new(ann).read(1, heads::UNREAD_SENTENCES))
                } else if let Some(nv) = norm.active_norm_view {
                    builder.step(NormalizedTokensStep { annotator: ann, norm_view: nv })
                } else {
                    builder.add(ann)
                }
            }
            "turbo-geo:names" | "turbo:entities" => {
                // Place names are matched as written, like rule sentences.
                // Beside GLiNER or rule-entity consensus merging, they are the
                // `places` instance.
                let instance = rule_entities::Plan::geo_instance(rule_plan.as_ref(), gliner.is_some());
                let ann = NameAnnotator::new(bundled_name_finder());
                if let Some(nv) = norm.cased_norm_view {
                    builder.step(NormalizedNameStep { annotator: ann, norm_view: nv, instance })
                } else {
                    builder.step(Bound::new(ann).write(0, instance))
                }
            }
            unknown => return Err(bad(format!("unknown pipeline step '{unknown}'"))),
        };
    }

    builder.build().map_err(|e| bad(format!("invalid pipeline DAG: {e}")))
}
