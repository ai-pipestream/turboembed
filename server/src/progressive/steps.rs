//! Built-in first-party [`turbo_analysis::Annotator`] step registration for
//! `AnalyzeDocumentProgressive` (issues `#1218`, `#1302`, `#1325`).

use turbo_analysis::{Analyzer, Document, Key};
use turbo_analysis_layers::{Entities, Money};
use turbo_gliner::ExtractionSchema;
use turbo_relation::ZeroShotRelationConfig;

mod block5;
mod builtin;
mod concepts;
pub mod heads;
mod norm;
mod query;
mod region;
mod relations;
mod rule_entities;
mod table_sentences;

pub(super) use norm::is_normalizer_step;
pub(crate) use region::conversion::is_step as is_conversion_step;
pub(crate) use region::money::wire as currency_source_to_wire;

use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT};
use crate::pii_policy::Redaction;
use crate::proto::result::{
    ChunkBudget, ConceptLinkingOptions, MoneyConversion, MoneyCurrency, PipelineQuery, VocabularyBinding,
};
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

/// Whether `name` is the redact step, the one step a configured profile
/// fixes a `--pii-policy` for.
pub(crate) fn takes_policy(name: &str) -> bool {
    block5::is_redact_step(&turbo_analysis::ids::canonical_layer_name(name))
}

/// Whether `r` names a query task (`TASK_RERANK`, `TASK_EXTRACTIVE_QA`)
/// a profile's `required_bundles` may list.
pub(crate) fn is_query_requirement(r: &str) -> bool {
    query::REQUIREMENTS.iter().any(|&(bundle, _)| bundle == r)
}

/// The name a refusal gives a call: the profile it runs, or `pipeline`.
fn who(profile_name: &str) -> String {
    if profile_name.is_empty() { "pipeline".to_string() } else { format!("profile '{profile_name}'") }
}

pub(super) fn step_needs_sparse(name: &str) -> bool {
    matches!(name, "turbo:sparse" | "turbo:sparse-terms" | "sparse_terms")
}

pub(super) fn is_subwords_step(name: &str) -> bool {
    matches!(name, "turbo:subwords" | "subwords")
}

pub(super) fn step_needs_vectors(name: &str) -> bool {
    matches!(
        name,
        "turbo:sentence-vectors"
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

/// Whether the step runs on the embed model the call names.
pub(super) fn step_needs_embed(name: &str) -> bool {
    block5::is_sat_step(name)
        || heads::is_head_step(name)
        || step_needs_sparse(name)
        || is_subwords_step(name)
        || step_needs_vectors(name)
}

pub(super) fn is_structure_blocks_step(name: &str) -> bool {
    matches!(name, "turbo-structure:blocks" | "turbo-structure:structure" | "turbo:structure")
}

mod bundle;
mod embed;
mod ensemble;
mod gliner;
mod models;
mod subwords;

pub use models::{Models, PLACES, compile_analyzer_with_models};

use bundle::BundleRequest;
pub(crate) use embed::{EmbedContext, served_encoder_options};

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
    pub(crate) concepts: Option<&'a ConceptLinkingOptions>,
    /// The currency the amounts are converted into.
    pub(crate) conversion: Option<&'a MoneyConversion>,
    /// What may decide the currency of an amount.
    pub(crate) currency: Option<&'a MoneyCurrency>,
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
        concepts,
        conversion,
        currency,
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
    let query = query::resolve(state, &step_vec, query, scope.clone(), profile_name)?;
    query::check_required(state, required_bundles, query.as_ref(), profile_name)?;
    let concepts_plan = concepts::resolve_plan(state, &step_vec, concepts)?;
    let evidence = region::money::Evidence::resolve(currency)?;
    let conversion = region::conversion::resolve(state, &step_vec, conversion, evidence)?;
    let wants_gliner = step_vec.contains(&"turbo:gliner");
    let gliner = if wants_gliner {
        let schema = open_span.ok_or_else(|| bad("turbo:gliner requires open_span labels"))?;
        Some((gliner::open(state, model_name, scope.clone())?, schema))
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
        Some((relations::open(state, relation_model, scope.clone())?, config))
    } else {
        if relations.is_some() || !relation_model.trim().is_empty() {
            return Err(bad("relations are set but the steps do not include turbo:zero-shot-relations"));
        }
        None
    };
    let request = BundleRequest {
        state,
        model_name,
        profile_name,
        required_bundles,
        step_names: &step_vec,
        other_model: gliner.is_some(),
    };
    let embed_cx = bundle::resolve(request, scope.clone())?;
    let selected = embed_cx.as_ref().map(|cx| &*cx.loaded);
    let vocab = block5::resolve_vocabulary(state, model_name, relation_model, selected, vocabulary)?;
    let models =
        Steps { embed_cx, gliner, voters, relation, query, concepts: concepts_plan, conversion, evidence, scope };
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
    concepts: Option<concepts::ResolvedConceptsPlan>,
    conversion: Option<region::conversion::Converter>,
    evidence: region::money::Evidence,
    scope: super::cache::CallScope,
}

pub(crate) fn compile_pipeline(
    initial_doc: &Document,
    step_names: &[&str],
    profile_name: &str,
    redaction: Option<&Redaction>,
    vocabulary: &ResolvedVocabulary,
) -> Result<Analyzer, Failure> {
    compile_pipeline_with(initial_doc, step_names, Steps::default(), (profile_name, redaction, None), vocabulary)
}

/// The least score a default entity needs for a step that takes each for
/// sure: a place's where the place-name or the country-name step writes the
/// default entities, in this run or in the one that made `initial_doc`, since
/// they report the names they doubt as well.
pub(super) fn least_entity_score(initial_doc: &Document, step_names: &[&str], geo_instance: &str) -> f64 {
    let default = Key::<Entities>::DEFAULT;
    let names = |s: &&str| rule_entities::is_geo_step(s) || region::is_countries_step(s);
    if geo_instance == default.name && step_names.iter().any(names) {
        return turbo_analysis_layers::PLACE_SCORE;
    }
    turbo_analysis_layers::least_entity_score(initial_doc, default.id())
}

fn compile_pipeline_with(
    initial_doc: &Document,
    step_names: &[&str],
    models: Steps,
    (profile_name, redaction, chunk_budget): (&str, Option<&Redaction>, Option<&ChunkBudget>),
    vocabulary: &ResolvedVocabulary,
) -> Result<Analyzer, Failure> {
    let Steps { embed_cx, gliner, voters, relation, query, concepts, conversion, evidence, scope } = models;
    let redacts = step_names.iter().any(|&s| block5::is_redact_step(s));
    if redaction.is_some() && !redacts {
        return Err(bad("pii_redaction is set but the steps do not include turbo-pii:redact"));
    }
    let canonical: Vec<_> = step_names.iter().map(|&s| turbo_analysis::ids::canonical_layer_name(s)).collect();
    let mut step_vec: Vec<&str> = canonical.iter().map(|s| s.as_ref()).collect();
    block5::append_bound_glossary(&mut step_vec, vocabulary);
    query::with_question(&mut step_vec, query.as_ref());
    region::with_needed(&mut step_vec, initial_doc, evidence.reads_countries());
    if evidence.given && !step_vec.iter().any(|s| region::money::is_step(s)) {
        return Err(region::money::unused(initial_doc.present(Key::<Money>::DEFAULT.id())));
    }
    let expanded = heads::expand(step_vec.as_slice(), embed_cx.as_ref())?;
    let step_names = expanded.as_slice();
    let who = who(profile_name);
    let mut head_plan = heads::plan(embed_cx.as_ref(), step_names, &who)?;
    let rule_plan = rule_entities::Plan::resolve(initial_doc, step_names)?;
    let beside = gliner.is_some() || region::has_countries(step_names);
    let geo_instance = rule_entities::Plan::geo_instance(rule_plan.as_ref(), beside);
    let countries = region::countries_instance(initial_doc, step_names);
    // The country step passes on what the place-name step wrote, so where it
    // writes the default entities they are held to the same score.
    let sure = if region::has_countries(step_names) { countries } else { geo_instance };
    let least = least_entity_score(initial_doc, step_names, sure);
    if let Some(plan) = &mut head_plan {
        plan.least_entity_score = least;
    }
    // The cased branch is built only for a step that reads cased text.
    let has_cased_reader = step_names
        .iter()
        .any(|&s| builtin::reads_cased_view(s) || rule_entities::reads_cased_view(s) || region::reads_cased_view(s));
    let mut norm = norm::NormState::new(step_names, has_cased_reader)?;
    let learned_sentences = head_plan.as_ref().is_some_and(|p| p.learned_sentences);

    let mut builder = block5::register_given_layers(Analyzer::builder(), initial_doc, step_names);
    builder = region::with_given(builder, initial_doc, step_names);
    let (with_held, mut subword_instance) =
        subwords::SubwordInstance::resolve(builder, initial_doc, step_names, embed_cx.as_ref())?;
    builder = with_held;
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
            let config = ZeroShotRelationConfig { min_entity_score: least, ..config.clone() };
            builder = relations::add(builder, model.clone(), config)?;
            continue;
        }
        match norm.add_step(builder, name) {
            Ok(next) => {
                builder = next;
                continue;
            }
            Err(same) => builder = same,
        }
        match region::add_step(builder, name, countries, norm.cased_norm_view, evidence) {
            Ok(next) => {
                builder = next;
                continue;
            }
            Err(same) => builder = same,
        }
        if region::conversion::is_step(name) {
            let converter = conversion.clone().ok_or_else(region::conversion::missing)?;
            builder = builder.step(converter.bound());
            continue;
        }
        if rule_entities::is_rule_entities_step(name) {
            let plan = rule_plan.as_ref().expect("rule-entities plan resolved");
            builder = plan.add_step(builder, norm.cased_norm_view);
            continue;
        }
        let (builder_pc, handled_pc) = concepts::add_phrase_chunks_step(builder, name);
        if handled_pc {
            builder = builder_pc;
            continue;
        }
        if concepts::is_concepts_step(name) {
            let plan = concepts.as_ref().ok_or_else(|| {
                Failure::new(
                    TURBO_E_INVALID_ARGUMENT,
                    concepts::CONCEPTS_FIELD,
                    "turbo:concepts requires concepts options naming scheme_ids and inputs",
                )
            })?;
            builder = concepts::add_concepts_step(
                builder_pc,
                initial_doc,
                step_names,
                plan,
                embed_cx.as_ref(),
                norm.active_norm_view,
                scope.clone(),
            );
            continue;
        }
        let (builder_q, handled_q) = query::add_step(builder_pc, name, query.as_ref());
        if handled_q {
            builder = builder_q;
            continue;
        }
        let (next_builder, handled) =
            block5::add_step(builder_q, name, embed_cx.as_ref(), &norm, step_names, redaction, vocabulary)?;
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
                &mut subword_instance,
            )?,
        };
        if handled {
            builder = next_builder;
            continue;
        }
        let text_cx = builtin::BuiltinTextCx { initial_doc, norm: &norm, step_names, learned_sentences, geo_instance };
        builder = builtin::add_builtin_text_step(next_builder, name, &text_cx)?;
    }

    builder.build().map_err(|e| bad(format!("invalid pipeline DAG: {e}")))
}
