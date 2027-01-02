use std::sync::Arc;

use turbo::{TURBO_PRECISION_EXACT, TURBO_PRECISION_FASTEST, TURBO_TASK_EMBED};
use turbo_analysis::Bound;
use turbo_analysis::analyzer::Builder;
use turbo_analysis_embed::{
    ChunkVectors, Device, EncoderOptions, LevelVectors, Precision, SentenceChunkVectors, SentenceVectors,
    SparseAnnotator, SubwordAnnotator, SubwordVectors, VectorAnnotator,
};
use turbo_analysis_layers::VectorKind;
use turbo_chunker::{Budget, Chunker};
use turbo_gliner::ExtractionSchema;
use turbo_sat::SatAnnotator;

use super::super::cache::{CallScope, ScopedAnnotator};
use super::super::normalize::NormalizedSubwordsStep;
use super::heads::{self, HeadGroup, HeadStep};
use crate::api::{Failure, TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INVALID_ARGUMENT};
use crate::proto::result::ChunkBudget;
use crate::state::{Loaded, Served, State};

/// `AnalyzePipelineRequest.model`, the field a refusal of the model names.
const MODEL_FIELD: u32 = 7;

/// `AnalyzePipelineRequest.chunk_budget`, the field a refusal of it names.
const CHUNK_BUDGET_FIELD: u32 = 19;

/// The pipeline chunker's default size weight: a chunk a whole target
/// away from the target pays what one plain sentence boundary costs
/// (`Boundaries::UNIT`), as the chunker's other callers price it
/// (docs/chunker-size-weight.md has the measurement behind it).
const SIZE_WEIGHT: u32 = 1000;

pub(super) fn is_chunker_step(name: &str) -> bool {
    matches!(name, "turbo:chunker" | "turbo:chunks")
}

pub(super) fn bad_budget(message: impl Into<String>) -> Failure {
    Failure::new(TURBO_E_INVALID_ARGUMENT, CHUNK_BUDGET_FIELD, message)
}

/// The chunker's budget: what the request asks for, over the defaults of
/// the embedding model whose tokens it counts. `model` is the most
/// tokens one window of that model holds and the tokens every row
/// carries besides its text; none without an embedding model. A zero
/// `size_weight` keeps `SIZE_WEIGHT`.
pub(super) fn chunk_budget(model: Option<(u32, u32)>, asked: Option<&ChunkBudget>) -> Result<Budget, Failure> {
    let (window, overhead) = model.unwrap_or((256, 0));
    let (max_tokens, target_tokens, asked_weight) =
        asked.map_or((0, 0, 0), |b| (b.max_tokens, b.target_tokens, b.size_weight));
    let max = if max_tokens == 0 { window } else { max_tokens };
    if model.is_some() && max > window {
        return Err(bad_budget(format!(
            "chunk_budget.max_tokens {max} is over the {window} tokens one window of the model holds"
        )));
    }
    if max_tokens != 0 && max <= overhead {
        return Err(bad_budget(format!(
            "chunk_budget.max_tokens {max} leaves no room for text: every row carries {overhead} tokens besides it"
        )));
    }
    if target_tokens > max {
        return Err(bad_budget(format!("chunk_budget.target_tokens {target_tokens} is over max_tokens {max}")));
    }
    let target = if target_tokens == 0 { (max / 2).max(1) } else { target_tokens };
    let size_weight = if asked_weight == 0 { SIZE_WEIGHT } else { asked_weight };
    Ok(Budget { max, target, size_weight, overhead })
}

/// The encoder options a progressive call over `loaded` opens its
/// encoders with: the loaded session's device, precision and shape.
pub(crate) fn served_encoder_options(loaded: &Loaded) -> EncoderOptions {
    let slot = &loaded.slots[0];
    let precision = match slot.desc.precision {
        TURBO_PRECISION_FASTEST => Precision::Fastest,
        TURBO_PRECISION_EXACT => Precision::Exact,
        _ => Precision::Model,
    };
    EncoderOptions {
        device: Device::Index(loaded.device),
        precision,
        max_batch: slot.info.max_batch,
        max_seq: slot.info.max_seq,
        max_ranges: 0,
        cpu_threads: 0,
        layers: 0,
    }
}

#[derive(Clone)]
pub(crate) struct EmbedContext {
    pub(super) served: Arc<Served>,
    pub(super) loaded: Arc<Loaded>,
    pub(super) scope: CallScope,
}

impl EmbedContext {
    pub(super) fn encoder_options(&self) -> EncoderOptions {
        served_encoder_options(&self.loaded)
    }

    pub(super) fn scope<A>(&self, annotator: A) -> ScopedAnnotator<A> {
        ScopedAnnotator::new(annotator, self.scope.clone())
    }

    pub(super) fn subword_annotator(&self) -> Result<Arc<SubwordAnnotator>, Failure> {
        self.served.progressive.subword_annotator(&self.loaded)
    }

    pub(super) fn vector_annotator(&self) -> Result<Arc<VectorAnnotator>, Failure> {
        self.served.progressive.vector_annotator(&self.loaded, &self.encoder_options())
    }

    pub(super) fn sparse_annotator(&self) -> Result<Arc<SparseAnnotator>, Failure> {
        self.served.progressive.sparse_annotator(&self.loaded, &self.encoder_options())
    }

    pub(super) fn sat_annotator(&self) -> Result<Arc<SatAnnotator>, Failure> {
        self.served.progressive.sat_annotator(&self.loaded, &self.encoder_options())
    }

    pub(super) fn concept_encoder(&self) -> Result<turbo_entity_linker::ConceptEncoder, Failure> {
        self.served.progressive.concept_encoder(&self.loaded, &self.encoder_options())
    }

    pub(super) fn head_group(&self, steps: &[(HeadStep, Option<&str>)], who: &str) -> Result<Arc<HeadGroup>, Failure> {
        self.served.progressive.head_group(&self.loaded, &self.encoder_options(), steps, who, self.scope.clone())
    }
}

pub(super) fn add_step(
    builder: Builder,
    name: &str,
    embed_cx: Option<&EmbedContext>,
    active_norm_view: Option<&'static str>,
    gliner: Option<&(super::gliner::GlinerTarget, ExtractionSchema)>,
    budget: Option<&ChunkBudget>,
) -> Result<(Builder, bool), Failure> {
    let builder = match name {
        "turbo:subwords" | "subwords" => {
            if let Some(cx) = embed_cx {
                let ann = cx.subword_annotator()?;
                if let Some(nv) = active_norm_view {
                    builder.step(NormalizedSubwordsStep { annotator: ann, norm_view: nv })
                } else {
                    builder.add(ann)
                }
            } else {
                let (target, _) = gliner.expect("GLiNER subwords resolved");
                let ann = turbo_gliner::GlinerSubwords::new(target.model.clone());
                if let Some(nv) = active_norm_view {
                    builder.step(NormalizedSubwordsStep { annotator: ann, norm_view: nv })
                } else {
                    builder.add(ann)
                }
            }
        }
        name if is_chunker_step(name) => {
            let model = match embed_cx {
                Some(cx) => {
                    let va = cx.vector_annotator()?;
                    Some((va.width(), va.overhead()))
                }
                None => None,
            };
            builder.add(Chunker { budget: chunk_budget(model, budget)? })
        }
        "turbo:sentence-vectors" | "sentence_vectors" => {
            let cx = embed_cx.expect("embed context resolved");
            builder.add(cx.scope(SentenceVectors(cx.vector_annotator()?)))
        }
        "turbo:chunk-vectors" | "chunk_vectors" => {
            let cx = embed_cx.expect("embed context resolved");
            builder.add(cx.scope(ChunkVectors(cx.vector_annotator()?)))
        }
        "turbo:sentence-chunk-vectors" | "sentence_chunk_vectors" => {
            let cx = embed_cx.expect("embed context resolved");
            builder.add(cx.scope(SentenceChunkVectors(cx.vector_annotator()?)))
        }
        "turbo:subword-vectors" | "subword_vectors" => {
            let cx = embed_cx.expect("embed context resolved");
            builder.add(cx.scope(SubwordVectors(cx.vector_annotator()?)))
        }
        "turbo:level-vectors" | "level_vectors" => {
            let cx = embed_cx.expect("embed context resolved");
            let step = cx.scope(LevelVectors(cx.vector_annotator()?));
            builder.step(Bound::new(step).write(0, VectorKind::Local.name()).write(1, VectorKind::Contextual.name()))
        }
        "turbo:sparse" | "turbo:sparse-terms" | "sparse_terms" => {
            let cx = embed_cx.expect("embed context resolved");
            builder.add(cx.scope(cx.sparse_annotator()?))
        }
        _ => return Ok((builder, false)),
    };
    Ok((builder, true))
}

/// What a progressive call names for its embed model: the served models,
/// the model and profile of the request, and what its steps ask for.
pub(super) struct EmbedRequest<'a> {
    pub(super) state: Option<&'a State>,
    pub(super) model_name: &'a str,
    pub(super) profile_name: &'a str,
    pub(super) required_bundles: &'a [&'a str],
    pub(super) step_names: &'a [&'a str],
    /// Whether another model than an embed model serves the call's
    /// subwords.
    pub(super) other_model: bool,
}

/// What the steps of a call need of an embed model, and the name the
/// call goes by in a refusal.
struct Needs {
    who: String,
    sparse: bool,
    heads: Vec<HeadStep>,
    any_head: bool,
}

/// The embed model a call's steps run on, or none when no step reads one.
pub(super) fn resolve_embed_context(
    request: EmbedRequest<'_>,
    scope: CallScope,
) -> Result<Option<EmbedContext>, Failure> {
    let EmbedRequest { state, model_name, profile_name, required_bundles, step_names, other_model } = request;
    let sparse = required_bundles.contains(&"embed.sparse") || step_names.iter().copied().any(super::step_needs_sparse);
    let needs_embed = sparse
        || required_bundles.contains(&"TASK_EMBED")
        || step_names
            .iter()
            .copied()
            .filter(|name| !other_model || *name != "turbo:subwords")
            .any(super::step_needs_embed);

    let who = super::who(profile_name);
    let kind = if profile_name.is_empty() { "pipeline" } else { "profile" };
    let model = model_name.trim();
    let optional_embed = step_names.iter().copied().any(super::concepts::is_concepts_step);
    if !needs_embed {
        if optional_embed {
            let needs = Needs { who, sparse: false, heads: Vec::new(), any_head: false };
            if !model.is_empty() && !other_model {
                let Some(st) = state else {
                    return Err(crate::state::not_found(model));
                };
                let (served, loaded) = named_model(st, model, &needs)?;
                return Ok(Some(EmbedContext { served, loaded, scope }));
            }
            let found = state.and_then(State::default_embed);
            return Ok(found.map(|(served, loaded)| EmbedContext { served, loaded, scope }));
        }
        if !model.is_empty() && !other_model {
            refuse_unused_model(state, model, &who, kind)?;
        }
        return Ok(None);
    }

    let Some(st) = state else {
        return Err(not_loaded(&who, "TASK_EMBED"));
    };
    let heads = heads::needed(step_names, required_bundles);
    let needs = Needs { who, sparse, heads, any_head: required_bundles.contains(&heads::ANY_HEAD) };
    let (served, loaded) = if model.is_empty() { select_served(st, &needs)? } else { named_model(st, model, &needs)? };
    Ok(Some(EmbedContext { served, loaded, scope }))
}

/// The refusal of a call that requires `bundle` when no served model
/// provides it.
fn not_loaded(who: &str, bundle: &str) -> Failure {
    Failure::new(TURBO_E_BUNDLE_NOT_FOUND, 0, format!("{who} requires bundle '{bundle}', which is not loaded"))
}

/// Refuses the model a call names when no step of the call reads a model
/// and the model brings no vocabulary. No step reads a model, so a named
/// one serves only through the vocabulary bound to it. A name that is not
/// served is not found, as everywhere else; a served model with no
/// vocabulary is a request for a model the steps do not use.
fn refuse_unused_model(state: Option<&State>, model: &str, who: &str, kind: &str) -> Result<(), Failure> {
    let served = match state {
        Some(st) => st.ready_served(model)?,
        None => return Err(crate::state::not_found(model)),
    };
    if served.vocabulary.is_empty() {
        let why = format!("model {model:?} is served but has no vocabulary for this {kind}");
        let message = format!("{who} uses no model; leave model empty ({why})");
        return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, MODEL_FIELD, message));
    }
    Ok(())
}

/// The model the call names, when it is a loaded embed model with all the
/// call needs.
fn named_model(st: &State, model: &str, needs: &Needs) -> Result<(Arc<Served>, Arc<Loaded>), Failure> {
    let who = &needs.who;
    let (served, loaded) = st
        .ready(model, "")
        .map_err(|f| Failure::new(f.code, f.field, format!("{} (required bundle 'TASK_EMBED')", f.message)))?;
    if loaded.task != TURBO_TASK_EMBED {
        return Err(Failure::new(
            TURBO_E_BUNDLE_NOT_FOUND,
            0,
            format!("{who} requires bundle 'TASK_EMBED', which model '{model}' does not provide"),
        ));
    }
    if needs.sparse {
        let embed = loaded
            .embed()
            .map_err(|f| Failure::new(f.code, f.field, format!("{} (required bundle 'embed.sparse')", f.message)))?;
        if embed.mlm.is_none() {
            return Err(Failure::new(
                TURBO_E_BUNDLE_NOT_FOUND,
                0,
                format!("{who} requires bundle 'embed.sparse', which model '{model}' does not provide"),
            ));
        }
    }
    heads::check_model(&loaded, who, model, &needs.heads, needs.any_head)?;
    Ok((served, loaded))
}

/// The served embed model that has all the call needs, for a call that
/// names none: the server's default when vectors are all it needs, else
/// the first served with the heads or the sparse terms.
fn select_served(st: &State, needs: &Needs) -> Result<(Arc<Served>, Arc<Loaded>), Failure> {
    let who = &needs.who;
    if !needs.sparse && !needs.any_head && needs.heads.is_empty() {
        return st.default_embed().ok_or_else(|| not_loaded(who, "TASK_EMBED"));
    }
    let served_embed: Vec<(Arc<Served>, Arc<Loaded>)> = st
        .listing()
        .into_iter()
        .filter_map(|m| m.loaded.get().cloned().filter(|l| l.task == TURBO_TASK_EMBED).map(|l| (m, l)))
        .collect();
    if served_embed.is_empty() {
        return Err(not_loaded(who, "TASK_EMBED"));
    }
    let embed_models: Vec<Arc<Loaded>> = served_embed.iter().map(|(_, l)| Arc::clone(l)).collect();
    let selected = heads::select(embed_models, who, &needs.heads, needs.any_head)?;
    let with_served = |loaded: Arc<Loaded>| {
        let served = served_embed.iter().find(|(_, l)| Arc::ptr_eq(l, &loaded)).expect("selected from served_embed");
        (served.0.clone(), loaded)
    };
    if needs.sparse {
        return selected
            .into_iter()
            .find(|loaded| loaded.embed().is_ok_and(|e| e.mlm.is_some()))
            .map(with_served)
            .ok_or_else(|| not_loaded(who, "embed.sparse"));
    }
    Ok(with_served(selected.into_iter().next().expect("non-empty")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a call without served models answers for a model name, a list
    /// of steps and whether another model serves the subwords: nothing
    /// when no model is resolved, or the code, field and message of the
    /// refusal.
    fn unserved(model_name: &str, step_names: &[&str], other_model: bool) -> Option<(i32, u32, String)> {
        let request =
            EmbedRequest { state: None, model_name, profile_name: "", required_bundles: &[], step_names, other_model };
        match resolve_embed_context(request, CallScope::default()) {
            Ok(None) => None,
            Ok(Some(_)) => panic!("a model was resolved where none is served"),
            Err(failure) => Some((failure.code, failure.field, failure.message)),
        }
    }

    /// Where no model is served, a model named for steps that read none
    /// is not found, by its name without the spaces around it. No name,
    /// or a name another model's step takes, is no refusal.
    #[test]
    fn a_model_named_where_none_is_served_is_not_found() {
        let rules = ["turbo-sentdetect:rules"];
        let not_found = (TURBO_E_BUNDLE_NOT_FOUND, 0, "no model tiny is served here".to_string());
        assert_eq!(unserved(" tiny ", &rules, false), Some(not_found));
        assert_eq!(unserved("", &rules, false), None);
        assert_eq!(unserved("  ", &rules, false), None);
        assert_eq!(unserved("tiny", &rules, true), None);
    }

    /// Steps that read an embed model are refused where none is served,
    /// whether a model is named or not.
    #[test]
    fn steps_that_read_a_model_are_refused_where_none_is_served() {
        let vectors = ["turbo:sentence-vectors"];
        let message = "pipeline requires bundle 'TASK_EMBED', which is not loaded".to_string();
        for model in ["", "tiny"] {
            assert_eq!(unserved(model, &vectors, false), Some((TURBO_E_BUNDLE_NOT_FOUND, 0, message.clone())));
        }
    }

    /// The budget is the model's defaults until the request asks: one
    /// window at most, half of it aimed at, 1000 for the size weight, and
    /// what is asked is held to the window and to the room a row has for
    /// text.
    #[test]
    fn the_chunk_budget_is_the_requests_over_the_models_defaults() {
        let ask = |max_tokens, target_tokens| ChunkBudget { max_tokens, target_tokens, size_weight: 0 };
        let weighted = |max_tokens, target_tokens, size_weight| ChunkBudget { max_tokens, target_tokens, size_weight };
        let of =
            |model, asked: Option<ChunkBudget>| chunk_budget(model, asked.as_ref()).map_err(|f| (f.field, f.message));
        // A zero size_weight keeps 1000 at every target: one sentence boundary.
        let budget = |max, target, overhead| Ok(Budget { max, target, size_weight: 1000, overhead });
        let with_weight = |max, target, size_weight, overhead| Ok(Budget { max, target, size_weight, overhead });
        // Unasked, and asked with every field 0: as before the field was there.
        assert_eq!(of(Some((510, 2)), None), budget(510, 255, 2));
        assert_eq!(of(Some((510, 2)), Some(ask(0, 0))), budget(510, 255, 2));
        assert_eq!(of(None, None), budget(256, 128, 0));
        assert_eq!(of(Some((1, 2)), None), budget(1, 1, 2));
        // Asked.
        assert_eq!(of(Some((510, 2)), Some(ask(64, 0))), budget(64, 32, 2));
        assert_eq!(of(Some((510, 2)), Some(ask(64, 48))), budget(64, 48, 2));
        assert_eq!(of(Some((510, 2)), Some(ask(0, 100))), budget(510, 100, 2));
        assert_eq!(of(Some((510, 2)), Some(ask(510, 510))), budget(510, 510, 2));
        assert_eq!(of(Some((510, 2)), Some(ask(3, 0))), budget(3, 1, 2));
        // A non-zero size_weight sets the chunker's size weight, with or
        // without max_tokens and target_tokens.
        assert_eq!(of(Some((510, 2)), Some(weighted(0, 0, 1))), with_weight(510, 255, 1, 2));
        assert_eq!(of(Some((510, 2)), Some(weighted(64, 32, 64))), with_weight(64, 32, 64, 2));
        assert_eq!(of(Some((510, 2)), Some(weighted(64, 32, 1000))), budget(64, 32, 2));
        assert_eq!(of(Some((510, 2)), Some(weighted(64, 32, 8000))), with_weight(64, 32, 8000, 2));
        assert_eq!(of(None, Some(weighted(0, 0, u32::MAX))), with_weight(256, 128, u32::MAX, 0));
        // No embedding model has no window to hold the budget to.
        assert_eq!(of(None, Some(ask(1000, 0))), budget(1000, 500, 0));
        assert_eq!(of(None, Some(ask(1, 0))), budget(1, 1, 0));
        // Refused, naming the field.
        for (asked, says) in [
            (ask(511, 0), "max_tokens 511 is over the 510 tokens one window"),
            (weighted(511, 0, 64), "max_tokens 511 is over the 510 tokens one window"),
            (ask(2, 0), "max_tokens 2 leaves no room for text: every row carries 2 tokens"),
            (ask(1, 0), "max_tokens 1 leaves no room for text"),
            (ask(64, 65), "target_tokens 65 is over max_tokens 64"),
            (weighted(64, 65, 8000), "target_tokens 65 is over max_tokens 64"),
            (ask(0, 511), "target_tokens 511 is over max_tokens 510"),
        ] {
            let (field, message) = of(Some((510, 2)), Some(asked)).unwrap_err();
            assert_eq!(field, CHUNK_BUDGET_FIELD, "{message}");
            assert!(message.contains(says), "{message}");
        }
        let (_, message) = of(None, Some(ask(8, 9))).unwrap_err();
        assert!(message.contains("target_tokens 9 is over max_tokens 8"), "{message}");
    }
}
