//! The served `TASK_EMBED` bundle the steps of a progressive call run on:
//! the one the call names. A call with a step that runs on a bundle and
//! no name is refused.

use std::sync::Arc;

use turbo::TURBO_TASK_EMBED;

use super::super::cache::CallScope;
use super::embed::EmbedContext;
use super::heads::{self, HeadStep};
use crate::api::{Failure, TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INVALID_ARGUMENT};
use crate::state::{Loaded, Served, State};

/// `AnalyzePipelineRequest.model`, the field a refusal of the model names.
const MODEL_FIELD: u32 = 7;

/// What a progressive call names for its bundle: the served models, the
/// model and profile of the request, and what its steps ask for.
pub(super) struct BundleRequest<'a> {
    pub(super) state: Option<&'a State>,
    pub(super) model_name: &'a str,
    pub(super) profile_name: &'a str,
    pub(super) required_bundles: &'a [&'a str],
    pub(super) step_names: &'a [&'a str],
    /// Whether another model than an embed model serves the call's
    /// subwords.
    pub(super) other_model: bool,
}

/// What the steps of a call need, and the name the call goes by in a
/// refusal.
struct Needs<'a> {
    who: String,
    /// The steps that run on a bundle. The concept step takes one and
    /// needs none.
    steps: Vec<&'a str>,
    /// The first capability the call's profile requires of a bundle.
    required: Option<&'a str>,
    sparse: bool,
    heads: Vec<HeadStep>,
    /// Whether the call's profile requires a bundle with some head.
    any_head: bool,
}

impl<'a> Needs<'a> {
    fn of(request: &BundleRequest<'a>) -> Needs<'a> {
        let (steps, required) = (request.step_names, request.required_bundles);
        let runs = |s: &&str| super::step_needs_embed(s) && !(request.other_model && super::is_subwords_step(s));
        let of_query = |r: &str| super::query::REQUIREMENTS.iter().any(|(bundle, _)| *bundle == r);
        Needs {
            who: super::who(request.profile_name),
            steps: steps.iter().copied().filter(runs).collect(),
            required: required.iter().copied().find(|r| !of_query(r)),
            sparse: required.contains(&"embed.sparse") || steps.iter().copied().any(super::step_needs_sparse),
            heads: heads::needed(steps, required),
            any_head: required.contains(&heads::ANY_HEAD),
        }
    }

    /// The refusal of a call that names no model for what it needs of one.
    fn unnamed(&self) -> Failure {
        let who = &self.who;
        let message = match (self.steps.as_slice(), self.required) {
            ([], Some(required)) => format!(
                "{who} requires bundle '{required}' of its model and names none; set model to a served model that \
                 provides it"
            ),
            (steps, _) => format!(
                "{who} runs {} on a model and names none; set model to a served model that provides them",
                steps.join(", ")
            ),
        };
        Failure::new(TURBO_E_INVALID_ARGUMENT, MODEL_FIELD, message)
    }
}

/// The bundle a call's steps run on, none when no step runs on one.
pub(super) fn resolve(request: BundleRequest<'_>, scope: CallScope) -> Result<Option<EmbedContext>, Failure> {
    let needs = Needs::of(&request);
    let BundleRequest { state, model_name, profile_name, step_names, other_model, .. } = request;
    let model = model_name.trim();
    if needs.steps.is_empty() && needs.required.is_none() {
        if model.is_empty() || other_model {
            return Ok(None);
        }
        if !step_names.iter().copied().any(super::concepts::is_concepts_step) {
            let kind = if profile_name.is_empty() { "pipeline" } else { "profile" };
            refuse_unused_model(state, model, &needs.who, kind)?;
            return Ok(None);
        }
    }
    if model.is_empty() {
        return Err(needs.unnamed());
    }
    let st = state.ok_or_else(|| crate::state::not_found(model))?;
    let (served, loaded) = named_model(st, model, &needs)?;
    Ok(Some(EmbedContext { served, loaded, scope }))
}

/// Refuses the model named by a call whose steps read none: as not found
/// when it is not served, and as an invalid argument when it has no
/// vocabulary for the steps to read.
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
fn named_model(st: &State, model: &str, needs: &Needs<'_>) -> Result<(Arc<Served>, Arc<Loaded>), Failure> {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// What a call without served models answers for a model name, a list
    /// of steps and whether another model serves the subwords: nothing
    /// when no model is resolved, or the code, field and message of the
    /// refusal.
    fn unserved(model_name: &str, step_names: &[&str], other_model: bool) -> Option<(i32, u32, String)> {
        let request =
            BundleRequest { state: None, model_name, profile_name: "", required_bundles: &[], step_names, other_model };
        match resolve(request, CallScope::default()) {
            Ok(none) => {
                assert!(none.is_none(), "a model was resolved where none is served");
                None
            }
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

    /// Steps that run on a model are refused without a name, each step
    /// named, and with one that is not served.
    #[test]
    fn steps_that_run_on_a_model_are_refused_without_a_served_one() {
        let steps = ["turbo:subwords", "turbo:chunker", "turbo:sentence-vectors"];
        let unnamed = |steps: &str| {
            let message = format!(
                "pipeline runs {steps} on a model and names none; set model to a served model that provides them"
            );
            Some((TURBO_E_INVALID_ARGUMENT, MODEL_FIELD, message))
        };
        assert_eq!(unserved(" ", &steps, false), unnamed("turbo:subwords, turbo:sentence-vectors"));
        assert_eq!(unserved("", &steps, true), unnamed("turbo:sentence-vectors"));
        let not_found = (TURBO_E_BUNDLE_NOT_FOUND, 0, "no model tiny is served here".to_string());
        assert_eq!(unserved("tiny", &steps, false), Some(not_found));
    }

    /// A profile that requires a capability of its model and has no step
    /// that runs on one names the model too.
    #[test]
    fn a_required_bundle_is_refused_without_a_model() {
        let request = |required_bundles| BundleRequest {
            state: None,
            model_name: "",
            profile_name: "p",
            required_bundles,
            step_names: &["turbo-sentdetect:rules"],
            other_model: false,
        };
        let Err(why) = resolve(request(&["TASK_RERANK", "embed.sparse"]), CallScope::default()) else {
            panic!("a call without a model is resolved")
        };
        assert_eq!((why.code, why.field), (TURBO_E_INVALID_ARGUMENT, MODEL_FIELD));
        assert!(why.message.contains("profile 'p' requires bundle 'embed.sparse' of its model and names none"));
        assert!(resolve(request(&["TASK_RERANK"]), CallScope::default()).is_ok_and(|none| none.is_none()));
    }
}
