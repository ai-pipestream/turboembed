//! Which served `TASK_EMBED` bundle each step of a progressive call runs
//! on. A call that names a model runs every step on it. One that names
//! none runs its vectors on the server's default embedding model, its
//! head, sparse and boundary steps each on the first loaded bundle that
//! serves them, and its subwords on the vectors' bundle, or without
//! vectors on the one of those steps.

use std::sync::Arc;

use turbo::TURBO_TASK_EMBED;

use super::super::cache::CallScope;
use super::embed::EmbedContext;
use super::heads::{self, HeadStep};
use crate::api::{Failure, TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INVALID_ARGUMENT};
use crate::state::{Loaded, Served, State};

/// `AnalyzePipelineRequest.model`, the field a refusal of the model names.
const MODEL_FIELD: u32 = 7;

type Found = (Arc<Served>, Arc<Loaded>);

/// The bundle of each kind of step, none for a kind the call has no step
/// of.
#[derive(Clone, Default)]
pub(super) struct Bundles {
    /// The vectors, the subwords and the chunker's token budget.
    pub(super) text: Option<EmbedContext>,
    /// The head steps.
    pub(super) heads: Option<EmbedContext>,
    /// The learned sparse terms.
    pub(super) sparse: Option<EmbedContext>,
    /// The learned sentence boundaries of `turbo:sat`.
    pub(super) sat: Option<EmbedContext>,
    /// The concept vectors of `turbo:concepts`, which runs on aliases
    /// alone without them.
    pub(super) concepts: Option<EmbedContext>,
}

impl Bundles {
    /// The bundle of the sparse terms, when the call's subwords are of
    /// another one.
    pub(super) fn own_sparse(&self) -> Option<&EmbedContext> {
        let text = self.text.as_ref()?;
        self.sparse.as_ref().filter(|s| !Arc::ptr_eq(&s.loaded, &text.loaded))
    }

    /// The loaded bundles, the text's first.
    pub(super) fn loaded(&self) -> Vec<&Loaded> {
        [&self.text, &self.heads, &self.sparse, &self.sat, &self.concepts]
            .into_iter()
            .filter_map(|cx| cx.as_ref().map(|cx| &*cx.loaded))
            .collect()
    }
}

/// What a progressive call names for its bundles: the served models, the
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
struct Needs {
    who: String,
    vectors: bool,
    subwords: bool,
    sparse: bool,
    sat: bool,
    concepts: bool,
    heads: Vec<HeadStep>,
    /// Whether the call's profile requires a bundle with some head.
    any_head: bool,
    /// Whether a step stands for every head its bundle has.
    all_heads: bool,
    /// Whether the call's profile requires an embed bundle.
    embed: bool,
}

impl Needs {
    fn of(request: &BundleRequest<'_>) -> Needs {
        let (steps, required) = (request.step_names, request.required_bundles);
        let any = |is: fn(&str) -> bool| steps.iter().copied().any(is);
        Needs {
            who: super::who(request.profile_name),
            vectors: any(super::step_needs_vectors),
            subwords: !request.other_model && any(super::is_subwords_step),
            sparse: required.contains(&"embed.sparse") || any(super::step_needs_sparse),
            sat: any(super::block5::is_sat_step),
            concepts: any(super::concepts::is_concepts_step),
            heads: heads::needed(steps, required),
            any_head: required.contains(&heads::ANY_HEAD),
            all_heads: steps.contains(&heads::ALL_STEP),
            embed: required.contains(&"TASK_EMBED"),
        }
    }

    fn head(&self) -> bool {
        self.any_head || self.all_heads || !self.heads.is_empty()
    }

    /// Whether a step or the profile asks for an embed bundle. The concept
    /// step takes one and asks for none.
    fn bundle(&self) -> bool {
        self.vectors || self.subwords || self.sparse || self.sat || self.embed || self.head()
    }
}

/// The bundles a call's steps run on.
pub(super) fn resolve(request: BundleRequest<'_>, scope: CallScope) -> Result<Bundles, Failure> {
    let needs = Needs::of(&request);
    let BundleRequest { state, model_name, profile_name, other_model, .. } = request;
    let model = model_name.trim();
    let cx = |(served, loaded): Found| EmbedContext { served, loaded, scope: scope.clone() };
    if !needs.bundle() {
        if !needs.concepts {
            if !model.is_empty() && !other_model {
                let kind = if profile_name.is_empty() { "pipeline" } else { "profile" };
                refuse_unused_model(state, model, &needs.who, kind)?;
            }
            return Ok(Bundles::default());
        }
        let found = if model.is_empty() || other_model {
            state.and_then(State::default_embed)
        } else {
            let st = state.ok_or_else(|| crate::state::not_found(model))?;
            Some(named_model(st, model, &needs)?)
        };
        return Ok(Bundles { concepts: found.map(cx), ..Bundles::default() });
    }
    let st = state.ok_or_else(|| not_loaded(&needs.who, "TASK_EMBED"))?;
    if model.is_empty() {
        return served(st, &needs, cx);
    }
    let named = Some(cx(named_model(st, model, &needs)?));
    Ok(Bundles {
        text: named.clone(),
        heads: named.clone(),
        sparse: named.clone(),
        sat: named.clone(),
        concepts: named,
    })
}

/// The bundles of a call that names no model.
fn served(st: &State, needs: &Needs, cx: impl Fn(Found) -> EmbedContext) -> Result<Bundles, Failure> {
    let who = &needs.who;
    let all: Vec<Found> = st
        .listing()
        .into_iter()
        .filter_map(|m| m.loaded.get().cloned().filter(|l| l.task == TURBO_TASK_EMBED).map(|l| (m, l)))
        .collect();
    if all.is_empty() {
        return Err(not_loaded(who, "TASK_EMBED"));
    }
    let first = |fits: &dyn Fn(&Loaded) -> bool| all.iter().find(|(_, l)| fits(l)).cloned();
    let heads = match needs.head() {
        true => {
            let any = needs.any_head || (needs.all_heads && all.iter().any(|(_, l)| !l.head_steps.is_empty()));
            let models = all.iter().map(|(_, l)| Arc::clone(l)).collect();
            let chosen = heads::select(models, who, &needs.heads, any)?.remove(0);
            first(&|l| std::ptr::eq(l, &*chosen))
        }
        false => None,
    };
    let sparse = match needs.sparse {
        true => {
            let gives = |l: &Loaded| l.embed().is_ok_and(|e| e.mlm.is_some());
            Some(first(&gives).ok_or_else(|| not_loaded(who, "embed.sparse"))?)
        }
        false => None,
    };
    let sat = match needs.sat {
        true => Some(first(&|l| l.token_classifier).ok_or_else(|| no_boundaries(who))?),
        false => None,
    };
    let default = || st.default_embed().ok_or_else(|| no_default(who, &all));
    let text = match heads.as_ref().or(sparse.as_ref()).or(sat.as_ref()) {
        Some(found) if !needs.vectors => found.clone(),
        _ => default()?,
    };
    Ok(Bundles {
        text: Some(cx(text)),
        heads: heads.map(&cx),
        sparse: sparse.map(&cx),
        sat: sat.map(&cx),
        concepts: if needs.concepts { st.default_embed().map(&cx) } else { None },
    })
}

/// The refusal of a call that requires `bundle` when no served model
/// provides it.
fn not_loaded(who: &str, bundle: &str) -> Failure {
    Failure::new(TURBO_E_BUNDLE_NOT_FOUND, 0, format!("{who} requires bundle '{bundle}', which is not loaded"))
}

/// The refusal of a call of `turbo:sat` when no loaded bundle has a token
/// classifier.
fn no_boundaries(who: &str) -> Failure {
    let message = format!("{who} runs turbo:sat, which requires a bundle with a token classifier, and none is loaded");
    Failure::new(TURBO_E_BUNDLE_NOT_FOUND, MODEL_FIELD, message)
}

/// The refusal of a call that names no model and needs the default
/// embedding model, when none of the loaded bundles is one.
fn no_default(who: &str, loaded: &[Found]) -> Failure {
    let names: Vec<&str> = loaded.iter().map(|(m, _)| m.name.as_str()).collect();
    let message = format!(
        "{who} requires bundle 'TASK_EMBED', and no embedding model is served: each of {names:?} carries task heads, \
         a classifier, learned sparse terms or a token projection; load an embedding model, or name the model to \
         embed with"
    );
    Failure::new(TURBO_E_BUNDLE_NOT_FOUND, MODEL_FIELD, message)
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
fn named_model(st: &State, model: &str, needs: &Needs) -> Result<Found, Failure> {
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
                assert!(none.loaded().is_empty(), "a model was resolved where none is served");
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
}
