//! Operator-defined analysis profiles (issue #3523): the `profiles` of
//! the `--config` file, served by `AnalyzeDocumentProgressive` by name
//! beside the built-in ones (`profiles.rs`).
//!
//! A configured profile is checked as an explicit step list is checked
//! per request, once, against the loaded models: when the server loads
//! them, and again for each profile a reload brings. Until the first
//! check a request for one is refused `TURBO_E_INVALID_STATE`; a check
//! that fails refuses the load or the reload, and a refused reload keeps
//! every profile it would have replaced. A profile's definition never
//! changes within a version: a reload that changes one and keeps its
//! version is refused.

use std::any::TypeId;
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use turbo_analysis::{Document, View};

use super::config;
use super::steps::{StepOptions, compile_analyzer_with_state, is_conversion_step};
use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT, TURBO_E_INVALID_STATE};
use crate::config::{ModelSlot, ProfileConfig};
use crate::pii_policy::Redaction;
use crate::proto::result::{
    AnalyzePipelineRequest, MoneyConversion, OpenRelationLabel, OpenRelationSchema, OpenSpanSchema, PipelineQuery,
    ProfileCapabilities,
};
use crate::state::State;

/// `AnalyzePipelineRequest` fields a profile's fixed settings answer for.
const MODEL_FIELD: u32 = 7;
const PII_REDACTION_FIELD: u32 = 12;
const RELATION_MODEL_FIELD: u32 = 16;
const QUERY_FIELD: u32 = 20;

/// A configured profile that passed its check, and the layers its
/// checked pipeline writes.
#[derive(Debug)]
pub(crate) struct ServedProfile {
    pub(crate) config: ProfileConfig,
    pub(crate) layers: Vec<String>,
}

impl ServedProfile {
    pub(crate) fn steps(&self) -> Vec<&str> {
        self.config.steps.iter().map(|s| s.step.as_str()).collect()
    }

    pub(crate) fn required_bundles(&self) -> Vec<&str> {
        self.config.required_bundles.iter().map(String::as_str).collect()
    }
}

#[derive(Default)]
struct Inner {
    /// Given at start and not checked yet.
    pending: Vec<ProfileConfig>,
    served: Vec<Arc<ServedProfile>>,
}

/// The server's configured profiles.
#[derive(Default)]
pub(crate) struct Profiles {
    inner: RwLock<Inner>,
    /// Held through each reload, so a config reload's check and its
    /// commit see no other reload between them.
    serial: Mutex<()>,
}

/// Profiles that passed their check, ready to serve.
pub(crate) struct Checked {
    configs: Vec<ProfileConfig>,
    served: Vec<Arc<ServedProfile>>,
}

impl Profiles {
    fn read(&self) -> std::sync::RwLockReadGuard<'_, Inner> {
        self.inner.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Inner> {
        self.inner.write().unwrap_or_else(|e| e.into_inner())
    }

    /// Holds off every other reload until the guard drops.
    pub(crate) fn serial(&self) -> MutexGuard<'_, ()> {
        self.serial.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Holds `configs` until the first check.
    pub(crate) fn set_pending(&self, configs: Vec<ProfileConfig>) {
        self.write().pending = configs;
    }

    /// Checks the profiles given at start against the loaded models and
    /// serves them; a refusal leaves them unserved.
    pub(crate) fn check_pending(&self, state: &State) -> Result<(), String> {
        self.check_pending_with(state, || {})
    }

    /// [`Self::check_pending`], running `between` after the check and
    /// before the commit, where a reload can land.
    fn check_pending_with(&self, state: &State, between: impl FnOnce()) -> Result<(), String> {
        let pending = self.read().pending.clone();
        if pending.is_empty() {
            return Ok(());
        }
        let served = check_all(state, &pending)?;
        between();
        let mut inner = self.write();
        // A reload that landed during the check served what it was given
        // and cleared the pending list: the older start-up list must not
        // overwrite it.
        if inner.pending == pending {
            inner.pending.clear();
            inner.served = served;
        }
        Ok(())
    }

    /// Replaces the served profiles with `configs` when every one passes
    /// its check and none changes a served profile's definition under
    /// the same version; otherwise refuses and changes nothing.
    pub(crate) fn reload(&self, state: &State, configs: &[ProfileConfig]) -> Result<(), String> {
        let _one = self.serial();
        let checked = self.prepare(state, configs)?;
        let mut inner = self.write();
        // A start-up check may have landed during this one.
        pinned_versions(&inner.served, configs)?;
        inner.pending.clear();
        inner.served = checked.served;
        Ok(())
    }

    /// Checks `configs` against the models `state` lists, as a reload
    /// does, without serving them: [`Self::install`] serves them. The
    /// caller holds [`Self::serial`] from here to the install.
    pub(crate) fn prepare(&self, state: &State, configs: &[ProfileConfig]) -> Result<Checked, String> {
        crate::config::check_profiles(configs)?;
        // Before the check, so a refused definition opens no model.
        pinned_versions(&self.read().served, configs)?;
        Ok(Checked { configs: configs.to_vec(), served: check_all(state, configs)? })
    }

    /// Serves profiles [`Self::prepare`] checked, under the same
    /// [`Self::serial`] guard, and answers their names.
    pub(crate) fn install(&self, checked: Checked) -> Vec<String> {
        let mut inner = self.write();
        inner.pending.clear();
        inner.served = checked.served;
        checked.configs.into_iter().map(|p| p.name).collect()
    }

    /// The served profile of `name`; a profile given at start and not yet
    /// checked is refused `TURBO_E_INVALID_STATE`.
    pub(crate) fn find(&self, name: &str) -> Result<Option<Arc<ServedProfile>>, Failure> {
        let inner = self.read();
        if inner.pending.iter().any(|p| p.name == name) {
            let msg = format!("profile '{name}' is not checked yet: the server is still loading its models");
            return Err(Failure::new(TURBO_E_INVALID_STATE, 0, msg));
        }
        Ok(inner.served.iter().find(|p| p.config.name == name).cloned())
    }

    /// The served profiles' names, in file order.
    pub(crate) fn names(&self) -> Vec<String> {
        self.read().served.iter().map(|p| p.config.name.clone()).collect()
    }

    /// The served profiles as `Capabilities` lists them, after the
    /// built-in ones.
    pub(crate) fn capabilities(&self) -> Vec<ProfileCapabilities> {
        self.read()
            .served
            .iter()
            .map(|p| ProfileCapabilities {
                name: p.config.name.clone(),
                version: p.config.version.clone(),
                steps: p.config.steps.iter().map(|s| s.step.clone()).collect(),
                layers: p.layers.clone(),
                required_bundles: p.config.required_bundles.clone(),
            })
            .collect()
    }
}

/// Refuses a definition that changed under a served version.
fn pinned_versions(served: &[Arc<ServedProfile>], configs: &[ProfileConfig]) -> Result<(), String> {
    for (at, p) in configs.iter().enumerate() {
        let same = served.iter().find(|s| s.config.name == p.name && s.config.version == p.version);
        if same.is_some_and(|s| s.config != *p) {
            return Err(format!(
                "profiles[{at}] `{}`: the definition changed under version `{}`; a changed profile needs a new version",
                p.name, p.version
            ));
        }
    }
    Ok(())
}

fn check_all(state: &State, configs: &[ProfileConfig]) -> Result<Vec<Arc<ServedProfile>>, String> {
    configs.iter().enumerate().map(|(at, p)| check(state, at, p).map(Arc::new)).collect()
}

/// Builds `p`'s pipeline over the loaded models as a request for it
/// would, with stand-in labels for the steps whose labels only a request
/// gives, and reads off the layers it writes.
fn check(state: &State, at: usize, p: &ProfileConfig) -> Result<ServedProfile, String> {
    let fail = |m: &str| format!("profiles[{at}] `{}`: {m}", p.name);
    let steps: Vec<&str> = p.steps.iter().map(|s| s.step.as_str()).collect();
    let required: Vec<&str> = p.required_bundles.iter().map(String::as_str).collect();
    let canonical: Vec<_> = steps.iter().map(|s| turbo_analysis::ids::canonical_layer_name(s)).collect();
    let has = |id: &str| canonical.iter().any(|s| s == id);
    let open_span = if has("turbo:gliner") {
        let labels = OpenSpanSchema { labels: vec!["entity".into()], ..Default::default() };
        config::open_span(Some(&labels)).map_err(|f| fail(&f.message))?
    } else {
        None
    };
    let relations = if has("turbo:zero-shot-relations") {
        let label = OpenRelationLabel { name: "related".into(), ..Default::default() };
        config::relations(Some(&OpenRelationSchema { labels: vec![label], ..Default::default() }))
            .map_err(|f| fail(&f.message))?
    } else {
        None
    };
    let redaction = p.policy().map(|id| named_policy(state, id)).transpose().map_err(|f| fail(&f.message))?;
    // A stand-in query, with the models the profile fixes, for the query steps.
    let query = ["turbo:question", "turbo:rerank", "turbo:extractive-qa"].into_iter().any(has).then(|| PipelineQuery {
        text: "query".into(),
        rerank_model: p.model(ModelSlot::Rerank).unwrap_or("").into(),
        qa_model: p.model(ModelSlot::Qa).unwrap_or("").into(),
    });
    // A stand-in currency, for the step whose currency only a request gives.
    let conversion = canonical
        .iter()
        .any(|s| is_conversion_step(s))
        .then(|| MoneyConversion { target_currency: "EUR".into(), ..Default::default() });
    let options = StepOptions {
        conversion: conversion.as_ref(),
        redaction: redaction.as_ref(),
        query: query.as_ref(),
        open_span,
        relations,
        relation_model: p.model(ModelSlot::Relation).unwrap_or(""),
        ..StepOptions::default()
    };
    let model = p.model(ModelSlot::Model).unwrap_or("");
    let analyzer =
        compile_analyzer_with_state(&Document::new(""), &steps, Some(state), model, &p.name, &required, options)
            .map_err(|f| fail(&f.message))?;
    let mut layers: Vec<String> = Vec::new();
    for key in analyzer.writes() {
        let name = key.layer.to_string();
        if key.ty != TypeId::of::<View>() && !layers.contains(&name) {
            layers.push(name);
        }
    }
    Ok(ServedProfile { config: p.clone(), layers })
}

/// The redaction of the `--pii-policy` named `id`.
fn named_policy(state: &State, id: &str) -> Result<Redaction, Failure> {
    let policy = state.pii_policies.get(id).ok_or_else(|| {
        Failure::new(TURBO_E_INVALID_ARGUMENT, 0, format!("turbo-pii:redact policy `{id}` is not a --pii-policy id"))
    })?;
    Ok(Redaction { policy: Arc::clone(policy), dry_run: false })
}

/// What a request for a configured profile runs with: the models the
/// profile fixes, or the request's where it fixes none, and the policy
/// it fixes.
pub(crate) struct Pinned<'a> {
    pub(crate) model: &'a str,
    pub(crate) relation_model: &'a str,
    pub(crate) redaction: Option<Redaction>,
    /// The request's query with the rerank and QA models the profile
    /// fixes; None when it fixes neither.
    pub(crate) query: Option<PipelineQuery>,
}

/// The profile's fixed settings against the request's: a request may
/// leave a fixed field empty or name the same model, and gives no
/// `pii_redaction` where the profile fixes the policy.
pub(crate) fn pin<'a>(
    state: &State,
    p: &'a ServedProfile,
    req: &'a AnalyzePipelineRequest,
) -> Result<Pinned<'a>, Failure> {
    let who = &p.config.name;
    let slot = |fixed: Option<&'a str>, asked: &'a str, field: u32, name: &str| match fixed {
        None => Ok(asked),
        Some(m) if asked.trim().is_empty() || asked.trim() == m => Ok(m),
        Some(m) => Err(Failure::new(
            TURBO_E_INVALID_ARGUMENT,
            field,
            format!("profile '{who}' runs on model '{m}'; leave {name} empty or name '{m}'"),
        )),
    };
    let model = slot(p.config.model(ModelSlot::Model), &req.model, MODEL_FIELD, "model")?;
    let relation_model =
        slot(p.config.model(ModelSlot::Relation), &req.relation_model, RELATION_MODEL_FIELD, "relation_model")?;
    let asked = req.query.as_ref();
    let rerank = p.config.model(ModelSlot::Rerank);
    let qa = p.config.model(ModelSlot::Qa);
    let query = match rerank.is_some() || qa.is_some() {
        false => None,
        true => {
            let mut q = asked.cloned().unwrap_or_default();
            q.rerank_model =
                slot(rerank, asked.map_or("", |q| &q.rerank_model), QUERY_FIELD, "query.rerank_model")?.into();
            q.qa_model = slot(qa, asked.map_or("", |q| &q.qa_model), QUERY_FIELD, "query.qa_model")?.into();
            Some(q)
        }
    };
    let redaction = match p.config.policy() {
        None => None,
        Some(id) if req.pii_redaction.is_some() => {
            let msg = format!("profile '{who}' fixes the turbo-pii:redact policy '{id}'; leave pii_redaction unset");
            return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, PII_REDACTION_FIELD, msg));
        }
        Some(id) => Some(named_policy(state, id)?),
    };
    Ok(Pinned { model, relation_model, redaction, query })
}

#[cfg(test)]
#[path = "configured_tests.rs"]
mod tests;
