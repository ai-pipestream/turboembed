//! A config reload's swap (docs/grpc.md, Reloading the config
//! file): the registrations it loaded off the list go in, and the ones
//! they replace or the file dropped come out, in one write of the list.
//! A request that took a load before the write keeps it through its Arc
//! and finishes on it, and the load and its sessions are dropped with the
//! last such holder. Nothing is ever listed unloaded, so a swap makes no
//! model unready, and a load that takes the place of one that is down
//! (`down.rs`) is up.

use std::sync::Arc;
#[cfg(feature = "full")]
use std::sync::RwLock;

use super::{MAX_LOADED_MODELS, Served, State};
use crate::api::{self, Failure, TURBO_E_INVALID_STATE};
use crate::config::{BatchingConfig, ModelConfig};
use crate::metrics::ModelMetrics;
use crate::results::over;

/// Why a reload that would land while the server stops changes nothing.
pub(crate) const STOPPING: &str = "the server is stopping; the reload changed nothing";

/// What a reload settled for a registration before it loads it.
#[derive(Default)]
pub(crate) struct Staged {
    /// The batching settings the load takes, in place of the server's.
    pub(crate) batching: Option<BatchingConfig>,
    /// The series of the load this one replaces, which it keeps.
    pub(crate) series: Option<Arc<ModelMetrics>>,
}

/// The changes one reload makes to the served list.
#[derive(Default)]
pub(crate) struct Plan {
    /// Each listed registration, and the loaded one that takes its place.
    pub(crate) replace: Vec<(Arc<Served>, Arc<Served>)>,
    /// Loaded registrations listed after the rest, in this order.
    pub(crate) add: Vec<Arc<Served>>,
    /// Listed registrations that stop serving.
    pub(crate) remove: Vec<Arc<Served>>,
}

impl Served {
    /// A registration a reload loads off the list, as `staged` settles it.
    pub(crate) fn staged(name: String, config: ModelConfig, staged: Staged) -> Arc<Served> {
        let mut m = Served::new(name, config, None, Default::default());
        Arc::get_mut(&mut m).expect("a new registration has no other holder").staged = Some(staged);
        m
    }
}

/// `models` as `plan` leaves them: a replaced or removed registration is
/// found by identity, and an added one must not share a listed name. A
/// replaced registration that is gone, or an added name that is listed,
/// means a LoadBundle or UnloadBundle call moved the list since the plan
/// was made.
fn planned(models: &[Arc<Served>], plan: &Plan) -> api::Result<Vec<Arc<Served>>> {
    let moved = |name: &str| {
        let msg = format!("model {name} was loaded or unloaded by another call while the reload loaded; reload again");
        Failure::new(TURBO_E_INVALID_STATE, 0, msg)
    };
    let mut next = models.to_vec();
    for (old, new) in &plan.replace {
        let at = next.iter().position(|m| Arc::ptr_eq(m, old)).ok_or_else(|| moved(&old.name))?;
        next[at] = Arc::clone(new);
    }
    next.retain(|m| !plan.remove.iter().any(|gone| Arc::ptr_eq(m, gone)));
    for add in &plan.add {
        if next.iter().any(|m| m.name == add.name) {
            return Err(moved(&add.name));
        }
        next.push(Arc::clone(add));
    }
    within_cap(next.len())?;
    Ok(next)
}

/// Refuses a served list of `count` models over the cap, so a reload can
/// refuse a file by its count before it loads anything.
pub(crate) fn within_cap(count: usize) -> api::Result<()> {
    if count > MAX_LOADED_MODELS {
        return Err(over("max_loaded_models", "served models", count as u64));
    }
    Ok(())
}

impl State {
    /// The served list as `plan` would leave it now.
    pub(crate) fn planned(&self, plan: &Plan) -> api::Result<Vec<Arc<Served>>> {
        planned(&self.listing(), plan)
    }

    /// Applies `plan` in one write of the list, and makes `batching` the
    /// settings later loads read. `expect` is the list [`Self::planned`]
    /// gave when the reload checked it (its profiles were checked against
    /// it): if any call moved the list since, or the server began to stop,
    /// this is refused and changes nothing.
    pub(crate) fn apply(&self, plan: &Plan, expect: &[Arc<Served>], batching: Vec<BatchingConfig>) -> api::Result<()> {
        let mut models = self.models.write().unwrap_or_else(|e| e.into_inner());
        if self.is_draining() {
            return Err(Failure::new(TURBO_E_INVALID_STATE, 0, STOPPING));
        }
        let next = planned(&models, plan)?;
        if next.len() != expect.len() || next.iter().zip(expect).any(|(a, b)| !Arc::ptr_eq(a, b)) {
            let msg =
                "the served models changed while the reload loaded (a LoadBundle or UnloadBundle call); reload again";
            return Err(Failure::new(TURBO_E_INVALID_STATE, 0, msg));
        }
        let unloaded = models.iter().filter(|m| !next.iter().any(|n| Arc::ptr_eq(m, n))).count();
        *models = next;
        drop(models);
        *self.batching.write().unwrap_or_else(|e| e.into_inner()) = batching;
        for _ in 0..unloaded {
            self.metrics.record_bundle_unload();
        }
        self.notify_health();
        Ok(())
    }

    /// A state listing `models` that shares what a profile check reads
    /// (the named policies, the resolvers, the metrics), so a reload checks
    /// the file's profiles against the models it would serve before it
    /// serves them. Nothing loads through it: its runtime and contexts are
    /// empty.
    #[cfg(feature = "full")]
    pub(crate) fn staged_view(&self, models: Vec<Arc<Served>>) -> State {
        let mut view = State::new(Vec::new(), Vec::new());
        view.models = RwLock::new(models);
        view.stream = Arc::clone(&self.stream);
        view.metrics = Arc::clone(&self.metrics);
        view.pii_policies = self.pii_policies.clone();
        view.pii_resolver = Arc::clone(&self.pii_resolver);
        view.exchange_rates = self.exchange_rates.clone();
        view.vocabulary_resolver = Arc::clone(&self.vocabulary_resolver);
        view.concept_schemes = Arc::clone(&self.concept_schemes);
        view.batching = RwLock::new(self.batching.read().unwrap_or_else(|e| e.into_inner()).clone());
        view.tracer = self.tracer.clone();
        view.methods = self.methods.clone();
        view
    }
}

#[cfg(test)]
#[path = "swap_tests.rs"]
mod tests;
