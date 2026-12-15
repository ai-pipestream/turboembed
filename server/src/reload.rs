//! Reading the `--config` file again while serving (docs/grpc.md,
//! Reloading the config file): on SIGHUP and on the admin `ReloadConfig`
//! call. The file is the truth for the models it lists, and only for
//! those: a model it adds is loaded, one whose settings or resolved
//! bundle directory changed is replaced, and one it no longer lists stops
//! serving. Every new load is made and warmed off the list while the old
//! loads serve, the file's profiles are checked against the models the
//! reload would serve, and then the list changes in one write
//! (`state/swap.rs`). Any refusal or failed load changes nothing.

// The light build reaches only part of this module: the refusal half the
// analysis call's full-only reload path reads stays unseen there.
#![cfg_attr(not(feature = "full"), allow(dead_code))]

use std::path::PathBuf;
use std::sync::{Arc, Mutex, Weak};

use crate::api::{self, Failure, TURBO_E_INTERNAL, TURBO_E_INVALID_ARGUMENT, TURBO_E_INVALID_STATE};
use crate::catalog::Catalog;
use crate::config::{BatchingConfig, ModelById, ModelConfig, Reload, file};
use crate::state::swap::{Plan, Staged};
use crate::state::{LoadError, Served, State};

mod diff;
#[cfg(test)]
mod tests;

/// The server's config file and the models a reload last applied from it.
pub(crate) struct Reloader {
    source: Reload,
    /// Where a model named by id is fetched from (catalog-http only).
    #[cfg_attr(not(feature = "catalog-http"), allow(dead_code))]
    catalog: Option<Catalog>,
    /// Startup user from `--catalog-user` for models named by id (catalog-http only).
    #[cfg_attr(not(feature = "catalog-http"), allow(dead_code))]
    catalog_user: Option<String>,
    /// Held through each reload, so one runs at a time.
    applied: Mutex<Vec<Entry>>,
}

/// One of the file's models as the last reload (or the start) applied it.
#[derive(Clone, Debug)]
struct Entry {
    name: String,
    settings: Settings,
    /// The registration that serves it; another one under the name is not
    /// the file's.
    served: Weak<Served>,
}

/// What decides whether one of the file's models changed.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Settings {
    /// As the file gives it: a model named by id has the id as its bundle.
    config: ModelConfig,
    id: Option<String>,
    /// The batching settings its load takes, from whichever entry.
    batching: Option<BatchingConfig>,
    /// The directory its bundle path resolves to, links followed, so a
    /// link pointed at a new bundle is a change; None for a model named by
    /// id or a path that does not resolve.
    resolved: Option<PathBuf>,
}

impl Settings {
    fn of(config: &ModelConfig, by_id: &[ModelById], all: &[BatchingConfig]) -> Settings {
        let name = config.name().unwrap_or_default();
        let id = by_id.iter().find(|m| m.name == name).map(|m| m.id.clone());
        // The entry it came from is not a setting of the load.
        let batching = BatchingConfig::for_model(all, name).map(|b| BatchingConfig { model: None, ..b.clone() });
        let resolved = if id.is_none() { std::fs::canonicalize(&config.bundle).ok() } else { None };
        Settings { config: config.clone(), id, batching, resolved }
    }
}

/// What one reload changed, by served name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Reloaded {
    /// Models the file lists that were not served, now serving.
    pub added: Vec<String>,
    /// Models whose settings or bundle directory changed, now serving a
    /// new load.
    pub replaced: Vec<String>,
    /// Models the file no longer lists, no longer served.
    pub removed: Vec<String>,
    /// Models the file lists as they were.
    pub unchanged: Vec<String>,
    /// The configured profiles served after the reload (none in the
    /// kserve-lite build).
    pub profiles: Vec<String>,
}

impl std::fmt::Display for Reloaded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let list = |v: &[String]| if v.is_empty() { "none".to_owned() } else { v.join(", ") };
        write!(
            f,
            "added {}; replaced {}; removed {}; unchanged {}",
            list(&self.added),
            list(&self.replaced),
            list(&self.removed),
            list(&self.unchanged)
        )
    }
}

/// Why a reload changed nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// A new load or its warming pass failed.
    Load(LoadError),
    /// The file, or the server's state, refused it.
    Refused(Failure),
}

impl Refusal {
    /// The refusal as a gRPC status with its `turbo-code`.
    pub(crate) fn to_status(&self) -> tonic::Status {
        match self {
            Refusal::Load(e) => e.to_status(),
            Refusal::Refused(f) => crate::status::to_status(f, &[]),
        }
    }

    /// The refusal as one failure, its message naming the model and call
    /// of a failed load.
    pub(crate) fn failure(&self) -> Failure {
        match self {
            Refusal::Load(e) => Failure::new(e.failure.code, e.failure.field, e.to_string()),
            Refusal::Refused(f) => f.clone(),
        }
    }
}

/// Why a reload that would leave no model is refused.
const EMPTY: &str = "the file would leave the server with no model; start it with --admin or --zoo to allow that";

fn refused(code: i32, message: impl Into<String>) -> Refusal {
    Refusal::Refused(Failure::new(code, 0, message))
}

impl Reloader {
    /// The reloader of `source`, whose models `listing` serves as the start
    /// gave them.
    pub(crate) fn new(
        source: Reload,
        catalog: Option<Catalog>,
        catalog_user: Option<String>,
        listing: &[Arc<Served>],
    ) -> Reloader {
        // The start joined these already, so they join again.
        let all = source.batching(&source.start.batching).unwrap_or_default();
        let applied = source
            .start
            .models
            .iter()
            .filter_map(|config| {
                let name = config.name()?.to_owned();
                let served = listing.iter().find(|m| m.name == name).map(Arc::downgrade).unwrap_or_default();
                Some(Entry { settings: Settings::of(config, &source.start.by_id, &all), name, served })
            })
            .collect();
        Reloader { source, catalog, catalog_user, applied: Mutex::new(applied) }
    }

    /// Reads the file again and serves what it lists, or changes nothing
    /// and says why. Blocks for the loads: call it off the async runtime.
    pub(crate) fn reload(&self, state: &State) -> Result<Reloaded, Refusal> {
        let mut applied = self.applied.lock().unwrap_or_else(|e| e.into_inner());
        if !state.is_started() {
            let msg = "the server is still loading the models it started with; reload once it is ready";
            return Err(refused(TURBO_E_INVALID_STATE, msg));
        }
        let bad = |m: String| refused(TURBO_E_INVALID_ARGUMENT, m);
        let file = file::load(&self.source.path, self.source.limit).map_err(bad)?;
        let all = self.source.batching(&file.batching).map_err(bad)?;
        let mut wanted = Vec::with_capacity(file.models.len());
        for config in &file.models {
            let name =
                config.name().ok_or_else(|| bad(format!("bundle {}: the path names no bundle", config.bundle)))?;
            wanted.push((name.to_owned(), Settings::of(config, &file.by_id, &all)));
        }
        let listing = state.listing();
        let decided = diff::decide(&applied, &listing, wanted).map_err(bad)?;
        // What the count alone refuses is refused before anything loads.
        let adds = decided.models.iter().filter(|w| matches!(w.change, diff::Change::Add)).count();
        let after = listing.len() - decided.removed.len() + adds;
        crate::state::swap::within_cap(after).map_err(Refusal::Refused)?;
        if after == 0 && !self.source.empty_ok {
            return Err(refused(TURBO_E_INVALID_ARGUMENT, EMPTY));
        }
        let mut plan = Plan { remove: decided.removed.clone(), ..Plan::default() };
        let mut out =
            Reloaded { removed: decided.removed.iter().map(|m| m.name.clone()).collect(), ..Reloaded::default() };
        let mut serving = Vec::with_capacity(decided.models.len());
        for w in &decided.models {
            let old = match &w.change {
                diff::Change::Keep(m) => {
                    out.unchanged.push(w.name.clone());
                    serving.push(Arc::clone(m));
                    continue;
                }
                diff::Change::Add => None,
                diff::Change::Replace(m) => Some(m),
            };
            if state.is_draining() {
                return Err(refused(TURBO_E_INVALID_STATE, crate::state::swap::STOPPING));
            }
            let m = self.load(state, w, old)?;
            serving.push(Arc::clone(&m));
            match old {
                Some(old) => {
                    out.replaced.push(w.name.clone());
                    plan.replace.push((Arc::clone(old), m));
                }
                None => {
                    out.added.push(w.name.clone());
                    plan.add.push(m);
                }
            }
        }
        let next = state.planned(&plan).map_err(Refusal::Refused)?;
        if next.is_empty() && !self.source.empty_ok {
            return Err(refused(TURBO_E_INVALID_ARGUMENT, EMPTY));
        }
        #[cfg(feature = "full")]
        let (_one, checked) = {
            let one = state.profiles.serial();
            let checked = state.profiles.prepare(&state.staged_view(next.clone()), &file.profiles).map_err(bad)?;
            (one, checked)
        };
        state.apply(&plan, &next, all).map_err(Refusal::Refused)?;
        #[cfg(feature = "full")]
        {
            out.profiles = state.profiles.install(checked);
        }
        *applied = decided
            .models
            .into_iter()
            .zip(serving)
            .map(|(w, m)| Entry { name: w.name, settings: w.settings, served: Arc::downgrade(&m) })
            .collect();
        Ok(out)
    }

    /// `w`'s new load, made off the list and warmed. A replacement keeps
    /// the series of the load it replaces.
    fn load(&self, state: &State, w: &diff::Wanted, old: Option<&Arc<Served>>) -> Result<Arc<Served>, Refusal> {
        let mut config = w.settings.config.clone();
        if let Some(id) = &w.settings.id {
            self.resolve(&mut config, &w.name, id)?;
        }
        let series = old.and_then(|o| o.loaded.get()).map(|l| Arc::clone(&l.series));
        let m = Served::staged(w.name.clone(), config, Staged { batching: w.settings.batching.clone(), series });
        state.load_one(&m).map_err(Refusal::Load)?;
        crate::state::warm::warm(&m).map_err(Refusal::Load)?;
        Ok(m)
    }

    /// Fills in the bundle of a model the file names by id, as the start
    /// does (catalog::by_id): from the cache, else fetched and sealed.
    /// `--accept-terms` covers the start only, so a reload resolves as if
    /// it were off, as its load gate (State::startup_accept_terms) does.
    #[cfg(feature = "catalog-http")]
    fn resolve(&self, config: &mut ModelConfig, name: &str, id: &str) -> Result<(), Refusal> {
        let by_id = [ModelById { name: name.to_owned(), id: id.to_owned() }];
        let models = std::slice::from_mut(config);
        crate::catalog::by_id::resolve_at_start(
            self.catalog.clone(),
            models,
            &by_id,
            self.catalog_user.as_deref(),
            false,
        )
        .map_err(|m| refused(TURBO_E_INVALID_STATE, m))
    }

    #[cfg(not(feature = "catalog-http"))]
    fn resolve(&self, _: &mut ModelConfig, name: &str, _: &str) -> Result<(), Refusal> {
        let msg = format!(
            "model {name}: this turbo-kserve was built without the catalog-http feature, so it cannot fetch a model named by id"
        );
        Err(refused(crate::api::TURBO_E_UNSUPPORTED, msg))
    }
}

impl State {
    /// This state reading `reload`'s file again on a reload, the models
    /// it lists now being the ones the start gave.
    pub(crate) fn with_reload(mut self, reload: Option<Reload>, catalog: Option<Catalog>) -> Self {
        let catalog_user = self.catalog_user.clone();
        self.reloader = reload.map(|r| Reloader::new(r, catalog, catalog_user, &self.listing()));
        self
    }
}

/// One reload of `state`'s config file on a blocking thread.
pub(crate) async fn run(state: Arc<State>) -> Result<Reloaded, Refusal> {
    tokio::task::spawn_blocking(move || match &state.reloader {
        Some(r) => r.reload(&state),
        None => Err(refused(
            TURBO_E_INVALID_STATE,
            "the server was started without --config, so there is no file to reload",
        )),
    })
    .await
    .map_err(|e| refused(TURBO_E_INTERNAL, format!("the reload's task failed: {e}")))?
}

impl crate::Server {
    /// Reads the `--config` file again and serves what it lists, as SIGHUP
    /// and the `ReloadConfig` call do (docs/grpc.md, Reloading the config
    /// file). A refusal names its turbo code and changed nothing.
    pub async fn reload_config(&self) -> api::Result<Reloaded> {
        run(self.state.clone()).await.map_err(|r| r.failure())
    }
}
