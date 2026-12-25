//! Health, readiness, draining, and shutdown transitions on [`State`].

use std::sync::Arc;
use std::sync::atomic::Ordering;

use tokio::sync::watch;

use super::{BoundVocabulary, MAX_LOADED_MODELS, Served, State, not_found};
use crate::api::{self, Failure, TURBO_E_INVALID_ARGUMENT};
use crate::config::ModelConfig;
use crate::results::over;

impl State {
    pub(super) fn notify_health(&self) {
        self.health_tx.send_modify(|v| *v = v.wrapping_add(1));
    }

    /// True when the server is not draining and every configured model is
    /// loaded and not down.
    pub(crate) fn is_ready(&self) -> bool {
        if self.draining.load(Ordering::Acquire) {
            return false;
        }
        self.models.read().unwrap_or_else(|e| e.into_inner()).iter().all(|m| m.is_up())
    }

    /// Records that the models given at start are loaded and the
    /// profiles checked: a config reload may run from here on.
    pub(crate) fn mark_started(&self) {
        self.started.store(true, Ordering::Release);
    }

    /// True once [`Self::mark_started`] has run.
    pub(crate) fn is_started(&self) -> bool {
        self.started.load(Ordering::Acquire)
    }

    /// Whether a load with no request user may record missing acceptable
    /// terms: `--accept-terms` covers the start's own loads only. A config
    /// reload (SIGHUP, `ReloadConfig`) runs after the start and is checked
    /// like `LoadBundle`, so it never writes an acceptance.
    pub(crate) fn startup_accept_terms(&self) -> bool {
        self.accept_terms && !self.is_started()
    }

    /// Where a load's licence check reads acceptances: the catalog's, else
    /// the zoo home's (catalog/gate.rs).
    pub(crate) fn licence_store(&self) -> crate::catalog::Store {
        crate::catalog::store(self.catalog.as_ref(), self.zoo_home.as_deref())
    }

    /// True when the server is draining.
    pub(crate) fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    /// True when `Server::stop` has been called.
    pub(crate) fn is_stopping(&self) -> bool {
        self.stopping.load(Ordering::Acquire)
    }

    /// Marks the server as draining and notifies health watchers.
    pub(crate) fn drain(&self) {
        if !self.draining.swap(true, Ordering::AcqRel) {
            self.notify_health();
        }
    }

    /// Marks the server as draining and stopping so active health watch
    /// streams emit their final `NOT_SERVING` frame and close cleanly.
    pub(crate) fn shutdown(&self) {
        self.draining.store(true, Ordering::Release);
        self.stopping.store(true, Ordering::Release);
        self.notify_health();
    }

    /// Subscribes to health state transitions.
    pub(crate) fn subscribe_health(&self) -> watch::Receiver<u64> {
        self.health_tx.subscribe()
    }

    pub(crate) fn add_with_vocabulary(
        &self,
        name: String,
        config: ModelConfig,
        vocabulary: BoundVocabulary,
    ) -> api::Result<Arc<Served>> {
        self.add_with_user_and_vocabulary(name, config, None, vocabulary)
    }

    pub(crate) fn add_with_user_and_vocabulary(
        &self,
        name: String,
        config: ModelConfig,
        load_user: Option<String>,
        vocabulary: BoundVocabulary,
    ) -> api::Result<Arc<Served>> {
        let mut models = self.models.write().unwrap_or_else(|e| e.into_inner());
        if models.iter().any(|m| m.name == name) {
            return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, 0, format!("a model named {name} is already served")));
        }
        if models.len() >= MAX_LOADED_MODELS {
            return Err(over("max_loaded_models", "served models", models.len() as u64 + 1));
        }
        let m = Served::new(name, config, load_user, vocabulary);
        models.push(m.clone());
        drop(models);
        self.notify_health();
        Ok(m)
    }

    /// Removes the caller's own registration under the write lock when it
    /// is still the entry the caller registered, so a concurrent unload
    /// and re-registration of the same name is never touched.
    pub(crate) fn remove_if(&self, expected: &Arc<Served>) -> api::Result<()> {
        let mut models = self.models.write().unwrap_or_else(|e| e.into_inner());
        let removed = models.iter().position(|m| Arc::ptr_eq(m, expected)).map(|i| models.remove(i)).is_some();
        drop(models);
        if removed {
            self.notify_health();
        }
        Ok(())
    }

    /// Stops serving a name. Sessions a request still holds finish: the
    /// load outlives its entry through the holders' Arcs, and is dropped
    /// with the last of them.
    pub(crate) fn remove(&self, name: &str) -> api::Result<()> {
        let mut models = self.models.write().unwrap_or_else(|e| e.into_inner());
        let i = models.iter().position(|m| m.name == name).ok_or_else(|| not_found(name))?;
        models.remove(i);
        drop(models);
        self.metrics.record_bundle_unload();
        self.notify_health();
        Ok(())
    }
}
