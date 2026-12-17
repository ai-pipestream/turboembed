//! Health, readiness, draining, and shutdown transitions on [`State`].

use std::sync::atomic::Ordering;

use tokio::sync::watch;

use super::{State, gliner};

impl State {
    pub(super) fn notify_health(&self) {
        self.health_tx.send_modify(|v| *v = v.wrapping_add(1));
    }

    /// True when the server is not draining and every configured model is loaded.
    pub(crate) fn is_ready(&self) -> bool {
        if self.draining.load(Ordering::Acquire) {
            return false;
        }
        self.models.read().unwrap_or_else(|e| e.into_inner()).iter().all(|m| gliner::is_loaded(m))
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
}
