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
