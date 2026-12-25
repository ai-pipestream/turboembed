//! A session for the server's own pass on a model (`state/down.rs`): one
//! session by its index, from the call that has it straight to the pass,
//! ahead of both lanes, and counted in no series. The pass is short, and
//! what it finds is what the calls behind it would get.

use std::sync::mpsc;

use super::{PoolInner, SessionPool};

/// The own pass that waits for a session: which one, and where it is told
/// that it has it.
pub(super) struct Waiting {
    index: usize,
    has_it: mpsc::Sender<()>,
}

/// A session the server's own pass has, given back when dropped.
pub(crate) struct Own<'a> {
    pool: &'a SessionPool,
    index: usize,
}

impl PoolInner {
    /// Hands session `index`, just given back, to the own pass that waits
    /// for it. False when none does.
    pub(super) fn hand_to_own_pass(&mut self, index: usize) -> bool {
        self.own.take_if(|own| own.index == index).is_some_and(|own| own.has_it.send(()).is_ok())
    }
}

impl SessionPool {
    /// Session `index`, once the call that has it is done with it. One
    /// thread at a time may ask.
    pub(crate) fn own(&self, index: usize) -> Own<'_> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = g.idle.iter().position(|&idle| idle == index) {
            g.idle.remove(at);
        } else {
            let (has_it, told) = mpsc::channel();
            g.own = Some(Waiting { index, has_it });
            drop(g);
            told.recv().expect("one own pass at a time asks for a session");
        }
        Own { pool: self, index }
    }

    /// Whether an own pass waits for a session now.
    #[cfg(test)]
    pub(crate) fn own_waits(&self) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).own.is_some()
    }
}

impl Drop for Own<'_> {
    fn drop(&mut self) {
        self.pool.release(self.index);
    }
}

#[cfg(test)]
#[path = "own_tests.rs"]
mod tests;
