//! Which loaded models cannot run now, for the health answers.
//!
//! A forward pass that fails is its own call's error. The next call gets a
//! session that works, so a failed pass changes no health answer. Whether
//! the next pass would work is what it leaves open, and no call may come to
//! show it: a balancer told `NOT_SERVING` sends none. So the server asks
//! itself. In rounds, [`EVERY`] apart, it makes one short pass on each
//! session of every model whose last pass failed, or whose session a call
//! gave back without any pass. A model that fails it is down, is asked again
//! in later rounds, and is up again once every session passes. No call is
//! refused because its model is down: it runs, or fails with the device's own
//! error.
//!
//! A call that gets to no pass may have been refused for its inputs, or have
//! run out of time. The device may as well have failed as it took the inputs.
//! Nothing here tells these apart: one short pass answers for all.
//!
//! A pass on a device that does not answer holds the device until it gives
//! up, 10 s and more on a Hailo, and other models may share it. So a model
//! that took long to fail is left alone for [`REST`] times as long, or until
//! a call to it succeeds and the calls after that one do too.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError, Weak};
use std::time::{Duration, Instant};

use super::{Served, State, gliner, warm};

/// The time from one round of the server's own passes to the next.
pub(crate) const EVERY: Duration = Duration::from_secs(5);

/// How long a model that is down is left alone, in times of what its last
/// own pass took.
const REST: u32 = 4;

/// What the server's own passes found of one model.
#[derive(Default)]
pub(crate) struct Standing {
    down: AtomicBool,
    /// Until when the model is left alone, after an own pass that failed.
    /// Held through the pass: a round passes by a model that is still being
    /// asked.
    rest: Mutex<Option<Instant>>,
}

impl Standing {
    /// `None` while an own pass runs.
    fn rest(&self) -> Option<MutexGuard<'_, Option<Instant>>> {
        match self.rest.try_lock() {
            Ok(rest) => Some(rest),
            Err(TryLockError::Poisoned(rest)) => Some(rest.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }
}

impl Served {
    /// Whether the health answers call this model ready: it is loaded, and
    /// not down.
    pub(crate) fn is_up(&self) -> bool {
        gliner::is_loaded(self) && !self.is_down()
    }

    fn is_down(&self) -> bool {
        self.standing.down.load(Ordering::Acquire)
    }

    /// Whether a round has to ask: the last pass of a call says otherwise
    /// than the server's own did, or the model is down and has been left
    /// alone for long enough.
    fn is_in_doubt(&self) -> bool {
        let last = self.series().and_then(|s| s.last_pass());
        if !self.is_down() {
            return last == Some(false);
        }
        let rested = |until: Option<Instant>| until.is_none_or(|until| until <= Instant::now());
        last == Some(true) || self.standing.rest().is_some_and(|until| rested(*until))
    }
}

impl State {
    /// The server's own pass on `m`, which decides whether it is down. A
    /// change is logged and sent to the health watchers.
    pub(crate) fn ask(&self, m: &Served) {
        let Some(mut rest) = m.standing.rest() else { return };
        let mut began = Instant::now();
        let ran = warm::own_pass(m, &mut began);
        *rest = ran.is_err().then(|| Instant::now() + REST * began.elapsed());
        if m.standing.down.swap(ran.is_err(), Ordering::AcqRel) == ran.is_err() {
            return;
        }
        let _ = match ran {
            Err(e) => writeln!(std::io::stderr(), "turbo-kserve: {e}: NOT_SERVING until a pass succeeds"),
            Ok(()) => writeln!(std::io::stderr(), "turbo-kserve: model {} runs again: SERVING", m.name),
        };
        self.notify_health();
    }
}

/// A round each `every` until the server is gone; [`crate::Server::stop`]
/// ends them first. Every model in doubt is asked on a thread of its own: a
/// device that takes long to fail delays no other model's answer.
pub(crate) async fn rounds(state: Weak<State>, every: Duration) {
    loop {
        tokio::time::sleep(every).await;
        let Some(state) = state.upgrade() else { return };
        for m in state.listing().into_iter().filter(|m| m.is_in_doubt()) {
            let state = Arc::clone(&state);
            tokio::task::spawn_blocking(move || state.ask(&m));
        }
    }
}

#[cfg(test)]
#[path = "down_tests.rs"]
mod tests;
