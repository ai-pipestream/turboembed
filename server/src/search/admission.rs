//! Writer priority for publications that poll for the registry's writers.
//!
//! A publication takes the index writer with `try_write` so that it can leave
//! at its deadline, and a poller has no place in the lock's queue: readers
//! that keep arriving can hold the index map without a break and starve it.
//! While a publication waits, readers that arrive meanwhile are held back,
//! as they would be behind a blocked `write()`, and a reader that leaves
//! wakes the publication, as the last reader out of a lock wakes a blocked
//! writer. One publication waits at a time.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use crate::api::Result;
use crate::deadline::Deadline;
use crate::search::retry::poll_paced;

/// The longest a waiting publication sleeps between tries when no reader
/// wakes it: a writer's release, a busy alias map, and the call's deadline
/// or cancellation are noticed within this.
const MAX_WAIT: Duration = Duration::from_millis(1);
/// Tries before a waiting publication first sleeps.
const SPINS: usize = 100;

#[derive(Debug, Default)]
pub(crate) struct Admission {
    /// True while a publication waits for the writers.
    waiting: AtomicBool,
    /// Guards the two wake-ups below.
    wake: Mutex<()>,
    /// A reader that leaves while a publication waits wakes it here.
    left: Condvar,
    /// The readers held back wait here until the publication stops waiting.
    opened: Condvar,
}

/// A reader's pass. Declared before the reader's guards, it is dropped after
/// them and wakes a publication that waits for them.
pub(crate) struct Admitted<'a>(&'a Admission);

impl Drop for Admitted<'_> {
    fn drop(&mut self) {
        if self.0.waiting.load(Ordering::Acquire) {
            let _wake = self.0.wake.lock().unwrap_or_else(|e| e.into_inner());
            self.0.left.notify_all();
        }
    }
}

/// A publication's turn to wait. Dropping it, on every path, lets the
/// readers held back in.
struct Waiting<'a>(&'a Admission);

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.0.waiting.store(false, Ordering::Release);
        let _wake = self.0.wake.lock().unwrap_or_else(|e| e.into_inner());
        self.0.opened.notify_all();
    }
}

impl Admission {
    /// Called by a blocking reader before it takes a registry read guard:
    /// waits while a publication waits for the writers. When none does, this
    /// is one atomic load, and one more when the pass is dropped.
    #[must_use = "hold the pass until the reader's guards are dropped"]
    pub(crate) fn enter(&self) -> Admitted<'_> {
        if self.waiting.load(Ordering::Acquire) {
            let mut wake = self.wake.lock().unwrap_or_else(|e| e.into_inner());
            while self.waiting.load(Ordering::Acquire) {
                wake = self.opened.wait(wake).unwrap_or_else(|e| e.into_inner());
            }
        }
        Admitted(self)
    }

    /// Whether a polling reader may try for a read guard now.
    pub(crate) fn open(&self) -> bool {
        !self.waiting.load(Ordering::Acquire)
    }

    /// The guards `take` yields, waited for until `deadline` while readers
    /// that arrive meanwhile are held back. The deadline is checked before
    /// each try and again once `take` yields. The readers are let in as soon
    /// as `take` yields, so the caller then holds only the guards.
    pub(crate) fn publish<T>(&self, deadline: &Deadline, mut take: impl FnMut() -> Option<T>) -> Result<T> {
        let _waiting = poll_paced(Duration::from_micros(10), MAX_WAIT, deadline, || {
            let turn = self.waiting.compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed);
            turn.is_ok().then(|| Waiting(self))
        })?;
        // Readers already in usually leave within a few hundred nanoseconds:
        // spin first, as std's own `write()` does, before sleeping.
        for _ in 0..SPINS {
            deadline.check_alive()?;
            if let Some(guards) = take() {
                deadline.check_alive()?;
                return Ok(guards);
            }
            std::hint::spin_loop();
        }
        // A reader that leaves during `take` waits for this lock to notify,
        // so its wake-up is not lost.
        let mut wake = self.wake.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            deadline.check_alive()?;
            if let Some(guards) = take() {
                deadline.check_alive()?;
                return Ok(guards);
            }
            wake = self.left.wait_timeout(wake, MAX_WAIT).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
}
