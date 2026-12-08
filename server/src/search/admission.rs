//! Writer priority for publications that poll for the registry's writers.
//!
//! A publication takes the index writer with `try_write` so that it can leave
//! at its deadline or when its client goes, and a poller has no place in the
//! lock's queue: readers that keep arriving can hold the index map without a
//! break and starve it.
//! A publication takes a turn, one at a time, and holds it until it has
//! released the writers. It spins for the writers first; if it has to sleep
//! for them, readers and blocking writers that arrive from then until its
//! turn ends are held back, as they would be behind a parked `write()`. Each
//! of them holds a pass while it holds registry guards, and a pass that ends
//! while callers are held back wakes the publication, as the last reader out
//! of a lock wakes a blocked writer. Wake-ups are sent only when someone
//! sleeps.

#[cfg(not(test))]
use std::sync::Condvar;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst, fence};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use crate::api::Result;

/// The longest a publication sleeps before it checks caller liveness again.
/// Every holder of registry guards wakes it sooner by leaving.
const MAX_WAIT: Duration = Duration::from_millis(1);
/// Tries before a caller first sleeps: a turn and a pass usually end within
/// a microsecond.
const SPINS: usize = 100;

/// On a cache line of its own: every registry call reads `holding`, and the
/// registry's lock words next to it are written by every reader.
#[derive(Debug, Default)]
#[repr(align(64))]
pub(crate) struct Admission {
    /// True while a publication has its turn.
    turn_taken: AtomicBool,
    /// True from the moment the publication with the turn first sleeps for
    /// the writers until its turn ends: callers that arrive are held back.
    holding: AtomicBool,
    /// Callers sleeping, or about to sleep, on `opened`.
    held_back: AtomicUsize,
    /// Guards the two wake-ups below.
    wake: Mutex<()>,
    /// A pass that ends while callers are held back wakes the publication.
    left: Condvar,
    /// Callers held back, and publications waiting for the turn, sleep here
    /// until the turn ends.
    opened: Condvar,
    #[cfg(test)]
    before_release: Option<wake_tests::ReleaseProbe>,
}

#[cfg(test)]
mod wake_tests;
#[cfg(test)]
use wake_tests::ObservedCondvar as Condvar;

/// A pass. Declared before its holder's registry guards, it is dropped after
/// them and wakes a publication that sleeps until they are released.
pub(crate) struct Admitted<'a>(&'a Admission);

impl Drop for Admitted<'_> {
    fn drop(&mut self) {
        if self.0.holding.load(SeqCst) {
            let _wake = self.0.lock_wake();
            self.0.left.notify_all();
        }
    }
}

/// A publication's turn. Dropping it, on every path, lets the callers held
/// back in.
struct Turn<'a>(&'a Admission);

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        #[cfg(test)]
        if let Some(probe) = &self.0.before_release {
            probe.wait_for_reader();
        }
        self.0.holding.store(false, SeqCst);
        self.0.turn_taken.store(false, SeqCst);
        if self.0.held_back.load(SeqCst) > 0 {
            let _wake = self.0.lock_wake();
            self.0.opened.notify_all();
        }
    }
}

/// Counts its holder in a count while it lives.
struct Counted<'a>(&'a AtomicUsize);

impl<'a> Counted<'a> {
    fn new(count: &'a AtomicUsize) -> Self {
        count.fetch_add(1, SeqCst);
        Self(count)
    }
}

impl Drop for Counted<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, SeqCst);
    }
}

impl Admission {
    fn lock_wake(&self) -> MutexGuard<'_, ()> {
        self.wake.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn try_turn(&self) -> Option<Turn<'_>> {
        // Built only on success: dropping a `Turn` ends the turn.
        match self.turn_taken.compare_exchange(false, true, SeqCst, SeqCst) {
            Ok(_) => Some(Turn(self)),
            Err(_) => None,
        }
    }

    /// Taken by a caller that blocks for registry guards, before it takes
    /// any: waits while a publication holds callers back. When none does,
    /// this is one atomic load, and one more when the pass is dropped.
    #[must_use = "hold the pass until the registry guards are dropped"]
    pub(crate) fn enter(&self) -> Admitted<'_> {
        if self.holding.load(SeqCst) {
            // The publication usually gets the writers within microseconds:
            // spin first, as std's own `read()` does, and sleep if it lasts.
            for _ in 0..SPINS {
                std::hint::spin_loop();
                if !self.holding.load(SeqCst) {
                    return Admitted(self);
                }
            }
            let mut wake = self.lock_wake();
            // Counted before the flag is read again, so a turn that ends
            // after that read sees the count and sends the wake-up.
            let _held = Counted::new(&self.held_back);
            while self.holding.load(SeqCst) {
                wake = self.opened.wait(wake).unwrap_or_else(|e| e.into_inner());
            }
        }
        Admitted(self)
    }

    /// For a caller that polls for registry guards: a pass, or `None` while
    /// a publication holds callers back.
    pub(crate) fn try_enter(&self) -> Option<Admitted<'_>> {
        if self.holding.load(SeqCst) { None } else { Some(Admitted(self)) }
    }

    /// Takes a turn, waits while the caller is alive for the guards `take` yields,
    /// and runs `then` with them. The turn ends after `then` returns, when
    /// it has dropped the guards, so no other publication takes a turn while
    /// the writers are held. Liveness is checked before each guard attempt and
    /// again once `take` yields.
    pub(crate) fn publish<G, R>(
        &self,
        check_alive: impl Fn() -> Result<()>,
        mut take: impl FnMut() -> Option<G>,
        then: impl FnOnce(G) -> Result<R>,
    ) -> Result<R> {
        let _turn = self.take_turn(&check_alive)?;
        // Callers already in usually leave within a few hundred nanoseconds:
        // spin first, as std's own `write()` does, before sleeping.
        for _ in 0..SPINS {
            check_alive()?;
            if let Some(guards) = take() {
                check_alive()?;
                return then(guards);
            }
            std::hint::spin_loop();
        }
        // A pass that ends during `take` waits for this lock to notify, so
        // its wake-up is not lost.
        let mut wake = self.lock_wake();
        self.holding.store(true, SeqCst);
        // The guards are tried after this point: a pass that leaves after a
        // failed try sees the flag. A wake-up missed all the same costs at
        // most `MAX_WAIT`.
        fence(SeqCst);
        loop {
            check_alive()?;
            if let Some(guards) = take() {
                check_alive()?;
                drop(wake);
                return then(guards);
            }
            wake = self.left.wait_timeout(wake, MAX_WAIT).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// Waits for the turn on the wake-up that the turn's end sends. A turn
    /// lasts about a microsecond once its publication has the writers, so
    /// spin first.
    fn take_turn(&self, check_alive: impl Fn() -> Result<()>) -> Result<Turn<'_>> {
        for _ in 0..SPINS {
            if let Some(turn) = self.try_turn() {
                return Ok(turn);
            }
            std::hint::spin_loop();
        }
        let mut wake = self.lock_wake();
        let _held = Counted::new(&self.held_back);
        loop {
            check_alive()?;
            if let Some(turn) = self.try_turn() {
                return Ok(turn);
            }
            wake = self.opened.wait_timeout(wake, MAX_WAIT).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
}

#[cfg(test)]
mod corpus_publish_tests;
