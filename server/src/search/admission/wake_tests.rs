use std::ops::Deref;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Condvar, LockResult, MutexGuard, OnceLock, WaitTimeoutResult, mpsc};
use std::thread;
use std::time::Duration;

use super::{Admission, Counted, Mutex};
use crate::search::{admission_tests::create_new, registry::SearchRegistry};

const WATCHDOG: Duration = Duration::from_secs(10);

/// Forwards to the real condition variable. Records entry to the timed wait
/// and broadcast calls so a retry or a spurious wake cannot satisfy the test.
#[derive(Debug, Default)]
pub(super) struct ObservedCondvar {
    inner: Condvar,
    waiting: OnceLock<mpsc::SyncSender<()>>,
    broadcast: AtomicBool,
}

impl Deref for ObservedCondvar {
    type Target = Condvar;
    fn deref(&self) -> &Condvar {
        &self.inner
    }
}

impl ObservedCondvar {
    /// Signals that a reader reaches the untimed wait with the wake mutex held.
    pub(super) fn wait<'a>(&self, guard: MutexGuard<'a, ()>) -> LockResult<MutexGuard<'a, ()>> {
        self.record_wait();
        self.inner.wait(guard)
    }

    fn record_wait(&self) {
        if let Some(waiting) = self.waiting.get() {
            let _ = waiting.try_send(());
        }
    }

    pub(super) fn wait_timeout<'a>(
        &self,
        guard: MutexGuard<'a, ()>,
        duration: Duration,
    ) -> LockResult<(MutexGuard<'a, ()>, WaitTimeoutResult)> {
        self.record_wait();
        self.inner.wait_timeout(guard, duration)
    }

    pub(super) fn notify_all(&self) {
        self.broadcast.store(true, SeqCst);
        self.inner.notify_all();
    }

    fn expect_wake(&self, name: &str, admission: &Admission, release: impl FnOnce()) {
        thread::scope(|scope| {
            let (ready, registered) = mpsc::sync_channel(0);
            let waiter = scope.spawn(move || {
                let mut guard = admission.lock_wake();
                assert!(!self.broadcast.load(SeqCst));
                ready.send(()).unwrap();
                // Drop must take this mutex, so its broadcast cannot get
                // ahead of the atomic unlock-and-wait. Only a real broadcast
                // satisfies the predicate; the timeout just bounds a failure.
                while !self.broadcast.load(SeqCst) {
                    let (next, status) = self.inner.wait_timeout(guard, WATCHDOG).unwrap();
                    assert!(!status.timed_out(), "admission waiter missed the {name} broadcast");
                    guard = next;
                }
            });
            registered.recv().unwrap();
            release();
            waiter.join().unwrap();
        });
    }
}

#[derive(Debug)]
pub(super) struct ReleaseProbe {
    start: mpsc::Sender<()>,
    registered: Mutex<mpsc::Receiver<()>>,
}

impl ReleaseProbe {
    pub(super) fn wait_for_reader(&self) {
        self.start.send(()).unwrap();
        self.registered.lock().unwrap().recv_timeout(WATCHDOG).expect("reader did not reach its wait");
    }
}

#[test]
fn a_reader_registering_during_turn_release_is_woken() {
    let (waiting, registered) = mpsc::sync_channel(1);
    let (start, release_started) = mpsc::channel();
    let probe = ReleaseProbe { start, registered: Mutex::new(registered) };
    let admission = Admission { before_release: Some(probe), ..Admission::default() };
    admission.opened.waiting.set(waiting).unwrap();
    let turn = admission.try_turn().unwrap();
    admission.holding.store(true, SeqCst);
    thread::scope(|scope| {
        let (entered, done) = mpsc::channel();
        let admission = &admission;
        scope.spawn(move || {
            release_started.recv_timeout(WATCHDOG).expect("turn release did not start");
            let _pass = admission.enter();
            entered.send(()).unwrap();
        });

        // Pause turn release before clearing holding until the reader reaches
        // its wait under wake. This places registration after any early count read.
        drop(turn);
        let broadcast = admission.opened.broadcast.load(SeqCst);
        if !broadcast {
            // Release the reader even when the assertion below will fail.
            let _wake = admission.lock_wake();
            admission.opened.inner.notify_all();
        }
        done.recv_timeout(WATCHDOG).expect("reader did not return from enter");
        assert!(broadcast, "turn release missed a reader that registered before holding cleared");
        assert_eq!(admission.held_back.load(SeqCst), 0);
    });
}

#[test]
fn releasing_a_pass_and_then_the_turn_wakes_their_waiters() {
    let registry = SearchRegistry::new();
    let admission = &registry.admission;
    thread::scope(|scope| {
        let reader = admission.enter();
        let guard = registry.indexes.read().unwrap();
        let other_pass = admission.enter();
        let other_guard = registry.indexes.read().unwrap();
        let (waiting, first_wait) = mpsc::sync_channel(1);
        admission.left.waiting.set(waiting).unwrap();
        scope.spawn(|| create_new(&registry));
        first_wait.recv_timeout(WATCHDOG).expect("publication did not reach the writer wait");
        // The reader still owns its guard, so a polling retry cannot finish
        // publication or clear holding before the other pass sends its wake.
        admission.left.expect_wake("pass", admission, || drop((other_guard, other_pass)));

        // Register the observer on opened just as a caller waiting for the
        // turn does. Releasing the reader lets CreateIndex publish and drop
        // its turn, which must wake that observer.
        let _waiting_for_turn = Counted::new(&admission.held_back);
        admission.opened.expect_wake("turn", admission, || drop((guard, reader)));
    });
}
