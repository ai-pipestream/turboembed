use std::ops::Deref;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Condvar, LockResult, MutexGuard, OnceLock, WaitTimeoutResult, mpsc};
use std::thread;
use std::time::Duration;

use super::{Admission, Counted};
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
    pub(super) fn wait_timeout<'a>(
        &self,
        guard: MutexGuard<'a, ()>,
        duration: Duration,
    ) -> LockResult<(MutexGuard<'a, ()>, WaitTimeoutResult)> {
        if let Some(waiting) = self.waiting.get() {
            let _ = waiting.try_send(());
        }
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

pub(super) type Holding = std::sync::Arc<AtomicBool>;

#[derive(Debug, Default)]
pub(super) struct WaiterCount {
    inner: std::sync::atomic::AtomicUsize,
    observe: Option<ReleaseObservation>,
}

#[derive(Debug)]
struct ReleaseObservation {
    holding: Holding,
    holding_at_read: OnceLock<bool>,
}

impl Deref for WaiterCount {
    type Target = std::sync::atomic::AtomicUsize;

    fn deref(&self) -> &std::sync::atomic::AtomicUsize {
        &self.inner
    }
}

impl WaiterCount {
    pub(super) fn load(&self, order: std::sync::atomic::Ordering) -> usize {
        if let Some(observe) = &self.observe {
            observe.holding_at_read.get_or_init(|| observe.holding.load(SeqCst));
        }
        self.inner.load(order)
    }
}

#[test]
fn turn_release_clears_holding_before_reading_the_waiter_count() {
    let holding = Holding::new(AtomicBool::new(true));
    let held_back = WaiterCount {
        observe: Some(ReleaseObservation { holding: holding.clone(), holding_at_read: OnceLock::new() }),
        ..WaiterCount::default()
    };
    let admission = Admission { holding, held_back, ..Admission::default() };
    drop(admission.try_turn().unwrap());

    let observation = admission.held_back.observe.as_ref().unwrap();
    assert_eq!(observation.holding_at_read.get(), Some(&false));
    assert!(!admission.opened.broadcast.load(SeqCst));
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
