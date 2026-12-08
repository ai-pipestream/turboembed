use std::fmt;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Condvar, LockResult, Mutex, MutexGuard, OnceLock, TryLockError, WaitTimeoutResult, mpsc};
use std::thread;
use std::time::Duration;

use super::{Admission, Counted, SPINS};
use crate::search::{admission_tests::create_new, registry::SearchRegistry};

const WATCHDOG: Duration = Duration::from_secs(10);

/// Forwards to the real condition variable. Records entry to the timed wait
/// and broadcast calls so a retry or a spurious wake cannot satisfy the test.
/// On an admission made by `recording`, each broadcast also records what it
/// saw of that admission as it was sent.
#[derive(Default)]
pub(super) struct ObservedCondvar {
    inner: Condvar,
    waiting: OnceLock<mpsc::SyncSender<()>>,
    broadcast: AtomicBool,
    admission: OnceLock<&'static Admission>,
    sent: Mutex<Vec<Broadcast>>,
}

/// Leaves out the admission, which holds this condition variable.
impl fmt::Debug for ObservedCondvar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ObservedCondvar").field("inner", &self.inner).finish_non_exhaustive()
    }
}

/// What a broadcast saw of its admission as it was sent.
#[derive(Clone, Copy, Debug)]
struct Broadcast {
    /// Some thread held `wake`: the sender, when it is the only thread.
    wake_held: bool,
    holding: bool,
    turn_taken: bool,
}

impl Broadcast {
    fn of(admission: &Admission) -> Self {
        Self {
            wake_held: matches!(admission.wake.try_lock(), Err(TryLockError::WouldBlock)),
            holding: admission.holding.load(SeqCst),
            turn_taken: admission.turn_taken.load(SeqCst),
        }
    }
}

/// An admission whose broadcasts record what they saw, for a test that runs
/// on one thread: no other thread can hold `wake`, so a broadcast sees it
/// held only if its sender holds it. Leaked, so that its condition
/// variables can refer to it.
fn recording() -> &'static Admission {
    let admission: &'static Admission = Box::leak(Box::default());
    for condvar in [&admission.left, &admission.opened] {
        condvar.admission.set(admission).unwrap();
    }
    admission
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
        if let Some(admission) = self.admission.get() {
            self.sent.lock().unwrap().push(Broadcast::of(admission));
        }
        self.broadcast.store(true, SeqCst);
        self.inner.notify_all();
    }

    /// The one broadcast sent on a `recording` admission.
    fn only_broadcast(&self) -> Broadcast {
        let sent = self.sent.lock().unwrap();
        assert_eq!(sent.len(), 1, "broadcasts sent: {sent:?}");
        sent[0]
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

#[derive(Debug, Default)]
pub(super) struct Holding {
    inner: std::sync::Arc<AtomicBool>,
    observe_enter: Option<EnterObservation>,
}

#[derive(Debug)]
struct EnterObservation {
    reads: std::sync::atomic::AtomicUsize,
    count: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    count_at_recheck: OnceLock<usize>,
}

impl Deref for Holding {
    type Target = AtomicBool;

    fn deref(&self) -> &AtomicBool {
        &self.inner
    }
}

impl Holding {
    pub(super) fn load(&self, order: std::sync::atomic::Ordering) -> bool {
        if let Some(observe) = &self.observe_enter {
            // The initial read and spin reads keep the turn closed. End it
            // at the recheck under wake, before the caller can park.
            if observe.reads.fetch_add(1, SeqCst) == SPINS + 1 {
                observe.count_at_recheck.set(observe.count.load(SeqCst)).unwrap();
                self.inner.store(false, SeqCst);
            }
        }
        self.inner.load(order)
    }
}

#[derive(Debug, Default)]
pub(super) struct WaiterCount {
    inner: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    observe: Option<ReleaseObservation>,
}

#[derive(Debug)]
struct ReleaseObservation {
    holding: std::sync::Arc<AtomicBool>,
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
    let holding = Holding::default();
    holding.store(true, SeqCst);
    let held_back = WaiterCount {
        observe: Some(ReleaseObservation { holding: holding.inner.clone(), holding_at_read: OnceLock::new() }),
        ..WaiterCount::default()
    };
    let admission = Admission { holding, held_back, ..Admission::default() };
    drop(admission.try_turn().unwrap());

    let observation = admission.held_back.observe.as_ref().unwrap();
    assert_eq!(observation.holding_at_read.get(), Some(&false));
    assert!(!admission.opened.broadcast.load(SeqCst));
}

#[test]
fn entering_counts_the_reader_before_rechecking_holding() {
    let held_back = WaiterCount::default();
    let holding = Holding {
        observe_enter: Some(EnterObservation {
            reads: std::sync::atomic::AtomicUsize::new(0),
            count: held_back.inner.clone(),
            count_at_recheck: OnceLock::new(),
        }),
        ..Holding::default()
    };
    let admission = Admission { holding, held_back, ..Admission::default() };
    admission.holding.store(true, SeqCst);
    let _pass = admission.enter();

    let observation = admission.holding.observe_enter.as_ref().unwrap();
    assert_eq!(observation.count_at_recheck.get(), Some(&1));
    assert_eq!(admission.held_back.load(SeqCst), 0);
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

/// A caller held back in `enter` counts itself and reads `holding` under
/// `wake`, then waits with no timeout. A wake-up sent without `wake` can
/// land between that read and the wait, and the caller then sleeps for good.
#[test]
fn the_end_of_a_turn_wakes_held_back_callers_under_the_wake_lock() {
    let sent = end_a_turn_with_a_caller_held_back();
    assert!(sent.wake_held, "the turn's end woke held-back callers without holding `wake`");
}

/// A woken caller reads `holding` again and sleeps once more while it is
/// set, and a woken publication retries the turn: the turn must be over
/// when the wake-up is sent, or no other wake-up comes.
#[test]
fn a_turn_is_over_before_it_wakes_held_back_callers() {
    let sent = end_a_turn_with_a_caller_held_back();
    assert!(!sent.holding, "the turn's end woke held-back callers while still holding them back");
    assert!(!sent.turn_taken, "the turn's end woke callers waiting for the turn while it was still taken");
}

/// Ends a turn that holds callers back while one of them waits, on this
/// thread alone, and returns the wake-up that the turn's end sent.
fn end_a_turn_with_a_caller_held_back() -> Broadcast {
    let admission = recording();
    let turn = admission.try_turn().unwrap();
    admission.holding.store(true, SeqCst);
    let _held_back = Counted::new(&admission.held_back);
    drop(turn);
    admission.opened.only_broadcast()
}

/// A publication that sleeps for the writers tries them under `wake` and
/// then waits. A wake-up sent without `wake` can land between a failed try
/// and the wait, and the publication then sleeps out `MAX_WAIT`.
#[test]
fn a_pass_that_leaves_wakes_the_publication_under_the_wake_lock() {
    let admission = recording();
    let pass = admission.enter();
    let _turn = admission.try_turn().unwrap();
    admission.holding.store(true, SeqCst);
    drop(pass);
    assert!(admission.left.only_broadcast().wake_held, "a pass that left woke the publication without holding `wake`");
}
