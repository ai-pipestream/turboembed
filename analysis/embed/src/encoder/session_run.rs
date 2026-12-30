use std::sync::{
    Arc, Condvar, Mutex, PoisonError,
    atomic::{AtomicBool, Ordering},
};

use turbo::status::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionRunStatus {
    pub active: bool,
    pub poisoned: bool,
}

pub struct SessionRun<T> {
    run: Mutex<T>,
    active: AtomicBool,
}

impl<T> SessionRun<T> {
    pub fn new(run: T) -> Self {
        Self { run: Mutex::new(run), active: AtomicBool::new(false) }
    }

    pub fn status(&self) -> SessionRunStatus {
        SessionRunStatus { active: self.active.load(Ordering::Relaxed), poisoned: self.run.is_poisoned() }
    }

    pub fn with_run<R>(&self, execute: impl FnOnce(&mut T) -> R) -> R {
        let mut run = self.run.lock().unwrap_or_else(PoisonError::into_inner);
        self.active.store(true, Ordering::Relaxed);
        // Clear activity while the lock is still held, so an exiting run
        // cannot clear the flag set by the next run.
        let _active = ActiveRun(&self.active);
        execute(&mut run)
    }
}

struct ActiveRun<'a>(&'a AtomicBool);

impl Drop for ActiveRun<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

/// What a host that bounds the wait for a run puts in front of the runs
/// (a server with a queue and deadlines): a call asks it for leave before
/// it takes a run ([`SessionRuns::with_admitted_run`]), and the host
/// decides how long that call may wait and when it is refused.
pub trait RunGate: Send + Sync {
    /// Leave for the calling thread to take one run, kept until the
    /// returned value is dropped, or why the call gets none. A gate gives
    /// leave to no more callers at a time than there are runs, so a
    /// caller with leave finds a run idle.
    fn admit(&self) -> Result<Box<dyn Admitted + '_>, Error>;
}

/// Leave to take one run, given back when dropped.
pub trait Admitted {
    /// The run's forward pass has ended, and succeeded or not: with it a
    /// host can tell a device that no longer answers. Nothing by default.
    fn ran(&self, _ok: bool) {}
}

/// Several runs of one kind, a session each, for callers that run at the
/// same time: a caller takes an idle run, and waits for one when every
/// run is taken. One run alone is a [`SessionRun`] with its one lock.
///
/// That wait has no limit of its own. A host that must bound it sets a
/// [`RunGate`]: its calls then wait at the gate, under the host's rules,
/// and not here.
pub struct SessionRuns<T> {
    runs: Vec<SessionRun<T>>,
    /// The runs nobody holds, by index. A run is locked only by the
    /// caller that took its index here, so that lock never waits.
    idle: Mutex<Vec<usize>>,
    freed: Condvar,
    /// Held by a caller of [`with_every_run`](Self::with_every_run), so a
    /// second one waits before it takes any run.
    every: Mutex<()>,
    /// Asked for leave before a call takes a run, when the host set one.
    gate: Option<Arc<dyn RunGate>>,
}

impl<T> SessionRuns<T> {
    pub fn new(first: T) -> Self {
        Self {
            runs: vec![SessionRun::new(first)],
            idle: Mutex::new(vec![0]),
            freed: Condvar::new(),
            every: Mutex::new(()),
            gate: None,
        }
    }

    /// Puts `gate` in front of every [`with_admitted_run`](Self::with_admitted_run)
    /// from now on, in place of any gate set before.
    pub fn set_gate(&mut self, gate: Arc<dyn RunGate>) {
        self.gate = Some(gate);
    }

    /// One more run, idle from the start.
    pub fn push(&mut self, run: T) {
        let idle = self.idle.get_mut().unwrap_or_else(PoisonError::into_inner);
        idle.push(self.runs.len());
        self.runs.push(SessionRun::new(run));
    }

    /// How many runs there are, taken or idle. At least one.
    pub fn len(&self) -> usize {
        self.runs.len()
    }

    /// Never: there is a run from the start.
    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// Each run's state, in the order the runs were added.
    pub fn statuses(&self) -> impl Iterator<Item = SessionRunStatus> + '_ {
        self.runs.iter().map(SessionRun::status)
    }

    /// The runs as one: active when any run is, poisoned when any run is.
    pub fn status(&self) -> SessionRunStatus {
        self.statuses().fold(SessionRunStatus { active: false, poisoned: false }, |all, one| SessionRunStatus {
            active: all.active || one.active,
            poisoned: all.poisoned || one.poisoned,
        })
    }

    /// `execute` on an idle run, after waiting for one when none is idle.
    /// The run is idle again when `execute` returns or panics.
    pub fn with_run<R>(&self, execute: impl FnOnce(&mut T) -> R) -> R {
        let taken = self.take();
        self.runs[taken.index].with_run(execute)
    }

    /// [`with_run`](Self::with_run) for a call the host may bound: with a
    /// [`RunGate`] set, the gate is asked for leave first, and its
    /// refusal is the error; the leave is given back once `execute` has
    /// returned and the run is idle. With no gate this is `with_run`.
    /// `execute` tells the function it is given how its forward pass ended,
    /// and the leave hears it ([`Admitted::ran`]).
    pub fn with_admitted_run<R>(&self, execute: impl FnOnce(&mut T, &dyn Fn(bool)) -> R) -> Result<R, Error> {
        // Kept until the run is idle again.
        let leave = self.gate.as_ref().map(|gate| gate.admit()).transpose()?;
        let ran = |ok| leave.iter().for_each(|leave| leave.ran(ok));
        Ok(self.with_run(|run| execute(run, &ran)))
    }

    /// An idle run's index, after waiting for one when none is idle; the
    /// run is idle again when the guard drops.
    fn take(&self) -> Taken<'_, T> {
        let mut idle = self.idle.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            match idle.pop() {
                Some(index) => return Taken { runs: self, index },
                None => idle = self.freed.wait(idle).unwrap_or_else(PoisonError::into_inner),
            }
        }
    }

    /// `execute` once on each run, stopping at the first error. Each run
    /// stays taken until every run has had its turn, so no run is taken
    /// twice. A [`with_run`](Self::with_run) caller meanwhile waits for a
    /// run as it would for any; a second caller of this waits until the
    /// first is done, so two never hold a share each and wait for the rest.
    pub fn with_every_run<E>(&self, mut execute: impl FnMut(&mut T) -> Result<(), E>) -> Result<(), E> {
        let _every = self.every.lock().unwrap_or_else(PoisonError::into_inner);
        // The guards, not the runs' locks, keep each run taken: one loop,
        // not a frame a run, so any number of runs fits on the stack.
        let mut taken = Vec::with_capacity(self.runs.len());
        for _ in 0..self.runs.len() {
            let run = self.take();
            let ran = self.runs[run.index].with_run(&mut execute);
            taken.push(run);
            ran?;
        }
        Ok(())
    }
}

/// A run's index out of the idle list, put back when dropped.
struct Taken<'a, T> {
    runs: &'a SessionRuns<T>,
    index: usize,
}

impl<T> Drop for Taken<'_, T> {
    fn drop(&mut self) {
        self.runs.idle.lock().unwrap_or_else(PoisonError::into_inner).push(self.index);
        self.runs.freed.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    /// The run a first caller holds, and the run a second caller takes
    /// while it is held: None when the second is still waiting after
    /// `patience`. Nothing here waits without a limit.
    fn beside_a_held_run(runs: &SessionRuns<u32>, patience: Duration) -> (u32, Option<u32>) {
        let (inside, is_inside) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let (taken, is_taken) = mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                runs.with_run(|run| {
                    inside.send(*run).unwrap();
                    let _ = released.recv_timeout(Duration::from_secs(300));
                })
            });
            let held = is_inside.recv_timeout(Duration::from_secs(120)).expect("a run to hold");
            assert_eq!(runs.statuses().filter(|s| s.active).count(), 1);
            scope.spawn(move || taken.send(runs.with_run(|run| *run)).unwrap());
            let beside = is_taken.recv_timeout(patience).ok();
            release.send(()).unwrap();
            (held, beside)
        })
    }

    #[test]
    fn a_second_caller_takes_another_run_while_one_is_held() {
        let mut runs = SessionRuns::new(10u32);
        runs.push(11);
        assert_eq!(runs.len(), 2);
        let (held, beside) = beside_a_held_run(&runs, Duration::from_secs(120));
        let beside = beside.expect("the other run is idle");
        assert_ne!(held, beside, "each caller holds a run of its own");
        assert!([held, beside].iter().all(|run| [10, 11].contains(run)));
        assert_eq!(runs.status(), SessionRunStatus { active: false, poisoned: false });
    }

    /// With every run taken the next caller waits, and goes on once the
    /// run is given back.
    #[test]
    fn a_caller_waits_when_every_run_is_taken() {
        let runs = SessionRuns::new(7u32);
        assert_eq!(beside_a_held_run(&runs, Duration::from_millis(300)), (7, None));
        assert_eq!(runs.with_run(|run| *run), 7, "the waiting caller took the run and gave it back");
    }

    /// Taking a run one call after another gives the same run each time;
    /// every run once gives each run exactly once, and all are idle after.
    #[test]
    fn every_run_once_reaches_runs_one_call_after_another_never_does() {
        let mut runs = SessionRuns::new(0u32);
        runs.push(1);
        runs.push(2);
        let one_after_another: Vec<u32> = (0..3).map(|_| runs.with_run(|run| *run)).collect();
        assert_eq!(one_after_another, [2, 2, 2], "sequential calls take the same idle run");
        let mut seen = Vec::new();
        runs.with_every_run(|run| {
            seen.push(*run);
            Ok::<(), ()>(())
        })
        .unwrap();
        seen.sort_unstable();
        assert_eq!(seen, [0, 1, 2]);
        assert_eq!(runs.status(), SessionRunStatus { active: false, poisoned: false });
        let (held, beside) = beside_a_held_run(&runs, Duration::from_secs(120));
        assert_ne!(Some(held), beside, "every run is idle again");
    }

    /// The first error stops the turns: no run after it is taken, and the
    /// runs taken so far are idle again.
    #[test]
    fn every_run_once_stops_at_the_first_error() {
        let mut runs = SessionRuns::new(0u32);
        runs.push(1);
        runs.push(2);
        let mut turns = 0;
        let got = runs.with_every_run(|run| {
            turns += 1;
            if turns == 2 { Err(*run) } else { Ok(()) }
        });
        assert!(got.is_err());
        assert_eq!(turns, 2, "the third run never had a turn");
        let mut all = 0;
        runs.with_every_run(|_| {
            all += 1;
            Ok::<(), ()>(())
        })
        .unwrap();
        assert_eq!(all, 3, "every run is idle again after the error");
    }

    /// Two callers of every run once at the same time both finish: each
    /// holds its first run until the other holds one too or half a second
    /// passes, and the second caller waits for the first instead of taking
    /// a run, so neither holds one run and waits for the other's.
    #[test]
    fn two_callers_of_every_run_once_both_finish() {
        let mut runs = SessionRuns::new(0u32);
        runs.push(1);
        let runs = std::sync::Arc::new(runs);
        let holding = std::sync::Arc::new((Mutex::new(0), Condvar::new()));
        let (done, finished) = mpsc::channel();
        for _ in 0..2 {
            let (runs, holding, done) = (runs.clone(), holding.clone(), done.clone());
            // Not scoped: callers that never finish must not hang the test.
            std::thread::spawn(move || {
                let mut first = true;
                let got = runs.with_every_run(|_| {
                    if std::mem::take(&mut first) {
                        let (count, changed) = &*holding;
                        let mut n = count.lock().unwrap();
                        *n += 1;
                        changed.notify_all();
                        let _ = changed.wait_timeout_while(n, Duration::from_millis(500), |n| *n < 2).unwrap();
                    }
                    Ok::<(), ()>(())
                });
                done.send(got).unwrap();
            });
        }
        for _ in 0..2 {
            let got = finished.recv_timeout(Duration::from_secs(30));
            assert_eq!(got, Ok(Ok(())), "a caller of every run once never finished");
        }
        assert_eq!(runs.status(), SessionRunStatus { active: false, poisoned: false });
    }

    /// Every run once keeps no stack frame a run: twenty thousand runs on
    /// a thread of 64 KiB.
    #[test]
    fn every_run_once_over_many_runs_fits_a_small_stack() {
        const RUNS: u32 = 20_000;
        let mut runs = SessionRuns::new(0u32);
        for run in 1..RUNS {
            runs.push(run);
        }
        let small = std::thread::Builder::new().stack_size(64 * 1024);
        let (seen, status) = small
            .spawn(move || {
                let mut seen = 0u32;
                runs.with_every_run(|_| {
                    seen += 1;
                    Ok::<(), ()>(())
                })
                .unwrap();
                (seen, runs.status())
            })
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(seen, RUNS);
        assert_eq!(status, SessionRunStatus { active: false, poisoned: false });
    }

    /// A gate that gives leave until it is shut, counts the leaves out, and
    /// keeps what they are told of their runs.
    #[derive(Default)]
    struct Turnstile {
        shut: AtomicBool,
        out: std::sync::atomic::AtomicUsize,
        given: std::sync::atomic::AtomicUsize,
        heard: Mutex<Vec<bool>>,
    }

    struct Leave<'a>(&'a Turnstile);

    impl Admitted for Leave<'_> {
        fn ran(&self, ok: bool) {
            self.0.heard.lock().unwrap().push(ok);
        }
    }

    impl Drop for Leave<'_> {
        fn drop(&mut self) {
            self.0.out.fetch_sub(1, Ordering::SeqCst);
        }
    }

    impl RunGate for Turnstile {
        fn admit(&self) -> Result<Box<dyn Admitted + '_>, Error> {
            if self.shut.load(Ordering::SeqCst) {
                return Err(Error::new(turbo::status::BUSY, "the turnstile is shut"));
            }
            self.out.fetch_add(1, Ordering::SeqCst);
            self.given.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(Leave(self)))
        }
    }

    /// A call asks the gate before it takes a run, holds its leave for
    /// the run, and gives it back after; a refused call takes no run and
    /// ends with the gate's own status. The leave hears how the call's pass
    /// ended. Without a gate the call is a plain `with_run`, and `with_run`
    /// itself never asks.
    #[test]
    fn a_gated_call_holds_leave_for_its_run_and_a_refused_one_takes_none() {
        let mut runs = SessionRuns::new(5u32);
        let untold = runs.with_admitted_run(|run, ran| {
            ran(true);
            *run
        });
        assert_eq!(untold.unwrap(), 5, "no gate: the run is taken as before");
        let gate = Arc::new(Turnstile::default());
        runs.set_gate(gate.clone());
        let held = runs.with_admitted_run(|run, ran| {
            ran(false);
            ran(true);
            (*run, gate.out.load(Ordering::SeqCst))
        });
        assert_eq!(held.unwrap(), (5, 1), "the leave is out while the run executes");
        assert_eq!(*gate.heard.lock().unwrap(), [false, true]);
        assert_eq!((gate.out.load(Ordering::SeqCst), gate.given.load(Ordering::SeqCst)), (0, 1));
        assert_eq!(runs.with_run(|run| *run), 5);
        assert_eq!(gate.given.load(Ordering::SeqCst), 1, "with_run asks no gate");

        gate.shut.store(true, Ordering::SeqCst);
        let mut ran = false;
        let refused = runs.with_admitted_run(|_, _| ran = true).unwrap_err();
        assert_eq!((refused.code, refused.message.as_str()), (turbo::status::BUSY, "the turnstile is shut"));
        assert!(!ran, "a refused call never reaches a run");
        assert_eq!(runs.status(), SessionRunStatus { active: false, poisoned: false });

        // A call that panics in its run still gives its leave back.
        gate.shut.store(false, Ordering::SeqCst);
        let caught = std::thread::scope(|s| s.spawn(|| runs.with_admitted_run(|_, _| panic!("fixture"))).join());
        assert!(caught.is_err());
        assert_eq!((gate.out.load(Ordering::SeqCst), gate.given.load(Ordering::SeqCst)), (0, 2));
    }

    /// A run whose caller panicked is idle again, and reported poisoned.
    #[test]
    fn a_panicked_run_is_given_back_and_reported() {
        let mut runs = SessionRuns::new(0u32);
        runs.push(1);
        let caught = std::thread::scope(|scope| scope.spawn(|| runs.with_run(|_| panic!("fixture"))).join());
        assert!(caught.is_err());
        assert_eq!(runs.statuses().filter(|s| s.poisoned).count(), 1);
        assert_eq!(runs.status(), SessionRunStatus { active: false, poisoned: true });
        // Both runs can still be taken, at the same time.
        let (held, beside) = beside_a_held_run(&runs, Duration::from_secs(120));
        assert_ne!(Some(held), beside);
        assert!(beside.is_some());
    }
}
