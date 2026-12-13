use std::sync::{
    Condvar, Mutex, PoisonError,
    atomic::{AtomicBool, Ordering},
};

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

/// Several runs of one kind, a session each, for callers that run at the
/// same time: a caller takes an idle run, and waits for one when every
/// run is taken. One run alone is a [`SessionRun`] with its one lock.
pub struct SessionRuns<T> {
    runs: Vec<SessionRun<T>>,
    /// The runs nobody holds, by index. A run is locked only by the
    /// caller that took its index here, so that lock never waits.
    idle: Mutex<Vec<usize>>,
    freed: Condvar,
}

impl<T> SessionRuns<T> {
    pub fn new(first: T) -> Self {
        Self { runs: vec![SessionRun::new(first)], idle: Mutex::new(vec![0]), freed: Condvar::new() }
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
        let index = {
            let mut idle = self.idle.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                match idle.pop() {
                    Some(index) => break index,
                    None => idle = self.freed.wait(idle).unwrap_or_else(PoisonError::into_inner),
                }
            }
        };
        let _taken = Taken { runs: self, index };
        self.runs[index].with_run(execute)
    }

    /// `execute` once on each run, stopping at the first error. Each run
    /// stays taken until every run has had its turn, so no run is taken
    /// twice: this is for warming runs nobody else takes yet. Two callers
    /// of this at once on the same runs could each hold a share and wait
    /// for the rest.
    pub fn with_every_run<E>(&self, mut execute: impl FnMut(&mut T) -> Result<(), E>) -> Result<(), E> {
        fn rest<T, E>(
            runs: &SessionRuns<T>,
            left: usize,
            execute: &mut dyn FnMut(&mut T) -> Result<(), E>,
        ) -> Result<(), E> {
            if left == 0 {
                return Ok(());
            }
            runs.with_run(|run| {
                execute(run)?;
                rest(runs, left - 1, execute)
            })
        }
        rest(self, self.runs.len(), &mut execute)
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
