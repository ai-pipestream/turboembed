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
    use std::sync::{Arc, Barrier, mpsc};
    use std::time::Duration;

    /// Two callers hold two runs at the same moment: each waits inside its
    /// run until the other is inside its own.
    #[test]
    fn two_runs_are_held_at_the_same_time() {
        let mut runs = SessionRuns::new(0u32);
        runs.push(1);
        let (runs, both_inside) = (Arc::new(runs), Arc::new(Barrier::new(2)));
        let held: Vec<u32> = std::thread::scope(|scope| {
            let callers: Vec<_> = (0..2)
                .map(|_| {
                    let (runs, both_inside) = (Arc::clone(&runs), Arc::clone(&both_inside));
                    scope.spawn(move || {
                        runs.with_run(|run| {
                            both_inside.wait();
                            *run
                        })
                    })
                })
                .collect();
            callers.into_iter().map(|c| c.join().unwrap()).collect()
        });
        let mut held = held;
        held.sort_unstable();
        assert_eq!(held, [0, 1], "each caller held a run of its own");
        assert_eq!(runs.status(), SessionRunStatus { active: false, poisoned: false });
    }

    /// With every run taken the next caller waits, and goes on with the
    /// run that is given back first.
    #[test]
    fn a_caller_waits_when_every_run_is_taken() {
        let runs = Arc::new(SessionRuns::new(7u32));
        let (inside, is_inside) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let (done, is_done) = mpsc::channel();
        std::thread::scope(|scope| {
            let first = Arc::clone(&runs);
            scope.spawn(move || {
                first.with_run(|_| {
                    inside.send(()).unwrap();
                    released.recv().unwrap();
                })
            });
            is_inside.recv().unwrap();
            assert_eq!(runs.statuses().filter(|s| s.active).count(), 1);
            let second = Arc::clone(&runs);
            scope.spawn(move || done.send(second.with_run(|run| *run)).unwrap());
            assert!(is_done.recv_timeout(Duration::from_millis(200)).is_err(), "the one run is still held");
            release.send(()).unwrap();
            assert_eq!(is_done.recv_timeout(Duration::from_secs(30)).unwrap(), 7);
        });
    }

    /// A run whose caller panicked is idle again, and reported poisoned.
    #[test]
    fn a_panicked_run_is_given_back_and_reported() {
        let mut runs = SessionRuns::new(0u32);
        runs.push(1);
        let runs = Arc::new(runs);
        let panicking = Arc::clone(&runs);
        let caught = std::thread::spawn(move || panicking.with_run(|_| panic!("fixture"))).join();
        assert!(caught.is_err());
        assert_eq!(runs.statuses().filter(|s| s.poisoned).count(), 1);
        assert!(runs.status().poisoned);
        // Both runs can still be taken, at the same time.
        let both_inside = Barrier::new(2);
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| runs.with_run(|_| both_inside.wait()));
            }
        });
    }
}
