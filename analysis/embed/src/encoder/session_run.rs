//! A serialized encoder run with a status snapshot for metrics readers.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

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
