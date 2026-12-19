//! Scoped worker threads that report a thread the OS cannot start as an
//! error instead of a panic.

use crate::error::{Error, Result};

/// Runs every job on its own scoped thread and waits for all of them.
/// When the OS refuses a thread, no further job is started, the started
/// ones are joined, and [`Error::ThreadSpawn`] is returned.
pub(crate) fn run_all<'env, F, I>(jobs: I) -> Result<()>
where
    I: IntoIterator<Item = F>,
    F: FnOnce() + Send + 'env,
{
    std::thread::scope(|s| {
        for job in jobs {
            std::thread::Builder::new().spawn_scoped(s, job).map_err(|e| Error::ThreadSpawn(e.to_string()))?;
        }
        Ok(())
    })
}

/// The threads to use for `requested`: at most one per processor, since
/// the trainers' results do not depend on the count, and at most `work`.
pub(crate) fn bounded(requested: usize, work: usize) -> usize {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    requested.min(cores).min(work).max(1)
}
