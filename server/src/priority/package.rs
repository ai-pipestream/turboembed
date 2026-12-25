//! The two lanes in front of a GLiNER, GLiNER2 or GLiREL package's core
//! encoder sessions (issue #3697): the same queue an embedding model's
//! sessions stand behind. A step's encoder run asks here before it takes
//! a session, in its call's lane, so a run that finds every session taken
//! waits its turn behind the lane's queue, is refused at once when
//! [`MAX_QUEUE_DEPTH`](super::MAX_QUEUE_DEPTH) asks already wait, and
//! stops waiting when its call's deadline passes or its caller goes away.
//! Each ask, its wait and its hold are counted in the package's own
//! `turbo_kserve_model_*` series.

use std::sync::Arc;
use std::time::Instant;

use turbo::status::Error as CoreError;
use turbo_analysis_embed::encoder::{Admitted, RunGate};

use super::own::Own;
use super::{SessionPool, Tally};
use crate::metrics::{Lane, Metrics, ModelMetrics};
use crate::progressive::cache::current_scope;

/// The lanes of one loaded package: as many grants at a time as the
/// package has encoder sessions.
pub(crate) struct PackageLanes {
    pool: SessionPool,
    sessions: usize,
    /// The package's series, under its served name.
    series: Arc<ModelMetrics>,
    metrics: Arc<Metrics>,
}

impl PackageLanes {
    /// The lanes in front of `sessions` encoder sessions, counted in
    /// `series`.
    pub(crate) fn new(sessions: usize, series: Arc<ModelMetrics>, metrics: Arc<Metrics>) -> Arc<Self> {
        Arc::new(Self { pool: SessionPool::new(sessions), sessions, series, metrics })
    }

    pub(crate) fn series(&self) -> &Arc<ModelMetrics> {
        &self.series
    }

    /// Current `(interactive_queued, bulk_queued)` waiter counts.
    pub(crate) fn queue_depths(&self) -> (usize, usize) {
        self.pool.queue_depths()
    }

    #[cfg(test)]
    pub(crate) fn idle_len(&self) -> usize {
        self.pool.idle_len()
    }

    /// Every session of the package, for the server's own pass over them
    /// all: a call then waits here, where its deadline counts, and not
    /// behind the pass.
    pub(crate) fn own_all(&self) -> Vec<Own<'_>> {
        (0..self.sessions).map(|index| self.pool.own(index)).collect()
    }
}

impl RunGate for PackageLanes {
    /// Leave for one encoder run, asked in the lane of the call whose
    /// step runs on this thread (`CallScope`), and bounded by that call's
    /// cancellation flag, which its deadline sets too. A thread with no
    /// call (the session test hook) asks as `interactive` with no bound.
    fn admit(&self) -> Result<Box<dyn Admitted + '_>, CoreError> {
        let (priority, cancel) = current_scope();
        let tally = Tally { series: &self.series, metrics: &self.metrics };
        let (index, waited) = self
            .pool
            .acquire_blocking(tally, priority, cancel.as_deref())
            .map_err(|f| CoreError::field(f.code, f.field, f.message))?;
        self.series.granted(Lane::from(priority), Some(waited));
        Ok(Box::new(Leave { lanes: self, index, granted: Instant::now() }))
    }

    fn ran(&self, ok: bool) {
        self.series.encoder_ran(ok);
    }
}

/// One grant: the session slot goes back to the lanes, and the hold is
/// counted, when the run is over.
struct Leave<'a> {
    lanes: &'a PackageLanes,
    index: usize,
    granted: Instant,
}

impl Admitted for Leave<'_> {}

impl Drop for Leave<'_> {
    fn drop(&mut self) {
        self.lanes.series.released(self.granted.elapsed());
        self.lanes.pool.release(self.index);
    }
}

#[cfg(test)]
#[path = "package_tests.rs"]
mod tests;
