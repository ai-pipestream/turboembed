//! A session held by one caller, and what its model's series are told
//! about the ask, the hold and each forward pass (issue #3240).

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::api::{self, Failure, Output, TURBO_E_INVALID_STATE};
use crate::deadline::Deadline;
use crate::metrics::{Lane, Metrics, ModelMetrics, Refusal};
use crate::state::{Loaded, Slot};

/// Checks `deadline` right before device execution or session acquisition; when
/// expired, increments `cancelled_before_exec` and aborts without touching the
/// device.
pub(crate) fn check_before_exec(deadline: &Deadline, metrics: &Metrics) -> api::Result<()> {
    if deadline.is_expired() {
        metrics.record_cancelled_before_exec();
        return Err(Failure::new(TURBO_E_INVALID_STATE, 0, "gRPC deadline exceeded"));
    }
    Ok(())
}

/// A session taken from its model's pool, returned when this is dropped.
pub struct Held {
    pub(crate) loaded: Arc<Loaded>,
    pub(crate) index: usize,
    /// When the session was granted: the hold is counted from here.
    granted: Instant,
}

impl Held {
    pub(crate) fn slot(&self) -> &Slot {
        &self.loaded.slots[self.index]
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.loaded.series.released(self.granted.elapsed());
        self.loaded.pool.release(self.index);
    }
}

/// Where a pool's lanes count the asks that got no session: the series
/// of the model the pool is in front of, and the server's count of calls
/// ended before a session.
#[derive(Clone, Copy)]
pub(super) struct Tally<'a> {
    pub(super) series: &'a ModelMetrics,
    pub(super) metrics: &'a Metrics,
}

impl Tally<'_> {
    /// An ask in `lane` refused at once: its queue is full.
    pub(super) fn busy(&self, lane: Lane) {
        self.series.refused(lane, Refusal::Busy);
    }

    /// An ask in `lane` that ended before a session: its deadline passed
    /// or its caller went away.
    pub(super) fn cancelled(&self, lane: Lane) {
        self.metrics.record_cancelled_before_exec();
        self.series.refused(lane, Refusal::Cancelled);
    }
}

impl Loaded {
    pub(super) fn tally(&self) -> Tally<'_> {
        Tally { series: &self.series, metrics: &self.metrics }
    }

    /// The session `index`, just taken from the pool in `lane` after
    /// `waited` (None when the caller reports the wait itself).
    pub(super) fn grant(self: &Arc<Loaded>, index: usize, lane: Lane, waited: Option<Duration>) -> Held {
        self.series.granted(lane, waited);
        Held { loaded: self.clone(), index, granted: Instant::now() }
    }

    /// An ask in `lane` refused at once: its queue is full.
    pub(super) fn busy(&self, lane: Lane) {
        self.tally().busy(lane);
    }

    /// An ask in `lane` that ended before a session: its deadline passed
    /// or its caller went away. A call dropped from the batching queue
    /// (`crate::batching`) counts here too, in its batch's lane.
    pub(crate) fn cancelled(&self, lane: Lane) {
        self.tally().cancelled(lane);
    }

    /// [`check_before_exec`] for an ask in `lane`, counted against the
    /// model when the deadline has passed.
    pub(super) fn alive_before_exec(&self, deadline: &Deadline, lane: Lane) -> api::Result<()> {
        if deadline.is_expired() {
            self.cancelled(lane);
            return Err(Failure::new(TURBO_E_INVALID_STATE, 0, "gRPC deadline exceeded"));
        }
        Ok(())
    }
}

impl Slot {
    /// One forward pass of `rows` rows on this session, its device time
    /// and row count recorded under its model.
    pub(crate) fn run(&self, rows: usize) -> api::Result<Output> {
        let started = Instant::now();
        let result = self.session.run();
        self.series.ran(rows, started.elapsed(), result.is_ok());
        result
    }
}
