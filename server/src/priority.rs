//! Two-lane priority session scheduler (`PRIORITY_INTERACTIVE` vs
//! `PRIORITY_BULK`, `#2346`) with bounded queue capacity, bounded starvation
//! protection, and pre-execution deadline cancellation.

// The light build reaches only part of this module (lib.rs).
#![cfg_attr(not(feature = "full"), allow(dead_code))]

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::Notify;
use tonic::Status;
use tonic::metadata::MetadataMap;

use crate::api::{self, Failure, TURBO_E_BUSY, TURBO_E_INVALID_STATE};
use crate::deadline::Deadline;
use crate::metrics::{Lane, Refusal};
use crate::state::Loaded;

mod held;
mod own;
#[cfg(feature = "full")]
mod package;

pub use self::held::Held;
use self::held::Tally;
pub(crate) use self::held::check_before_exec;
#[cfg(feature = "full")]
pub(crate) use self::package::PackageLanes;

/// gRPC metadata header selecting interactive or bulk device scheduling.
pub const PRIORITY_HEADER: &str = "x-turbo-priority";

/// Maximum consecutive interactive grants while bulk work is waiting before
/// yielding one session slot to bulk (`#2346` starvation bound).
pub const MAX_INTERACTIVE_BURST: u32 = 8;

/// Maximum combined queued interactive and bulk waiters per model pool.
/// Excess callers are refused immediately with `TURBO_E_BUSY` so bursts cannot
/// grow unboundedly or starve Tokio's blocking thread pool.
pub const MAX_QUEUE_DEPTH: usize = 128;

/// Poll quantum while parked in `SessionPool` so external cancellations wake
/// promptly even without a wall-clock timeout.
const WAIT_SLICE: Duration = Duration::from_millis(5);

/// Window during which a deferred non-blocking bulk stream (`try_take_bulk`)
/// counts as waiting bulk work for starvation protection.
const BULK_DEFER_LEASE: Duration = Duration::from_millis(12);

/// Scheduling priority lane in front of device sessions (`#2346`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Priority {
    /// Latency-sensitive query embedding, `AnalyzeQuery`, and `RerankAndHighlight`.
    Interactive,
    /// Throughput-oriented background ingest (`AnalyzeStream`, bulk batches).
    Bulk,
}

impl Priority {
    /// Parses `x-turbo-priority` (`interactive` or `bulk`) from gRPC metadata.
    pub fn from_metadata(metadata: &MetadataMap) -> Result<Option<Priority>, Status> {
        let Some(raw) = metadata.get(PRIORITY_HEADER) else {
            return Ok(None);
        };
        let s = raw.to_str().map_err(|_| Status::invalid_argument("x-turbo-priority must be valid ASCII"))?;
        match s.trim() {
            "interactive" | "PRIORITY_INTERACTIVE" => Ok(Some(Priority::Interactive)),
            "bulk" | "PRIORITY_BULK" => Ok(Some(Priority::Bulk)),
            _ => Err(Status::invalid_argument("x-turbo-priority must be `interactive` or `bulk`")),
        }
    }
}

enum Wake {
    Async(Arc<Notify>),
    Sync(Arc<(Mutex<bool>, Condvar)>),
}

impl Wake {
    fn wake(&self) {
        match self {
            Wake::Async(n) => n.notify_one(),
            Wake::Sync(pair) => {
                let (lock, cvar) = &**pair;
                *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                cvar.notify_one();
            }
        }
    }
}

struct Waiter {
    ticket: u64,
    wake: Wake,
}

struct PoolInner {
    idle: Vec<usize>,
    interactive_q: VecDeque<Waiter>,
    bulk_q: VecDeque<Waiter>,
    next_ticket: u64,
    interactive_streak: u32,
    bulk_deferred_until: Option<Instant>,
    /// The server's own pass waiting for a session.
    own: Option<own::Waiting>,
}

impl PoolInner {
    fn has_bulk_waiting(&self, now: Instant) -> bool {
        !self.bulk_q.is_empty() || self.bulk_deferred_until.is_some_and(|until| now < until)
    }

    fn total_queued(&self) -> usize {
        self.interactive_q.len() + self.bulk_q.len()
    }

    fn remove_ticket(&mut self, priority: Priority, ticket: u64) {
        match priority {
            Priority::Interactive => self.interactive_q.retain(|w| w.ticket != ticket),
            Priority::Bulk => self.bulk_q.retain(|w| w.ticket != ticket),
        }
    }

    fn claim(&mut self, priority: Priority, now: Instant) -> usize {
        let index = self.idle.pop().expect("checked non-empty");
        match priority {
            Priority::Interactive => self.interactive_streak = self.interactive_streak.saturating_add(1),
            Priority::Bulk => {
                self.interactive_streak = 0;
                self.bulk_deferred_until = None;
            }
        }
        self.wake_next(now);
        index
    }

    fn try_grant_immediate(&mut self, priority: Priority, now: Instant) -> Option<usize> {
        if self.idle.is_empty() {
            return None;
        }
        let ok = match priority {
            Priority::Interactive => {
                self.interactive_q.is_empty()
                    && !(self.has_bulk_waiting(now) && self.interactive_streak >= MAX_INTERACTIVE_BURST)
            }
            Priority::Bulk => {
                self.bulk_q.is_empty()
                    && (self.interactive_q.is_empty() || self.interactive_streak >= MAX_INTERACTIVE_BURST)
            }
        };
        ok.then(|| self.claim(priority, now))
    }

    fn try_grant_queued(&mut self, priority: Priority, ticket: u64, now: Instant) -> Option<usize> {
        if self.idle.is_empty() {
            return None;
        }
        let ok = match priority {
            Priority::Interactive => {
                self.interactive_q.front().is_some_and(|w| w.ticket == ticket)
                    && !(self.has_bulk_waiting(now) && self.interactive_streak >= MAX_INTERACTIVE_BURST)
            }
            Priority::Bulk => {
                self.bulk_q.front().is_some_and(|w| w.ticket == ticket)
                    && (self.interactive_q.is_empty() || self.interactive_streak >= MAX_INTERACTIVE_BURST)
            }
        };
        if !ok {
            return None;
        }
        self.remove_ticket(priority, ticket);
        Some(self.claim(priority, now))
    }

    fn enqueue(&mut self, priority: Priority, wake: Wake) -> api::Result<u64> {
        if self.total_queued() >= MAX_QUEUE_DEPTH {
            return Err(Failure::new(TURBO_E_BUSY, 0, format!("priority queue depth reached limit {MAX_QUEUE_DEPTH}")));
        }
        let ticket = self.next_ticket;
        self.next_ticket = self.next_ticket.wrapping_add(1);
        let waiter = Waiter { ticket, wake };
        match priority {
            Priority::Interactive => self.interactive_q.push_back(waiter),
            Priority::Bulk => self.bulk_q.push_back(waiter),
        }
        Ok(ticket)
    }

    fn wake_next(&self, now: Instant) {
        if self.idle.is_empty() {
            return;
        }
        if let Some(w) = self.interactive_q.front()
            && !(self.has_bulk_waiting(now) && self.interactive_streak >= MAX_INTERACTIVE_BURST)
        {
            w.wake.wake();
            return;
        }
        if let Some(w) = self.bulk_q.front() {
            w.wake.wake();
        }
    }
}

struct TicketGuard<'a> {
    pool: &'a SessionPool,
    tally: Tally<'a>,
    priority: Priority,
    ticket: u64,
    active: bool,
}

impl TicketGuard<'_> {
    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TicketGuard<'_> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut g = self.pool.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.remove_ticket(self.priority, self.ticket);
        g.wake_next(Instant::now());
        drop(g);
        self.tally.cancelled(self.priority.into());
    }
}

/// Two-lane session pool backing a [`Loaded`] bundle (`#2346`).
pub(crate) struct SessionPool {
    inner: Mutex<PoolInner>,
}

impl SessionPool {
    pub(crate) fn new(slot_count: usize) -> Self {
        Self {
            inner: Mutex::new(PoolInner {
                idle: (0..slot_count).rev().collect(),
                interactive_q: VecDeque::new(),
                bulk_q: VecDeque::new(),
                next_ticket: 0,
                interactive_streak: 0,
                bulk_deferred_until: None,
                own: None,
            }),
        }
    }

    pub(crate) fn idle_len(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).idle.len()
    }

    pub(crate) fn queue_depths(&self) -> (usize, usize) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (g.interactive_q.len(), g.bulk_q.len())
    }

    pub(super) fn release(&self, index: usize) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.hand_to_own_pass(index) {
            return;
        }
        g.idle.push(index);
        g.wake_next(Instant::now());
    }
}

impl Loaded {
    /// Number of currently idle sessions in this model's pool.
    pub(crate) fn idle_len(&self) -> usize {
        self.pool.idle_len()
    }

    /// Current `(interactive_queued, bulk_queued)` waiter counts.
    pub(crate) fn queue_depths(&self) -> (usize, usize) {
        self.pool.queue_depths()
    }

    /// Immediate non-blocking session take (`Server::hold` and plain `ModelInfer`
    /// with no `x-turbo-priority` metadata): returns `TURBO_E_BUSY` at once when
    /// every session is held or priority waiters are already queued.
    pub(crate) fn take(self: &Arc<Loaded>) -> api::Result<Held> {
        let mut g = self.pool.inner.lock().unwrap_or_else(|e| e.into_inner());
        let busy = if !g.interactive_q.is_empty() || !g.bulk_q.is_empty() {
            "priority waiters are queued for this model".to_owned()
        } else if let Some(index) = g.idle.pop() {
            return Ok(self.grant(index, Lane::Direct, Some(Duration::ZERO)));
        } else {
            format!("all {} sessions of the model are held", self.slots.len())
        };
        drop(g);
        self.series.refused(Lane::Direct, Refusal::Busy);
        Err(Failure::new(TURBO_E_BUSY, 0, busy))
    }

    /// Non-blocking bulk acquisition for `AnalyzeStream`: yields to queued
    /// `Priority::Interactive` callers up to [`MAX_INTERACTIVE_BURST`] grants,
    /// then claims one slot so background ingest never starves.
    pub(crate) fn try_take_bulk(self: &Arc<Loaded>) -> api::Result<Held> {
        let mut g = self.pool.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.idle.is_empty() {
            return Err(Failure::new(
                TURBO_E_BUSY,
                0,
                format!("all {} sessions of the model are held", self.slots.len()),
            ));
        }
        if !g.interactive_q.is_empty() && g.interactive_streak < MAX_INTERACTIVE_BURST {
            g.bulk_deferred_until = Some(Instant::now() + BULK_DEFER_LEASE);
            g.wake_next(Instant::now());
            return Err(Failure::new(TURBO_E_BUSY, 0, "yielding session to interactive priority lane"));
        }
        let index = g.idle.pop().expect("checked non-empty");
        g.interactive_streak = 0;
        g.bulk_deferred_until = None;
        // The stream reports the batch's wait itself, from its oldest
        // document's current attempt; a busy answer here is one poll of many.
        Ok(self.grant(index, Lane::Bulk, None))
    }

    /// Acquires a session immediately when `priority` is `None`, or through the
    /// bounded two-lane async priority queue when `Some(priority)` is given.
    pub(crate) async fn take_or_acquire_async(
        self: &Arc<Loaded>,
        priority: Option<Priority>,
        deadline: &Deadline,
    ) -> api::Result<Held> {
        match priority {
            Some(p) => self.acquire_async(p, deadline).await,
            None => {
                self.alive_before_exec(deadline, Lane::Direct)?;
                self.take()
            }
        }
    }

    /// Queues in `priority` until a session is granted or `deadline` expires,
    /// without holding a Tokio blocking thread while waiting. Refuses with
    /// `TURBO_E_BUSY` immediately when [`MAX_QUEUE_DEPTH`] is reached.
    pub(crate) async fn acquire_async(
        self: &Arc<Loaded>,
        priority: Priority,
        deadline: &Deadline,
    ) -> api::Result<Held> {
        self.acquire_counted(priority, deadline, true).await
    }

    /// [`Self::acquire_async`] for a batch of calls (`crate::batching`):
    /// it waits as long as it takes, and the batcher reports each call's
    /// wait itself, from the call's arrival.
    pub(crate) async fn acquire_for_batch(self: &Arc<Loaded>, priority: Priority) -> api::Result<Held> {
        self.acquire_counted(priority, &Deadline::none(), false).await
    }

    async fn acquire_counted(
        self: &Arc<Loaded>,
        priority: Priority,
        deadline: &Deadline,
        own_wait: bool,
    ) -> api::Result<Held> {
        let (lane, asked) = (Lane::from(priority), Instant::now());
        let waited = || own_wait.then(|| asked.elapsed());
        self.alive_before_exec(deadline, lane)?;
        let notify = Arc::new(Notify::new());
        let (ticket, mut guard) = {
            let mut g = self.pool.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(index) = g.try_grant_immediate(priority, Instant::now()) {
                return Ok(self.grant(index, lane, waited()));
            }
            let ticket = g.enqueue(priority, Wake::Async(Arc::clone(&notify))).inspect_err(|_| self.busy(lane))?;
            (ticket, TicketGuard { pool: &self.pool, tally: self.tally(), priority, ticket, active: true })
        };

        loop {
            let sleep_dur = {
                let mut g = self.pool.inner.lock().unwrap_or_else(|e| e.into_inner());
                if deadline.is_expired() {
                    g.remove_ticket(priority, ticket);
                    guard.disarm();
                    g.wake_next(Instant::now());
                    drop(g);
                    self.cancelled(lane);
                    return Err(Failure::new(TURBO_E_INVALID_STATE, 0, "gRPC deadline exceeded"));
                }

                let now = Instant::now();
                if let Some(index) = g.try_grant_queued(priority, ticket, now) {
                    guard.disarm();
                    return Ok(self.grant(index, lane, waited()));
                }

                let mut dur = match deadline.stop_at() {
                    Some(stop) => {
                        let tokio_now = tokio::time::Instant::now();
                        if tokio_now >= stop { Duration::ZERO } else { (stop - tokio_now).min(WAIT_SLICE) }
                    }
                    None => WAIT_SLICE,
                };
                if priority == Priority::Interactive
                    && g.interactive_streak >= MAX_INTERACTIVE_BURST
                    && let Some(until) = g.bulk_deferred_until
                    && until > now
                {
                    dur = dur.min(until - now);
                }
                dur
            };

            if sleep_dur.is_zero() {
                tokio::task::yield_now().await;
                continue;
            }
            tokio::select! {
                _ = notify.notified() => {}
                _ = tokio::time::sleep(sleep_dur) => {}
            }
        }
    }

    /// Blocking counterpart of [`Self::acquire_async`] for synchronous worker
    /// threads (`AnalyzeDocumentProgressive`).
    pub(crate) fn acquire_blocking(
        self: &Arc<Loaded>,
        priority: Priority,
        cancel: Option<&AtomicBool>,
    ) -> api::Result<Held> {
        let (index, waited) = self.pool.acquire_blocking(self.tally(), priority, cancel)?;
        Ok(self.grant(index, priority.into(), Some(waited)))
    }
}

impl SessionPool {
    /// Queues the calling thread in `priority` until a session is idle for
    /// it or `cancel` is set (the call's deadline passed, or its caller
    /// went away), and gives the session's index and how long the ask
    /// waited. Refuses with `TURBO_E_BUSY` at once when [`MAX_QUEUE_DEPTH`]
    /// asks are queued. A refusal is counted on `tally`; the grant is the
    /// caller's to count.
    fn acquire_blocking(
        &self,
        tally: Tally<'_>,
        priority: Priority,
        cancel: Option<&AtomicBool>,
    ) -> api::Result<(usize, Duration)> {
        let (lane, asked) = (Lane::from(priority), Instant::now());
        let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
        if is_cancelled() {
            tally.cancelled(lane);
            return Err(Failure::new(TURBO_E_INVALID_STATE, 0, "the client cancelled the stream"));
        }
        let pair = Arc::new((Mutex::new(false), Condvar::new()));
        let (ticket, mut guard) = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(index) = g.try_grant_immediate(priority, Instant::now()) {
                return Ok((index, asked.elapsed()));
            }
            let ticket = g.enqueue(priority, Wake::Sync(Arc::clone(&pair))).inspect_err(|_| tally.busy(lane))?;
            (ticket, TicketGuard { pool: self, tally, priority, ticket, active: true })
        };

        loop {
            let sleep_dur = {
                let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if is_cancelled() {
                    g.remove_ticket(priority, ticket);
                    guard.disarm();
                    g.wake_next(Instant::now());
                    drop(g);
                    tally.cancelled(lane);
                    return Err(Failure::new(TURBO_E_INVALID_STATE, 0, "the client cancelled the stream"));
                }
                let now = Instant::now();
                if let Some(index) = g.try_grant_queued(priority, ticket, now) {
                    guard.disarm();
                    return Ok((index, asked.elapsed()));
                }
                *pair.0.lock().unwrap_or_else(|e| e.into_inner()) = false;
                let mut dur = WAIT_SLICE;
                if priority == Priority::Interactive
                    && g.interactive_streak >= MAX_INTERACTIVE_BURST
                    && let Some(until) = g.bulk_deferred_until
                    && until > now
                {
                    dur = dur.min(until - now);
                }
                dur
            };
            let ready = pair.0.lock().unwrap_or_else(|e| e.into_inner());
            if !*ready {
                let _ = pair.1.wait_timeout(ready, sleep_dur);
            }
        }
    }
}
