//! Dynamic batching of concurrent `ModelInfer` calls (docs/grpc.md,
//! Request batching). A model with a `max_queue_delay` gathers the embed
//! or rerank calls that ask for the same thing into one device batch: the
//! oldest waits at most the delay for others, the batch takes one session
//! in its priority lane, runs once, and every call answers with its own
//! rows. A call's answer is what it would have been alone.
//!
//! Calls join only within their lane, so an interactive call is never
//! held for bulk rows, and a call whose deadline falls inside the window
//! ends the wait at once. With no delay configured nothing here runs.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use tokio::sync::{Notify, oneshot};
use tokio::time::Instant;
use turbo::{TURBO_TASK_EMBED, TURBO_TASK_RERANK};

use crate::api::{self, Failure, TURBO_E_BUSY, TURBO_E_INTERNAL, TURBO_E_INVALID_STATE};
use crate::config::{BatchingConfig, DEFAULT_MAX_QUEUED_ROWS};
use crate::deadline::Deadline;
use crate::infer::{self, Rows};
use crate::infer_outputs::Coded;
use crate::metrics::{Lane, Refusal};
use crate::priority::Priority;
use crate::proto::{ModelInferRequest, ModelInferResponse};
use crate::state::{Loaded, Served};

mod run;
#[cfg(test)]
mod tests;

/// What a queued call is told: its answer, or its failure.
pub(crate) type Answer = api::Result<ModelInferResponse>;

/// What calls must share to join one batch, beyond their model and its
/// load: the lane and every option of the write. A call's embed options
/// are `turbo_embed_options` fields 1 to 7 in order; a rerank call's are
/// `turbo_rerank_options` fields 1 to 3, the rest 0.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    interactive: bool,
    opts: [u32; 7],
}

impl Key {
    /// The lane the batch asks for its session in. A call with no
    /// `x-turbo-priority` waits with the bulk ones.
    fn priority(&self) -> Priority {
        if self.interactive { Priority::Interactive } else { Priority::Bulk }
    }
}

/// One queued call.
pub(crate) struct Member {
    pub(crate) req: ModelInferRequest,
    pub(crate) coded: Option<Coded>,
    rows: usize,
    arrived: Instant,
    /// Wall time of `arrived`, so the dispatcher can close the queue span
    /// at the moment the session grant starts.
    arrived_unix_ns: u64,
    deadline: Deadline,
    reply: oneshot::Sender<Answer>,
    pub(crate) span: Option<crate::otel::SpanParent>,
}

impl Member {
    /// Whether anyone still waits for this call's answer.
    fn alive(&self) -> bool {
        !self.reply.is_closed() && !self.deadline.is_expired()
    }
}

struct Group {
    members: VecDeque<Member>,
    rows: usize,
    /// Wakes the group's dispatcher when a call joins.
    wake: Arc<Notify>,
}

/// What became of a call handed to the queue.
enum Pushed {
    /// It joined a group whose dispatcher is running.
    Joined,
    /// It started a group, which needs a dispatcher woken through this.
    New(Arc<Notify>),
    /// The queue is at its row cap: the call was not queued.
    Full,
}

#[derive(Default)]
struct Queue {
    groups: HashMap<Key, Group>,
    rows: usize,
}

impl Queue {
    /// Drops every queued call nobody waits for any more, whichever group
    /// holds it. A group left empty stays for its dispatcher to forget.
    fn drop_dead(&mut self, mut cancelled: impl FnMut(Lane)) {
        let mut gone = 0;
        for (key, g) in &mut self.groups {
            let rows = g.rows;
            g.members.retain(|m| {
                let alive = m.alive();
                if !alive {
                    g.rows -= m.rows;
                    cancelled(key.priority().into());
                }
                alive
            });
            gone += rows - g.rows;
        }
        self.rows -= gone;
    }
}

/// One loaded model's batching queue.
pub(crate) struct Batcher {
    delay: Duration,
    /// Ascending, each at most `limit`.
    preferred: Vec<usize>,
    max_queued_rows: usize,
    /// The session's `max_batch`: no batch holds more rows.
    limit: usize,
    queue: Mutex<Queue>,
}

impl Batcher {
    /// The batcher of a model whose sessions take `limit` rows, or None
    /// when its settings ask for none: no entry, a delay of 0, or sessions
    /// of one row, which nothing can join.
    pub(crate) fn new(cfg: Option<&BatchingConfig>, limit: u32) -> Option<Batcher> {
        let cfg = cfg.filter(|c| c.max_queue_delay_us > 0 && limit > 1)?;
        let limit = limit as usize;
        let cap = if cfg.max_queued_rows == 0 { DEFAULT_MAX_QUEUED_ROWS } else { cfg.max_queued_rows };
        Some(Batcher {
            delay: Duration::from_micros(cfg.max_queue_delay_us.into()),
            preferred: cfg.preferred_batch_sizes.iter().map(|&p| p as usize).filter(|&p| p <= limit).collect(),
            // One call of `limit` rows always fits an empty queue.
            max_queued_rows: (cap as usize).max(limit),
            limit,
            queue: Mutex::default(),
        })
    }

    /// The rows queued and not yet sealed into a batch.
    pub(crate) fn queued_rows(&self) -> usize {
        self.lock().rows
    }

    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Queues `member` under `key`, or drops it when the queue is full.
    /// Before a full queue refuses, the calls nobody waits for any more
    /// give up their rows: the cap is on rows that wait, and a caller
    /// that timed out behind a held session waits for nothing. Report each
    /// cancellation under the lock so the counts are visible with the room.
    fn push(&self, key: &Key, member: Member, cancelled: impl FnMut(Lane)) -> Pushed {
        let mut q = self.lock();
        if q.rows + member.rows > self.max_queued_rows {
            q.drop_dead(cancelled);
            if q.rows + member.rows > self.max_queued_rows {
                return Pushed::Full;
            }
        }
        q.rows += member.rows;
        if let Some(g) = q.groups.get_mut(key) {
            g.rows += member.rows;
            g.members.push_back(member);
            g.wake.notify_one();
            return Pushed::Joined;
        }
        let wake = Arc::new(Notify::new());
        let group = Group { rows: member.rows, members: VecDeque::from([member]), wake: wake.clone() };
        q.groups.insert(key.clone(), group);
        Pushed::New(wake)
    }

    /// When the group's next batch should ask for its session: now, when
    /// it is full or a queued call's deadline falls inside the window;
    /// else when its oldest call has waited the delay. None once the
    /// group is empty, which also forgets it.
    fn fire_at(&self, key: &Key, now: Instant) -> Option<Instant> {
        let mut q = self.lock();
        if q.groups.get(key)?.members.is_empty() {
            q.groups.remove(key);
            return None;
        }
        let g = &q.groups[key];
        let window = g.members[0].arrived + self.delay;
        let full = self.preferred.last().copied().unwrap_or(self.limit);
        let pressed = g.members.iter().any(|m| m.deadline.stop_at().is_some_and(|at| at < window));
        Some(if g.rows >= full || pressed { now } else { window })
    }

    /// Takes the group's next batch: its oldest calls, whole, up to the
    /// row limit, cut to the largest preferred size they reach when there
    /// are preferred sizes. Calls nobody waits for any more are dropped
    /// and counted in their own lane before the queue lock is released.
    fn seal(&self, key: &Key, mut cancelled: impl FnMut(Lane)) -> Vec<Member> {
        let mut q = self.lock();
        let Some(g) = q.groups.get_mut(key) else { return Vec::new() };
        let (mut taken, mut rows, mut gone) = (Vec::new(), 0, 0);
        while let Some(m) = g.members.front() {
            if m.alive() && rows + m.rows > self.limit {
                break;
            }
            let m = g.members.pop_front().expect("checked");
            gone += m.rows;
            if m.alive() {
                rows += m.rows;
                taken.push(m);
            } else {
                cancelled(key.priority().into());
            }
        }
        // The longest run of whole calls whose rows come to a preferred
        // size; when none does, every call taken runs.
        if taken.len() > 1 && !self.preferred.is_empty() {
            let sums: Vec<usize> = taken
                .iter()
                .scan(0, |sum, m| {
                    *sum += m.rows;
                    Some(*sum)
                })
                .collect();
            if let Some(keep) = sums.iter().rposition(|s| self.preferred.contains(s)) {
                for m in taken.drain(keep + 1..).rev() {
                    gone -= m.rows;
                    g.members.push_front(m);
                }
            }
        }
        g.rows -= gone;
        q.rows -= gone;
        taken
    }
}

/// What an admitted call brings to its batch: the group it joins, its row
/// count, and any outputs coded from the shared F32 run.
pub(crate) struct Joins {
    key: Key,
    rows: usize,
    coded: Option<Coded>,
}

/// Whether `req` may join a batch of `loaded`'s, and then its group, its
/// row count and any coded output layout. Text rows and rerank pairs
/// join, requests naming `vectors_int8` or `vectors_ubinary` included:
/// their run is F32, so they share a batch with plain F32 calls of the
/// same options and code their own rows afterwards. Token rows, a
/// single-output request carrying its own `int8_ranges` table for the
/// write, and a request the unbatched path would refuse run alone so they
/// are handled there in the same words.
pub(crate) fn admits(loaded: &Loaded, req: &ModelInferRequest, priority: Option<Priority>) -> Option<Joins> {
    admits_for(loaded.batcher.as_ref()?, loaded.task, req, priority)
}

fn admits_for(batcher: &Batcher, task: u32, req: &ModelInferRequest, priority: Option<Priority>) -> Option<Joins> {
    let (opts, rows, coded) = match task {
        TURBO_TASK_EMBED => {
            let plan = infer::plan(req).ok()?;
            let Rows::Texts(texts, _) = &plan.rows else { return None };
            // A single-output write carrying its own int8_ranges table runs alone.
            if plan.int8_ranges.is_some() {
                return None;
            }
            // `layers` and `layer_alone` are 0 in every ModelInfer write.
            let o = plan.opts;
            let opts = [o.truncate, o.max_tokens, o.prompt_role, o.normalize, o.pooling, o.output_dim, o.quantization];
            (opts, texts.len(), plan.coded)
        }
        TURBO_TASK_RERANK => {
            let (pairs, o) = crate::tasks::rerank_request(req).ok()?;
            ([o.query_tokens, o.max_tokens, o.stride, 0, 0, 0, 0], pairs.len(), None)
        }
        _ => return None,
    };
    let key = Key { interactive: priority == Some(Priority::Interactive), opts };
    (1..=batcher.limit).contains(&rows).then_some(Joins { key, rows, coded })
}

/// Queues an admitted call and waits for its answer. A full queue
/// refuses it `TURBO_E_BUSY` at once; its own deadline ends its wait.
pub(crate) async fn submit(
    served: &Arc<Served>,
    loaded: &Arc<Loaded>,
    Joins { key, rows, coded }: Joins,
    req: ModelInferRequest,
    deadline: &Deadline,
    span: Option<crate::otel::SpanParent>,
) -> Answer {
    let batcher =
        loaded.batcher.as_ref().ok_or_else(|| Failure::new(TURBO_E_INTERNAL, 0, "the model has no batcher"))?;
    let lane = Lane::from(key.priority());
    let (reply, answer) = oneshot::channel();
    let member = Member {
        req,
        coded,
        rows,
        arrived: Instant::now(),
        arrived_unix_ns: crate::otel::now_unix_ns(),
        deadline: deadline.clone(),
        reply,
        span,
    };
    match batcher.push(&key, member, |lane| loaded.cancelled(lane)) {
        Pushed::New(wake) => drop(tokio::spawn(dispatch(served.clone(), loaded.clone(), key, wake))),
        Pushed::Joined => {}
        Pushed::Full => {
            loaded.series.refused(lane, Refusal::Busy);
            let cap = batcher.max_queued_rows;
            return Err(Failure::new(TURBO_E_BUSY, 0, format!("the model's batching queue is at its {cap} rows")));
        }
    }
    let expired = async {
        match deadline.stop_at() {
            Some(at) => tokio::time::sleep_until(at).await,
            None => std::future::pending().await,
        }
    };
    tokio::select! {
        answer = answer => {
            answer.unwrap_or_else(|_| Err(Failure::new(TURBO_E_INTERNAL, 0, "the call's batch ended with no answer")))
        }
        _ = expired => Err(Failure::new(TURBO_E_INVALID_STATE, 0, "gRPC deadline exceeded")),
    }
}

/// Queue wait runs from arrival until the session grant starts. The grant
/// itself is the session span. A call that arrived during the grant has
/// no queue time of its own.
fn note_batch_waits(members: &[Member], session_start_ns: u64, session_end_ns: u64) {
    for member in members {
        let Some(span) = &member.span else { continue };
        let queue_end = session_start_ns.max(member.arrived_unix_ns);
        span.record("priority_queue_wait", member.arrived_unix_ns, queue_end);
        let grant_start = session_start_ns.max(member.arrived_unix_ns);
        span.record("session_acquire", grant_start, session_end_ns.max(grant_start));
    }
}

/// One group's dispatcher: forms the group's batches until it is empty.
/// Each batch waits for its window, then for a session in the group's
/// lane, and runs on a blocking thread while the next one forms, so a
/// model with several sessions runs several batches at once.
async fn dispatch(served: Arc<Served>, loaded: Arc<Loaded>, key: Key, wake: Arc<Notify>) {
    let Some(batcher) = loaded.batcher.as_ref() else { return };
    let lane = Lane::from(key.priority());
    loop {
        loop {
            let now = Instant::now();
            match batcher.fire_at(&key, now) {
                None => return,
                Some(at) if at <= now => break,
                Some(at) => tokio::select! {
                    _ = wake.notified() => {}
                    _ = tokio::time::sleep_until(at) => {}
                },
            }
        }
        // Calls that join while the batch waits for its session ride
        // along: the batch is sealed only once it has one.
        let session_start_ns = crate::otel::now_unix_ns();
        let held = loaded.acquire_for_batch(key.priority()).await;
        let session_end_ns = crate::otel::now_unix_ns();
        let members = batcher.seal(&key, |lane| loaded.cancelled(lane));
        note_batch_waits(&members, session_start_ns, session_end_ns);
        let held = match held {
            Ok(held) => held,
            Err(f) => {
                for m in members {
                    let _ = m.reply.send(Err(f.clone()));
                }
                continue;
            }
        };
        if members.is_empty() {
            continue;
        }
        for m in &members {
            loaded.series.waited(lane, m.arrived.elapsed());
        }
        loaded.series.joined(members.len());
        let (served, loaded) = (served.clone(), loaded.clone());
        drop(tokio::task::spawn_blocking(move || run::batch(&served, &loaded, held, members)));
    }
}
