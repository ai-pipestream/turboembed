use std::any::{Any, TypeId};
use std::collections::{HashMap, HashSet};
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Instant;

use super::super::{Analyzer, WorkerPool};
use crate::annotate::Step;
use crate::contain::catch_unwind;
use crate::doc::{Document, Status, View};
use crate::error::Error;
use crate::layer::{KeyId, Provenance};

/// What a spawned step sent back: its index, its `compute` wall time, and
/// the output or the panic its `compute` raised. A step with no catch of
/// its own (a hand-written `Step`, an `EvidenceStep`) still sends: the
/// run catches the panic, so the run never waits on a sender that will
/// not come.
pub(super) type StepOutcome = (usize, u64, std::thread::Result<Box<dyn Any + Send>>);

/// What a scan has worked out so far: for each document and step, whether
/// the step can only skip the document. It is empty until a scan first
/// asks, which a run where every layer is made never does. Each scan shares
/// its answers while the required-input predictions hold.
type Seen = Vec<Option<bool>>;

/// The progressive run's mutable bookkeeping: which steps have run, which were reported as
/// skipped for a failure, and, per document, which layer keys were already skipped when the
/// document arrived (`imported`) and which failures and skips since trace to a failure or to one
/// of those (`caused`), each left empty until it has an entry. While `clean`, no document came
/// with a skipped or failed layer and no store has failed, so no input can lack for a cause.
pub(super) struct ProgressiveRun<'a> {
    pub(super) steps: &'a [Arc<dyn Step>],
    backedge_reads: &'a [Vec<KeyId>],
    topo_steps: Vec<usize>,
    pub(super) stage_of: Vec<usize>,
    producer_of: HashMap<KeyId, usize>,
    pub(super) writes_view: Vec<bool>,
    tx: mpsc::Sender<StepOutcome>,
    pub(super) step_state: Vec<u8>,
    pub(super) deferred_skips: Vec<bool>,
    docs: usize,
    /// Each step's place in stage order, and per document the place of the
    /// step whose failure its result holds (`usize::MAX` while it holds none).
    rank: Vec<usize>,
    failed_at: Vec<usize>,
    caused: Vec<HashSet<KeyId>>,
    pub(super) imported: Vec<HashSet<KeyId>>,
    clean: bool,
}

impl<'a> ProgressiveRun<'a> {
    pub(super) fn new(analyzer: &'a Analyzer, docs: &[Document], tx: mpsc::Sender<StepOutcome>) -> Self {
        let n = analyzer.steps.len();
        let mut stage_of = vec![0usize; n];
        let mut topo_steps = Vec::with_capacity(n);
        for (stage_idx, stage) in analyzer.stages.iter().enumerate() {
            for &step_ix in stage {
                stage_of[step_ix] = stage_idx;
                topo_steps.push(step_ix);
            }
        }
        let mut producer_of: HashMap<KeyId, usize> = HashMap::new();
        for (i, step) in analyzer.steps.iter().enumerate() {
            for w in step.writes() {
                producer_of.insert(w, i);
            }
        }
        // Steps that write a `View` must not run concurrently with other
        // steps that read or write views: `Document::add` assigns `ViewId`s
        // sequentially by insertion order.
        let view_ty = TypeId::of::<View>();
        let writes_view = analyzer.steps.iter().map(|st| st.writes().iter().any(|k| k.ty == view_ty)).collect();
        let clean = docs.iter().all(|d| d.entries.iter().all(|e| matches!(e.status, Status::Complete)));
        let mut rank = vec![0; n];
        for (at, &i) in topo_steps.iter().enumerate() {
            rank[i] = at;
        }
        ProgressiveRun {
            steps: &analyzer.steps,
            backedge_reads: &analyzer.backedge_reads,
            topo_steps,
            stage_of,
            producer_of,
            writes_view,
            tx,
            step_state: vec![0u8; n],
            deferred_skips: vec![false; n],
            docs: docs.len(),
            rank,
            failed_at: vec![usize::MAX; docs.len()],
            caused: Vec::new(),
            imported: if clean { Vec::new() } else { imported_skips(docs) },
            clean,
        }
    }

    /// Whether every producer of the step's reads has run or sits no
    /// earlier than the step itself.
    fn deps_ready(&self, i: usize) -> bool {
        self.steps[i].reads().iter().all(|r| {
            self.producer_of.get(r).is_none_or(|&p| self.stage_of[p] >= self.stage_of[i] || self.step_state[p] == 2)
        })
    }

    /// Whether a required input is unavailable to the document: it failed,
    /// its skip came with the document or traces to a cause, or its
    /// producer is itself skipped for the failure or can only skip the
    /// document for one. A layer the document has stays as it is; a
    /// decline a healthy step stored mid-run does not count. The scans
    /// before a step stores and the record after it ask this one
    /// question, so a step is stopped alike whichever completes first.
    /// `seen` is what the scan at hand has worked out.
    fn lacking(&self, d: &Document, i: usize, rk: KeyId, seen: &mut Seen) -> bool {
        match d.status(rk) {
            Some(Status::Failed(_)) => true,
            Some(Status::Skipped(_)) => {
                [&self.imported, &self.caused].iter().any(|v| v.get(i).is_some_and(|s| s.contains(&rk)))
            }
            Some(Status::Complete) => false,
            None => self.producer_of.get(&rk).is_some_and(|&p| self.deferred_skips[p] || self.will_skip(d, i, p, seen)),
        }
    }

    fn earlier_input(&self, read: KeyId, step: usize) -> bool {
        self.producer_of.get(&read).is_none_or(|&p| self.stage_of[p] < self.stage_of[step])
    }

    /// Whether step `p`, not yet stored, can only store a skip on the
    /// document: a required input made at an earlier stage is unavailable
    /// there. What it would write is then as lost as that input, though
    /// the step still runs for other documents. The answer is kept in
    /// `seen`, so a step that many paths lead to is worked out once.
    fn will_skip(&self, d: &Document, i: usize, p: usize, seen: &mut Seen) -> bool {
        if seen.is_empty() {
            seen.resize(self.docs * self.steps.len(), None);
        }
        let at = i * self.steps.len() + p;
        if let Some(known) = seen[at] {
            return known;
        }
        let step = &self.steps[p];
        let skips = self.step_state[p] != 2
            && (step.reads().into_iter().zip(step.required()))
                .any(|(r, req)| req && self.earlier_input(r, p) && self.lacking(d, i, r, seen));
        seen[at] = Some(skips);
        skips
    }

    /// Spawns every step whose reads are all made, in topological order,
    /// unless the run was cancelled. View-writing steps run one at a time,
    /// after every earlier view writer.
    pub(super) fn spawn_ready<'sc, 'env>(
        &mut self,
        scope: &'sc std::thread::Scope<'sc, 'env>,
        cancel: &AtomicBool,
        docs: &[Document],
        inflight: &mut usize,
        view_inflight: &mut bool,
    ) where
        'a: 'env,
    {
        if cancel.load(Ordering::Relaxed) {
            return;
        }
        let mut to_spawn = Vec::new();
        for (pos, &i) in self.topo_steps.iter().enumerate() {
            if self.step_state[i] != 0 {
                continue;
            }
            if !self.deps_ready(i) {
                continue;
            }
            if self.writes_view[i] {
                let earlier_views_done =
                    self.topo_steps[..pos].iter().all(|&prev| !self.writes_view[prev] || self.step_state[prev] == 2);
                if !earlier_views_done || *inflight > 0 || !to_spawn.is_empty() {
                    break;
                }
            }
            if *view_inflight {
                break;
            }
            to_spawn.push(i);
            if self.writes_view[i] {
                *view_inflight = true;
                break;
            }
        }
        if to_spawn.is_empty() {
            return;
        }
        let snapshot: Arc<[Document]> = Arc::from(docs.to_vec());
        let pooled = WorkerPool::in_worker_thread();
        for i in to_spawn {
            self.step_state[i] = 1;
            *inflight += 1;
            let tx = self.tx.clone();
            let mut snap = Arc::clone(&snapshot);
            let hidden = &self.backedge_reads[i];
            let step = Arc::clone(&self.steps[i]);
            scope.spawn(move || {
                WorkerPool::inherit_worker_thread(pooled);
                let start = Instant::now();
                if !hidden.is_empty() {
                    for doc in Arc::make_mut(&mut snap) {
                        doc.take_entries(hidden);
                    }
                }
                let out = catch_unwind(AssertUnwindSafe(|| step.compute(&snap)));
                let duration_us = start.elapsed().as_micros() as u64;
                let _ = tx.send((i, duration_us, out));
            });
        }
    }

    /// Stores a step's outputs (computing first when `out` is `None`) while
    /// hiding any later-stage optional reads so provenance matches `compute`.
    pub(super) fn store_step(
        &self,
        index: usize,
        out: Option<Box<dyn Any + Send>>,
        docs: &mut [Document],
        status: &mut [Result<(), Error>],
    ) {
        let step = &self.steps[index];
        let hidden = &self.backedge_reads[index];
        let removed: Vec<_> =
            if hidden.is_empty() { Vec::new() } else { docs.iter_mut().map(|doc| doc.hide_entries(hidden)).collect() };
        let out = out.unwrap_or_else(|| step.compute(docs));
        step.store(out, docs, status);
        for (doc, entries) in docs.iter_mut().zip(removed) {
            doc.unhide_entries(entries);
        }
    }

    /// Names the unstarted steps this failure stops: each that can run on no
    /// document, lacking a required input on every one, with this failure
    /// stopping it on at least one. The writes of each step the failure
    /// stops on a document join `lost` there, for the steps behind it,
    /// named or not; a named step is marked as skipped for the failure.
    pub(super) fn stopped_dependents(&mut self, docs: &[Document], lost: &mut [Vec<KeyId>]) -> Vec<&'static str> {
        let mut named = Vec::new();
        let seen = &mut Seen::new();
        for &dep_ix in &self.topo_steps {
            if self.step_state[dep_ix] != 0 || self.deferred_skips[dep_ix] {
                continue;
            }
            let req_reads: Vec<KeyId> = self.steps[dep_ix]
                .reads()
                .into_iter()
                .zip(self.steps[dep_ix].required())
                .filter(|&(_, req)| req)
                .map(|(k, _)| k)
                .collect();
            let all_blocked =
                docs.iter().enumerate().all(|(i, d)| req_reads.iter().any(|&rk| self.lacking(d, i, rk, seen)));
            let stopped: Vec<bool> = docs
                .iter()
                .enumerate()
                .zip(&mut *lost)
                .map(|((i, d), lost)| req_reads.iter().any(|&rk| lost.contains(&rk) && self.lacking(d, i, rk, seen)))
                .collect();
            // What the failure stops the step from writing is lost to the
            // steps behind it, whether the step is named or still runs on
            // other documents.
            let dep_writes = self.steps[dep_ix].writes();
            for (lost, _) in lost.iter_mut().zip(&stopped).filter(|&(_, &stopped)| stopped) {
                lost.extend(dep_writes.iter().copied());
            }
            if all_blocked && stopped.contains(&true) {
                self.deferred_skips[dep_ix] = true;
                // With required inputs in stage order, all_blocked already
                // implies will_skip on every document. An unvalidated plan
                // can name a skip through a read that will_skip excluded.
                if req_reads.iter().any(|&r| !self.earlier_input(r, dep_ix)) {
                    seen.clear();
                }
                named.push(self.steps[dep_ix].id());
            }
        }
        named
    }

    /// Stores the skips of each step named as skipped for a failure once the
    /// steps that make its other inputs have settled, in topological order,
    /// so what its records name is on the document: now, or with the event
    /// that settles the last of them. Each document lacks one of its inputs
    /// for good, so a named step runs on none and has no event of its own;
    /// what its store gives, a skip refused by a layer that came with the
    /// document, is the documents' alone. A cancelled run stores no more of
    /// them: the flag is read before each step, and the store before it may
    /// set it.
    pub(super) fn settle(&mut self, cancel: &AtomicBool, docs: &mut [Document], status: &mut [Result<(), Error>]) {
        for at in 0..self.topo_steps.len() {
            let dep_ix = self.topo_steps[at];
            let marked = self.step_state[dep_ix] == 0 && self.deferred_skips[dep_ix];
            if !marked || cancel.load(Ordering::Relaxed) || !self.deps_ready(dep_ix) {
                continue;
            }
            self.step_state[dep_ix] = 2;
            let step = Arc::clone(&self.steps[dep_ix]);
            let mut stored: Vec<Result<(), Error>> = (0..docs.len()).map(|_| Ok(())).collect();
            self.store_step(dep_ix, None, docs, &mut stored);
            mark_stored(docs, &step.writes());
            self.record_causes(step.as_ref(), &stored, docs);
            self.keep_first_failure(dep_ix, status, stored);
        }
    }

    /// Keeps each document's first failure in stage order, the one the
    /// staged and pooled runs give, whichever step completes first.
    pub(super) fn keep_first_failure(
        &mut self,
        step: usize,
        status: &mut [Result<(), Error>],
        stored: impl IntoIterator<Item = Result<(), Error>>,
    ) {
        let rank = self.rank[step];
        for ((first, at), this) in status.iter_mut().zip(&mut self.failed_at).zip(stored) {
            if this.is_err() && rank < *at {
                *first = this;
                *at = rank;
            }
        }
    }

    /// Records which of the skips a step stored trace to a cause, for the
    /// failure scans to come; a failed layer says so itself. Every skip
    /// does when the step's store failed on any document. A skip does too
    /// on a document that lacks a required input of the step: it traces to
    /// what that input was lost to, a failure or a skip the document came
    /// with. A step named as skipped for a failure lacks one on every
    /// document. A decline on a document that has all the step requires
    /// is the document's alone.
    pub(super) fn record_causes(&mut self, step: &dyn Step, stored: &[Result<(), Error>], docs: &[Document]) {
        let failed_any = stored.iter().any(Result::is_err);
        self.clean &= !failed_any;
        if self.clean {
            return;
        }
        let (reads, reqs, writes) = (step.reads(), step.required(), step.writes());
        let seen = &mut Seen::new();
        for (i, doc) in docs.iter().enumerate() {
            if !failed_any && !reads.iter().zip(&reqs).any(|(&r, &req)| req && self.lacking(doc, i, r, seen)) {
                continue;
            }
            for &k in &writes {
                if matches!(doc.status(k), Some(Status::Skipped(_))) {
                    self.caused.resize_with(self.docs, HashSet::new);
                    self.caused[i].insert(k);
                }
            }
        }
    }
}

/// The layer keys each document carried in already skipped. An imported
/// skip blocks a step for a reason of its own, like a failure; it is not a
/// decline the run stored.
fn imported_skips(docs: &[Document]) -> Vec<HashSet<KeyId>> {
    docs.iter()
        .map(|doc| {
            doc.entries
                .iter()
                .filter(|entry| matches!(entry.status, Status::Skipped(_)))
                .map(|entry| entry.key)
                .collect()
        })
        .collect()
}

/// Marks what a step's store left under the keys it writes as the
/// pipeline's own, on every document.
pub(super) fn mark_stored(docs: &mut [Document], written: &[KeyId]) {
    for doc in docs.iter_mut() {
        for &w in written {
            doc.mark_pipeline_stored(w);
        }
    }
}

/// Turns a step's `compute` panic into every document's error for the
/// step, as the DAG scheduler's catch does for the same step on a pool
/// worker: each written key the document does not have is failed with the
/// step's provenance, and the step's store result is the error on every
/// document, so the failure cascades to its dependents exactly like a
/// store that failed on the whole batch.
pub(super) fn fail_panicked_step(
    step: &dyn Step,
    panic: Box<dyn Any + Send>,
    docs: &mut [Document],
    stored: &mut [Result<(), Error>],
) {
    let err = crate::predicate::panicked(step.id(), panic);
    let written = step.writes();
    for (doc, status) in docs.iter_mut().zip(stored) {
        for &w in &written {
            if !doc.has(w) {
                let _ = doc.fail(w, err.clone(), Provenance::by(step.id()));
            }
        }
        *status = Err(err.clone());
    }
}
