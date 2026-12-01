use std::any::{Any, TypeId};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Instant;

use super::{Analyzer, WorkerPool};
use crate::annotate::Step;
use crate::doc::{Document, Status, View};
use crate::error::Error;
use crate::layer::KeyId;

/// Timing and output inventory for a single completed [`Step`](crate::annotate::Step) in
/// [`Analyzer::run_progressive`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepTiming {
    /// Static step identifier (`Annotator::ID`).
    pub step_id: &'static str,
    /// Topological stage index (`0..stages.len()`).
    pub stage: usize,
    /// Wall-clock execution time of `Step::compute` in microseconds.
    pub duration_us: u64,
    /// Layer keys written (or marked skipped/failed) by this step.
    pub written: Vec<KeyId>,
}

/// Incremental callback payload emitted by [`Analyzer::run_progressive`] as each
/// step in the DAG completes.
pub struct StepEvent<'a> {
    /// Step identity, stage, execution duration, and written layer keys.
    pub timing: StepTiming,
    /// Current document slice after storing this step's outputs (and any
    /// cascaded `Status::Skipped` dependent outputs whose producers have
    /// settled, so their provenance references are present).
    pub docs: &'a [Document],
    /// First error this step's store gave across the batch, if the step
    /// failed: a failed annotation's, or the refusal of a store that left
    /// the layer as it was.
    pub failure: Option<Error>,
    /// Downstream step IDs whose required inputs were unavailable on every
    /// document and that this step's failure stopped on at least one of
    /// them. A reported step can still await another input producer before
    /// storing its skipped outputs; it has no event of its own, then or
    /// later.
    pub skipped_dependents: Vec<&'static str>,
}

impl std::fmt::Debug for StepEvent<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StepEvent")
            .field("timing", &self.timing)
            .field("docs_len", &self.docs.len())
            .field("failure", &self.failure)
            .field("skipped_dependents", &self.skipped_dependents)
            .finish()
    }
}

/// The outcome channel payload of one finished step: its index, its
/// measured duration, and its computed outputs.
type StepOutcome = (usize, u64, Box<dyn Any + Send>);

impl Analyzer {
    /// Executes the pipeline DAG progressively over `docs`, spawning ready
    /// steps in parallel on `std::thread::scope` and invoking `on_step` on the
    /// caller thread as soon as each individual step finishes (without waiting
    /// for slower sibling steps in the same stage).
    ///
    /// When a step completes:
    /// 1. Its outputs are stored onto `docs` immediately.
    /// 2. If its store gave an error on any document, each unstarted
    ///    downstream step that can run on no document, and that the error
    ///    stops on at least one of them, has its ID reported in
    ///    [`StepEvent::skipped_dependents`]. One document's failure is enough
    ///    when every other document lacks a required input for a reason of
    ///    its own: it failed, it came with the document skipped, or its
    ///    skip traces to one of the two. A decline a healthy step stored on
    ///    a document that had all it reads does not
    ///    count, and a step that needs such a decline to be stopped on every
    ///    document is not reported: it runs on none and stores its skips
    ///    with an event of its own. A step reported this way is never run
    ///    and has no event of its own. Its outputs are marked
    ///    `Status::Skipped` once the steps that make its other inputs have
    ///    settled: before this event, or before the event that settles the
    ///    last of them, so graph snapshots never name a producer's
    ///    still-absent outputs. An output that came with the document keeps
    ///    the status it came with.
    /// 3. `on_step` is invoked with the [`StepEvent`].
    /// 4. If `cancel` is not set, any downstream steps whose `reads()` are now
    ///    satisfied are spawned immediately.
    ///
    /// Setting `cancel` to `true` stops any unstarted steps from being spawned,
    /// and the outputs of a step reported as skipped from being stored: the
    /// flag is read before each such step, so one set while the first of two
    /// is stored leaves the second unstored.
    /// When all steps complete without cancellation, each document's layer
    /// entries are placed in canonical stage order so the final [`Document`]s
    /// match [`Analyzer::run`] identically.
    pub fn run_progressive<F>(
        &self,
        docs: &mut [Document],
        cancel: &AtomicBool,
        mut on_step: F,
    ) -> Vec<Result<(), Error>>
    where
        F: FnMut(StepEvent<'_>),
    {
        let mut status: Vec<Result<(), Error>> = (0..docs.len()).map(|_| Ok(())).collect();
        if self.steps.is_empty() || cancel.load(Ordering::Relaxed) {
            return status;
        }

        let (tx, rx) = mpsc::channel::<StepOutcome>();
        let mut run = ProgressiveRun::new(self, docs, tx);
        std::thread::scope(|s| {
            let mut inflight = 0usize;
            let mut view_step_inflight = false;
            run.spawn_ready(s, cancel, docs, &mut inflight, &mut view_step_inflight);

            // What each document's store gave for the step at hand: one
            // vector for the run, refilled for every step.
            let mut stored: Vec<Result<(), Error>> = Vec::with_capacity(docs.len());
            while inflight > 0 {
                let (step_ix, duration_us, out) = rx.recv().expect("sender held while inflight > 0");
                inflight -= 1;
                if run.writes_view[step_ix] {
                    view_step_inflight = false;
                }
                run.step_state[step_ix] = 2;
                let step = Arc::clone(&run.steps[step_ix]);

                let written = step.writes();
                stored.clear();
                stored.resize_with(docs.len(), || Ok(()));
                step.store(out, docs, &mut stored);
                mark_stored(docs, &written);

                // The step's failure is the first error its store gave. A
                // store that is refused gives one too, though it leaves the
                // layer as it was and no failed status to read.
                debug_assert!(!run.deferred_skips[step_ix], "a step skipped for a failure is never run");
                let failure: Option<Error> = stored.iter().find_map(|s| s.as_ref().err().cloned());
                // What the failure takes from each document: the layers the
                // step writes, where its store gave an error, then those of
                // each step it stops there.
                let mut lost: Vec<Vec<KeyId>> = match failure {
                    Some(_) => stored.iter().map(|s| if s.is_err() { written.clone() } else { Vec::new() }).collect(),
                    None => Vec::new(),
                };
                run.record_causes(step.as_ref(), &stored, docs);
                for (first, this) in status.iter_mut().zip(stored.drain(..)) {
                    if first.is_ok() {
                        *first = this;
                    }
                }

                let skipped_dependents = match failure {
                    Some(_) if !docs.is_empty() => run.stopped_dependents(docs, &mut lost),
                    _ => Vec::new(),
                };
                run.settle(cancel, docs, &mut status);

                let event = StepEvent {
                    timing: StepTiming { step_id: step.id(), stage: run.stage_of[step_ix], duration_us, written },
                    docs,
                    failure,
                    skipped_dependents,
                };
                on_step(event);

                run.spawn_ready(s, cancel, docs, &mut inflight, &mut view_step_inflight);
            }
        });

        if !cancel.load(Ordering::Relaxed) {
            debug_assert!(run.step_state.iter().all(|&s| s == 2), "all steps must complete when not cancelled");
            for doc in docs.iter_mut() {
                doc.entries.sort_by_key(|e| self.order_map.get(&e.key).copied().map_or((0, 0), |pos| (1, pos)));
            }
        }

        status
    }
}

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
struct ProgressiveRun<'a> {
    steps: &'a [Arc<dyn Step>],
    topo_steps: Vec<usize>,
    stage_of: Vec<usize>,
    producer_of: HashMap<KeyId, usize>,
    writes_view: Vec<bool>,
    tx: mpsc::Sender<StepOutcome>,
    step_state: Vec<u8>,
    deferred_skips: Vec<bool>,
    docs: usize,
    caused: Vec<HashSet<KeyId>>,
    imported: Vec<HashSet<KeyId>>,
    clean: bool,
}

impl<'a> ProgressiveRun<'a> {
    fn new(analyzer: &'a Analyzer, docs: &[Document], tx: mpsc::Sender<StepOutcome>) -> Self {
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
        ProgressiveRun {
            steps: &analyzer.steps,
            topo_steps,
            stage_of,
            producer_of,
            writes_view,
            tx,
            step_state: vec![0u8; n],
            deferred_skips: vec![false; n],
            docs: docs.len(),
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
    fn spawn_ready<'sc, 'env>(
        &mut self,
        scope: &'sc std::thread::Scope<'sc, 'env>,
        cancel: &AtomicBool,
        docs: &[Document],
        inflight: &mut usize,
        view_inflight: &mut bool,
    ) {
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
            let snap = Arc::clone(&snapshot);
            let step = Arc::clone(&self.steps[i]);
            scope.spawn(move || {
                WorkerPool::inherit_worker_thread(pooled);
                let start = Instant::now();
                let out = step.compute(&snap);
                let duration_us = start.elapsed().as_micros() as u64;
                let _ = tx.send((i, duration_us, out));
            });
        }
    }

    /// Names the unstarted steps this failure stops: each that can run on no
    /// document, lacking a required input on every one, with this failure
    /// stopping it on at least one. The writes of each step the failure
    /// stops on a document join `lost` there, for the steps behind it,
    /// named or not; a named step is marked as skipped for the failure.
    fn stopped_dependents(&mut self, docs: &[Document], lost: &mut [Vec<KeyId>]) -> Vec<&'static str> {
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
            // A layer the document has stays as it is. One it has not is
            // lacking for a cause or of its own, as recorded when layers
            // stored.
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
    fn settle(&mut self, cancel: &AtomicBool, docs: &mut [Document], status: &mut [Result<(), Error>]) {
        for at in 0..self.topo_steps.len() {
            let dep_ix = self.topo_steps[at];
            let marked = self.step_state[dep_ix] == 0 && self.deferred_skips[dep_ix];
            if !marked || cancel.load(Ordering::Relaxed) || !self.deps_ready(dep_ix) {
                continue;
            }
            self.step_state[dep_ix] = 2;
            let step = Arc::clone(&self.steps[dep_ix]);
            let dep_out = step.compute(docs);
            let mut stored: Vec<Result<(), Error>> = (0..docs.len()).map(|_| Ok(())).collect();
            step.store(dep_out, docs, &mut stored);
            mark_stored(docs, &step.writes());
            self.record_causes(step.as_ref(), &stored, docs);
            for (first, this) in status.iter_mut().zip(stored) {
                if first.is_ok() {
                    *first = this;
                }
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
    fn record_causes(&mut self, step: &dyn Step, stored: &[Result<(), Error>], docs: &[Document]) {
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
fn mark_stored(docs: &mut [Document], written: &[KeyId]) {
    for doc in docs.iter_mut() {
        for &w in written {
            doc.mark_pipeline_stored(w);
        }
    }
}
