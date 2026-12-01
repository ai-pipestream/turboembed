use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Instant;

use super::{Analyzer, WorkerPool};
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
    /// Downstream step IDs whose required inputs were failed or skipped on all
    /// documents as a result of this step's failure. A reported step can still
    /// await another input producer before storing its skipped outputs; it has
    /// no event of its own, then or later.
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

impl Analyzer {
    /// Executes the pipeline DAG progressively over `docs`, spawning ready
    /// steps in parallel on `std::thread::scope` and invoking `on_step` on the
    /// caller thread as soon as each individual step finishes (without waiting
    /// for slower sibling steps in the same stage).
    ///
    /// When a step completes:
    /// 1. Its outputs are stored onto `docs` immediately.
    /// 2. If its store gave an error on any document, each unstarted
    ///    downstream step that can now run on no document, and that the error
    ///    stops on at least one of them, has its ID reported in
    ///    [`StepEvent::skipped_dependents`]. One document's failure is enough
    ///    when every other document lacks a required input for a reason of
    ///    its own. A step reported this way is never run and has no event of
    ///    its own. Its outputs are marked `Status::Skipped` once the steps
    ///    that make its other inputs have settled: before this event, or
    ///    before the event that settles the last of them, so graph snapshots
    ///    never name a producer's still-absent outputs. An output that came
    ///    with the document keeps the status it came with.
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
        let n = self.steps.len();
        if n == 0 || cancel.load(Ordering::Relaxed) {
            return status;
        }

        let mut stage_of = vec![0usize; n];
        let mut topo_steps = Vec::with_capacity(n);
        for (stage_idx, stage) in self.stages.iter().enumerate() {
            for &step_ix in stage {
                stage_of[step_ix] = stage_idx;
                topo_steps.push(step_ix);
            }
        }

        let mut producer_of: HashMap<KeyId, usize> = HashMap::new();
        for (i, step) in self.steps.iter().enumerate() {
            for w in step.writes() {
                producer_of.insert(w, i);
            }
        }

        // Steps that write a `View` must not run concurrently with other steps
        // that read or write views because `Document::add` assigns `ViewId`s
        // sequentially by insertion order.
        let view_ty = TypeId::of::<View>();
        let writes_view: Vec<bool> = self.steps.iter().map(|st| st.writes().iter().any(|k| k.ty == view_ty)).collect();

        // 0 = unstarted, 1 = running, 2 = done
        let mut step_state = vec![0u8; n];
        let mut deferred_skips = vec![false; n];
        let deps_ready = |i: usize, state: &[u8]| {
            self.steps[i]
                .reads()
                .iter()
                .all(|r| producer_of.get(r).is_none_or(|&p| stage_of[p] >= stage_of[i] || state[p] == 2))
        };

        std::thread::scope(|s| {
            let (tx, rx) = mpsc::channel::<(usize, u64, Box<dyn Any + Send>)>();
            let mut inflight = 0usize;
            let mut view_step_inflight = false;

            let spawn_ready =
                |docs: &[Document], step_state: &mut [u8], inflight: &mut usize, view_step_inflight: &mut bool| {
                    if cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    let mut to_spawn = Vec::new();
                    for (pos, &i) in topo_steps.iter().enumerate() {
                        if step_state[i] != 0 {
                            continue;
                        }
                        if !deps_ready(i, step_state) {
                            continue;
                        }
                        if writes_view[i] {
                            let earlier_views_done =
                                topo_steps[..pos].iter().all(|&prev| !writes_view[prev] || step_state[prev] == 2);
                            if !earlier_views_done || *inflight > 0 || !to_spawn.is_empty() {
                                break;
                            }
                        }
                        if *view_step_inflight {
                            break;
                        }
                        to_spawn.push(i);
                        if writes_view[i] {
                            *view_step_inflight = true;
                            break;
                        }
                    }
                    if to_spawn.is_empty() {
                        return;
                    }
                    let snapshot: Arc<[Document]> = Arc::from(docs.to_vec());
                    let pooled = WorkerPool::in_worker_thread();
                    for i in to_spawn {
                        step_state[i] = 1;
                        *inflight += 1;
                        let tx = tx.clone();
                        let mut snap = Arc::clone(&snapshot);
                        let hidden = &self.backedge_reads[i];
                        let step = &*self.steps[i];
                        s.spawn(move || {
                            WorkerPool::inherit_worker_thread(pooled);
                            let start = Instant::now();
                            if !hidden.is_empty() {
                                for doc in Arc::make_mut(&mut snap) {
                                    doc.take_entries(hidden);
                                }
                            }
                            let out = step.compute(&snap);
                            let duration_us = start.elapsed().as_micros() as u64;
                            let _ = tx.send((i, duration_us, out));
                        });
                    }
                };

            spawn_ready(docs, &mut step_state, &mut inflight, &mut view_step_inflight);

            // What each document's store gave for the step at hand: one
            // vector for the run, refilled for every step.
            let mut stored: Vec<Result<(), Error>> = Vec::with_capacity(docs.len());
            while inflight > 0 {
                let (step_ix, duration_us, out) = rx.recv().expect("sender held while inflight > 0");
                inflight -= 1;
                if writes_view[step_ix] {
                    view_step_inflight = false;
                }
                step_state[step_ix] = 2;

                let written = self.steps[step_ix].writes();
                stored.clear();
                stored.resize_with(docs.len(), || Ok(()));
                self.store_progressive_step(step_ix, Some(out), docs, &mut stored);
                mark_stored(docs, &written);

                // The step's failure is the first error its store gave. A
                // store that is refused gives one too, though it leaves the
                // layer as it was and no failed status to read.
                debug_assert!(!deferred_skips[step_ix], "a step skipped for a failure is never run");
                let failure: Option<Error> = stored.iter().find_map(|s| s.as_ref().err().cloned());
                // What the failure takes from each document: the layers the
                // step writes, where its store gave an error, then those of
                // each step it stops there.
                let mut lost: Vec<Vec<KeyId>> = match failure {
                    Some(_) => stored.iter().map(|s| if s.is_err() { written.clone() } else { Vec::new() }).collect(),
                    None => Vec::new(),
                };
                for (first, this) in status.iter_mut().zip(stored.drain(..)) {
                    if first.is_ok() {
                        *first = this;
                    }
                }

                let mut skipped_dependents = Vec::new();
                if failure.is_some() && !docs.is_empty() {
                    // A step that can run on no document is this step's
                    // dependent when the failure stops it on one of them. A
                    // step whose inputs are all missing for another reason
                    // is not, and is left to its own cause.
                    for &dep_ix in &topo_steps {
                        if step_state[dep_ix] != 0 || deferred_skips[dep_ix] {
                            continue;
                        }
                        let req_reads: Vec<KeyId> = self.steps[dep_ix]
                            .reads()
                            .into_iter()
                            .zip(self.steps[dep_ix].required())
                            .filter(|&(_, req)| req)
                            .map(|(k, _)| k)
                            .collect();
                        // A layer the document has stays as it is. One it
                        // has not is missing once its step is skipped: that
                        // step will store it skipped.
                        let missing = |d: &Document, rk: KeyId| match d.status(rk) {
                            Some(Status::Failed(_) | Status::Skipped(_)) => true,
                            Some(Status::Complete) => false,
                            None => producer_of.get(&rk).is_some_and(|&p| deferred_skips[p]),
                        };
                        let all_docs_blocked = docs.iter().all(|d| req_reads.iter().any(|&rk| missing(d, rk)));
                        let stopped: Vec<bool> = docs
                            .iter()
                            .zip(&lost)
                            .map(|(d, lost)| req_reads.iter().any(|&rk| lost.contains(&rk) && missing(d, rk)))
                            .collect();
                        if all_docs_blocked && stopped.contains(&true) {
                            let dep_writes = self.steps[dep_ix].writes();
                            for (lost, _) in lost.iter_mut().zip(&stopped).filter(|&(_, &stopped)| stopped) {
                                lost.extend(dep_writes.iter().copied());
                            }
                            skipped_dependents.push(self.steps[dep_ix].id());
                            deferred_skips[dep_ix] = true;
                        }
                    }
                }

                // A step skipped for a failure stores its skips once the
                // steps that make its other inputs have settled, so that
                // what its records name is on the document: now, or with
                // the event that settles the last of them. Each document
                // lacks one of its inputs for good, so it runs on none and
                // has no event of its own; what its store gives, a skip
                // refused by a layer that came with the document, is the
                // documents' alone. A cancelled run stores no more of them:
                // each reads the flag, which the store before it may set.
                for &dep_ix in &topo_steps {
                    let marked = step_state[dep_ix] == 0 && deferred_skips[dep_ix];
                    if marked && !cancel.load(Ordering::Relaxed) && deps_ready(dep_ix, &step_state) {
                        step_state[dep_ix] = 2;
                        self.store_progressive_step(dep_ix, None, docs, &mut status);
                        mark_stored(docs, &self.steps[dep_ix].writes());
                    }
                }

                let event = StepEvent {
                    timing: StepTiming {
                        step_id: self.steps[step_ix].id(),
                        stage: stage_of[step_ix],
                        duration_us,
                        written,
                    },
                    docs,
                    failure,
                    skipped_dependents,
                };
                on_step(event);

                spawn_ready(docs, &mut step_state, &mut inflight, &mut view_step_inflight);
            }
        });

        if !cancel.load(Ordering::Relaxed) {
            debug_assert!(step_state.iter().all(|&s| s == 2), "all steps must complete when not cancelled");
            for doc in docs.iter_mut() {
                doc.entries.sort_by_key(|e| self.order_map.get(&e.key).copied().map_or((0, 0), |pos| (1, pos)));
            }
        }

        status
    }

    fn store_progressive_step(
        &self,
        index: usize,
        out: Option<Box<dyn Any + Send>>,
        docs: &mut [Document],
        status: &mut [Result<(), Error>],
    ) {
        let step = &self.steps[index];
        let hidden = &self.backedge_reads[index];
        // Compute and store see the same inputs so provenance omits hidden reads.
        let removed: Vec<_> =
            if hidden.is_empty() { Vec::new() } else { docs.iter_mut().map(|doc| doc.hide_entries(hidden)).collect() };
        let out = out.unwrap_or_else(|| step.compute(docs));
        step.store(out, docs, status);
        for (doc, entries) in docs.iter_mut().zip(removed) {
            doc.unhide_entries(entries);
        }
    }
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
