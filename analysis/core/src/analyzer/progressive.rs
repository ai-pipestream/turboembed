#[path = "progressive/run.rs"]
mod run;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

use super::Analyzer;
use crate::doc::{Document, Status};
use crate::error::Error;
use crate::layer::KeyId;
use run::{ProgressiveRun, StepOutcome, fail_panicked_step, mark_stored};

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
    /// First error this step failed with across the batch, if it failed:
    /// a failed annotation's, the panic of a `compute` that raised one, or
    /// the refusal of a store that left the layer as it was.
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

impl Analyzer {
    /// Executes the pipeline DAG progressively over `docs`, spawning ready
    /// steps in parallel on `std::thread::scope` and invoking `on_step` on the
    /// caller thread as soon as each individual step finishes (without waiting
    /// for slower sibling steps in the same stage).
    ///
    /// When a step completes:
    /// 1. Its outputs are stored onto `docs` immediately.
    /// 2. If its `compute` raised a panic the step did not catch itself (a
    ///    hand-written [`Step`](crate::Step), an
    ///    [`EvidenceStep`](crate::evidence::EvidenceStep)), the run catches
    ///    it and every document takes the panic as its error for the step,
    ///    as the DAG scheduler's catch does for the same step on a pool
    ///    worker: the run cannot wait forever on a step that never sends.
    /// 3. If its store gave an error on any document, each unstarted
    ///    downstream step that can run on no document, and that the error
    ///    stops on at least one of them, has its ID reported in
    ///    [`StepEvent::skipped_dependents`]. One document's failure is enough
    ///    when every other document lacks a required input for a reason of
    ///    its own: it failed, it came with the document skipped, or its
    ///    skip traces to one of the two. A dependent that needs a healthy
    ///    step's independent decline to be blocked on every document
    ///    stores its skips and emits its own event. A named dependent
    ///    emits no event. Its outputs are marked `Status::Skipped` when
    ///    its other producers settle, so snapshots reference layers that
    ///    are present. Supplied outputs keep their status.
    /// 4. `on_step` is invoked with the [`StepEvent`].
    /// 5. If `cancel` is not set, any downstream steps whose `reads()` are now
    ///    satisfied are spawned immediately.
    ///
    /// Setting `cancel` to `true` stops any unstarted steps from being spawned,
    /// and the outputs of a step reported as skipped from being stored: the
    /// flag is read before each such step, so one set while the first of two
    /// is stored leaves the second unstored.
    /// When all steps complete without cancellation, each document
    /// keeps its input layers in order, followed by new layers in stage order.
    /// Each document's result is its first failure in stage order, as
    /// [`Analyzer::run`] gives it, whichever step completes first.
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
        let arrived = self.arrived(docs);
        let run_inputs = self.ordinary_run(docs);
        let docs = &mut *run_inputs.docs;

        let (tx, rx) = mpsc::channel::<StepOutcome>();
        let mut run = ProgressiveRun::new(self, docs, tx);
        std::thread::scope(|s| {
            let mut inflight = 0usize;
            let mut view_step_inflight = false;
            run.spawn_ready(s, cancel, docs, &mut inflight, &mut view_step_inflight);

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
                match out {
                    Ok(out) => run.store_step(step_ix, Some(out), docs, &mut stored),
                    Err(panic) => fail_panicked_step(step.as_ref(), panic, docs, &mut stored),
                }
                mark_stored(docs, &written);

                debug_assert!(!run.deferred_skips[step_ix], "a step skipped for a failure is never run");
                let failure: Option<Error> = stored.iter().find_map(|s| s.as_ref().err().cloned());
                // A failing step also takes away the outputs it declines on other documents.
                let mut lost: Vec<Vec<KeyId>> = if failure.is_some() {
                    docs.iter()
                        .zip(&stored)
                        .enumerate()
                        .map(|(i, (doc, result))| {
                            if result.is_err() {
                                return written.clone();
                            }
                            let imported = run.imported.get(i);
                            written
                                .iter()
                                .copied()
                                .filter(|&key| {
                                    matches!(doc.status(key), Some(Status::Skipped(_)))
                                        && !imported.is_some_and(|keys| keys.contains(&key))
                                })
                                .collect()
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                run.record_causes(step.as_ref(), &stored, docs);
                run.keep_first_failure(step_ix, &mut status, stored.drain(..));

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
            self.settle_order(docs, &arrived);
        }

        status
    }
}
