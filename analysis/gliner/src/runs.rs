//! Streaming cross-document encoder runs with bounded live windows and
//! fast-fail device retry handling.
//!
//! Documents are packed lazily until at least `call_limit` windows are queued
//! (or all documents have been packed). Each call scores up to `call_limit`
//! windows in runs of `batch_limit`, immediately folds and drops each scored
//! window, and finalizes every document whose windows have all completed
//! before packing further documents.
//!
//! A run that fails ends its call. The runs before it keep their results,
//! and the windows after it go into the next call, so how many runs a call
//! takes changes no outcome of a document that has windows. One without
//! windows is finished when it is packed, and a longer call packs further
//! ahead: where a batch is given up (below), such a document may already
//! have its empty result and not the error.
//!
//! A failed run of several documents is retried a document at a time. The
//! retries stop, and every unfinished document takes the error, only on a
//! shared cause: the session became poisoned during this batch, or the
//! first two documents retried both fail with the run's own error. One
//! bad document whose error text repeats on its own retry is not enough,
//! so the documents after it keep their results.

use std::collections::VecDeque;

use turbo_analysis_embed::encoder::RunFailure;

use crate::{Candidate, PackedInput};

/// Multi-document encoder runs that failed before falling back to per-document
/// retries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BatchRunTelemetry {
    /// Count of failed runs that held windows from more than one document.
    pub failed_runs: u64,
    /// Initial error message from the first failed multi-document run, kept
    /// even when per-document retries recover every document.
    pub first_error: Option<String>,
    /// Error message from the most recent failed multi-document run.
    pub last_error: Option<String>,
}

impl BatchRunTelemetry {
    /// Records one multi-document batch run failure message.
    pub(crate) fn record(&mut self, error: &str) {
        self.failed_runs += 1;
        if self.first_error.is_none() {
            self.first_error = Some(error.to_owned());
        }
        self.last_error = Some(error.to_owned());
    }
}

/// Callbacks driving one lazy cross-document batch execution.
pub(crate) trait BatchDriver {
    type Window: AsRef<PackedInput>;
    type Acc;
    type Output;
    type Error;

    /// Total number of documents in the batch.
    fn doc_count(&self) -> usize;

    /// Maximum windows scored together in one encoder run (`0` is treated as `1`).
    fn batch_limit(&self) -> usize;

    /// Maximum windows given to one [`score`](Self::score): `batch_limit`,
    /// or a multiple of it where several runs gain from being known at once.
    fn call_limit(&self) -> usize {
        self.batch_limit()
    }

    /// Packs document `doc` into its windows, or returns its pack refusal.
    fn pack(&mut self, doc: usize) -> Result<Vec<Self::Window>, Self::Error>;

    /// Initializes the per-document accumulator once `doc` has packed into
    /// `window_count` windows.
    fn init(&mut self, doc: usize, window_count: usize) -> Self::Acc;

    /// Folds one scored window's candidates into `acc`, consuming `window` so
    /// its packed buffers drop immediately.
    fn fold(&mut self, doc: usize, acc: &mut Self::Acc, window: Self::Window, candidates: Vec<Candidate>);

    /// Produces `doc`'s final output once all of its windows have been folded.
    fn finish(&mut self, doc: usize, acc: Self::Acc) -> Self::Output;

    /// Scores up to `call_limit` packed windows in runs of `batch_limit`,
    /// adding one candidate vector per window to `scored`. A failure is that
    /// of the first run that failed, after which `scored` holds the windows
    /// of the runs before it, and says whether the run was only refused for
    /// now.
    fn score(&mut self, packed: &[&PackedInput], scored: &mut Vec<Vec<Candidate>>) -> Result<(), RunFailure>;

    /// Converts a scorer failure into a document error.
    fn score_error(&mut self, failure: RunFailure) -> Self::Error;

    /// Reports whether the underlying encoder session is poisoned. The flag
    /// may be sticky: the runner reads it before the batch and acts only on
    /// a change during the batch.
    fn is_poisoned(&self) -> bool {
        false
    }

    /// Records the initial failure of a multi-document run before retrying
    /// individual documents.
    fn record_batch_error(&mut self, _error: &str) {}
}

/// Executes `driver` across all of its documents, returning one result per
/// document in input order.
pub(crate) fn run_batch<D: BatchDriver>(driver: D) -> Vec<Result<D::Output, D::Error>> {
    Runner::new(driver).run()
}

/// Distinct documents whose own retry must fail with the run's error
/// before the failure counts as shared rather than document-specific.
const SHARED_FAILURE_DOCS: usize = 2;

struct Runner<D: BatchDriver> {
    driver: D,
    /// Windows of one run, and of one call.
    rows: usize,
    limit: usize,
    /// The session's poison flag before the first run of this batch.
    poisoned_before: bool,
    next_doc: usize,
    pending: VecDeque<(usize, D::Window)>,
    remaining: Vec<usize>,
    acc: Vec<Option<D::Acc>>,
    out: Vec<Option<Result<D::Output, D::Error>>>,
}

impl<D: BatchDriver> Runner<D> {
    fn new(driver: D) -> Self {
        let n = driver.doc_count();
        let rows = driver.batch_limit().max(1);
        let limit = driver.call_limit().max(rows);
        let poisoned_before = driver.is_poisoned();
        Self {
            driver,
            rows,
            limit,
            poisoned_before,
            next_doc: 0,
            pending: VecDeque::with_capacity(limit),
            remaining: vec![0; n],
            acc: (0..n).map(|_| None).collect(),
            out: (0..n).map(|_| None).collect(),
        }
    }

    fn run(mut self) -> Vec<Result<D::Output, D::Error>> {
        let mut current = Vec::with_capacity(self.limit);
        loop {
            self.fill_run(&mut current);
            if current.is_empty() {
                break;
            }
            let (scored, ran) = {
                let packed: Vec<&PackedInput> = current.iter().map(|(_, w)| w.as_ref()).collect();
                self.checked_score(&packed)
            };
            let mut failed = current.split_off(scored.len());
            for ((doc, window), candidates) in current.drain(..).zip(scored) {
                self.complete_window(doc, window, candidates);
            }
            if let Err(run_error) = ran {
                let after = failed.split_off(self.rows.min(failed.len()));
                after.into_iter().rev().for_each(|unrun| self.pending.push_front(unrun));
                if self.retry_failed_run(failed, run_error) {
                    break;
                }
            }
        }
        self.out.into_iter().map(|r| r.expect("every document finishes or fails")).collect()
    }

    /// Packs documents lazily until at least `limit` windows are queued (or no
    /// documents remain), then pops up to `limit` windows for the next call.
    fn fill_run(&mut self, run: &mut Vec<(usize, D::Window)>) {
        while self.pending.len() < self.limit && self.next_doc < self.out.len() {
            let doc = self.next_doc;
            self.next_doc += 1;
            match self.driver.pack(doc) {
                Ok(windows) if windows.is_empty() => {
                    let acc = self.driver.init(doc, 0);
                    self.out[doc] = Some(Ok(self.driver.finish(doc, acc)));
                }
                Ok(windows) => {
                    let count = windows.len();
                    self.acc[doc] = Some(self.driver.init(doc, count));
                    self.remaining[doc] = count;
                    self.pending.extend(windows.into_iter().map(|w| (doc, w)));
                }
                Err(err) => {
                    self.out[doc] = Some(Err(err));
                }
            }
        }
        run.clear();
        while run.len() < self.limit {
            let Some(item) = self.pending.pop_front() else { break };
            debug_assert!(self.out[item.0].is_none(), "failed documents leave no pending windows");
            run.push(item);
        }
    }

    fn complete_window(&mut self, doc: usize, window: D::Window, candidates: Vec<Candidate>) {
        let acc = self.acc[doc].as_mut().expect("in-flight document has an accumulator");
        self.driver.fold(doc, acc, window, candidates);
        self.remaining[doc] -= 1;
        if self.remaining[doc] == 0 {
            let finished = self.acc[doc].take().expect("completed document has an accumulator");
            self.out[doc] = Some(Ok(self.driver.finish(doc, finished)));
        }
    }

    fn fail_doc(&mut self, doc: usize, failure: RunFailure) {
        self.acc[doc] = None;
        self.remaining[doc] = 0;
        self.pending.retain(|(d, _)| *d != doc);
        self.out[doc] = Some(Err(self.driver.score_error(failure)));
    }

    fn abort_remaining(&mut self, failure: &RunFailure) {
        self.pending.clear();
        for doc in 0..self.out.len() {
            if self.out[doc].is_none() {
                self.acc[doc] = None;
                self.remaining[doc] = 0;
                self.out[doc] = Some(Err(self.driver.score_error(failure.clone())));
            }
        }
    }

    /// Whether the session became poisoned during this batch. A flag that
    /// was already set before the first run says nothing about this one.
    fn newly_poisoned(&self) -> bool {
        !self.poisoned_before && self.driver.is_poisoned()
    }

    /// The candidates of `packed`'s windows, all of them unless a run failed.
    fn checked_score(&mut self, packed: &[&PackedInput]) -> (Vec<Vec<Candidate>>, Result<(), RunFailure>) {
        let mut scored = Vec::with_capacity(packed.len());
        let mut ran = self.driver.score(packed, &mut scored);
        if ran.is_ok() && scored.len() != packed.len() {
            ran = Err(format!("gliner scored {} of a run of {} windows", scored.len(), packed.len()).into());
            scored.clear();
        }
        debug_assert!(ran.is_ok() || scored.len() < packed.len(), "a failed run has no candidates");
        (scored, ran)
    }

    /// Handles a failed run, returning `true` when a newly poisoned session
    /// or a run error that the first [`SHARED_FAILURE_DOCS`] retried
    /// documents each repeat aborts all remaining documents.
    fn retry_failed_run(&mut self, run: Vec<(usize, D::Window)>, batch_error: RunFailure) -> bool {
        let first_doc = run[0].0;
        if run.iter().all(|&(d, _)| d == first_doc) {
            drop(run);
            if self.newly_poisoned() {
                self.abort_remaining(&batch_error);
                return true;
            }
            self.fail_doc(first_doc, batch_error);
            return false;
        }
        self.driver.record_batch_error(&batch_error.detail);
        if self.newly_poisoned() {
            drop(run);
            self.abort_remaining(&batch_error);
            return true;
        }
        let mut rest = run.into_iter().peekable();
        // How many of the leading retries failed with the run's own error;
        // `None` once one retry did not, so later failures stay per document.
        let mut repeats = Some(0);
        while let Some((doc, first_window)) = rest.next() {
            let mut own = vec![first_window];
            while let Some((_, w)) = rest.next_if(|(next_doc, _)| *next_doc == doc) {
                own.push(w);
            }
            let (scored, ran) = {
                let packed: Vec<&PackedInput> = own.iter().map(AsRef::as_ref).collect();
                self.checked_score(&packed)
            };
            match ran {
                Ok(()) => {
                    repeats = None;
                    for (window, candidates) in own.into_iter().zip(scored) {
                        self.complete_window(doc, window, candidates);
                    }
                }
                Err(retry_error) => {
                    drop(own);
                    repeats = repeats.filter(|_| retry_error == batch_error).map(|n| n + 1);
                    if self.newly_poisoned() || repeats == Some(SHARED_FAILURE_DOCS) {
                        drop(rest);
                        self.abort_remaining(&retry_error);
                        return true;
                    }
                    self.fail_doc(doc, retry_error);
                }
            }
        }
        false
    }
}

/// Convenience entry point over pre-packed slice references for unit tests.
#[cfg(test)]
pub(crate) fn score_documents(
    docs: &[Vec<&PackedInput>],
    limit: usize,
    score: impl FnMut(&[&PackedInput]) -> Result<Vec<Vec<Candidate>>, String>,
) -> Vec<Result<Vec<Vec<Candidate>>, String>> {
    score_in_calls(docs, limit, 1, score)
}

/// [`score_documents`] with `runs` runs of `limit` windows to a call.
#[cfg(test)]
pub(crate) fn score_in_calls(
    docs: &[Vec<&PackedInput>],
    limit: usize,
    runs: usize,
    score: impl FnMut(&[&PackedInput]) -> Result<Vec<Vec<Candidate>>, String>,
) -> Vec<Result<Vec<Vec<Candidate>>, String>> {
    struct SliceBatch<'a, F> {
        docs: &'a [Vec<&'a PackedInput>],
        limit: usize,
        runs: usize,
        score: F,
    }
    impl<'a, F: FnMut(&[&PackedInput]) -> Result<Vec<Vec<Candidate>>, String>> BatchDriver for SliceBatch<'a, F> {
        type Window = &'a PackedInput;
        type Acc = Vec<Vec<Candidate>>;
        type Output = Vec<Vec<Candidate>>;
        type Error = String;

        fn doc_count(&self) -> usize {
            self.docs.len()
        }
        fn batch_limit(&self) -> usize {
            self.limit
        }
        fn call_limit(&self) -> usize {
            self.limit * self.runs
        }
        fn pack(&mut self, doc: usize) -> Result<Vec<Self::Window>, String> {
            Ok(self.docs[doc].clone())
        }
        fn init(&mut self, _doc: usize, window_count: usize) -> Self::Acc {
            Vec::with_capacity(window_count)
        }
        fn fold(&mut self, _doc: usize, acc: &mut Self::Acc, _window: Self::Window, candidates: Vec<Candidate>) {
            acc.push(candidates);
        }
        fn finish(&mut self, _doc: usize, acc: Self::Acc) -> Self::Output {
            acc
        }
        fn score(&mut self, packed: &[&PackedInput], scored: &mut Vec<Vec<Candidate>>) -> Result<(), RunFailure> {
            for run in packed.chunks(self.limit.max(1)) {
                scored.append(&mut (self.score)(run)?);
            }
            Ok(())
        }
        fn score_error(&mut self, failure: RunFailure) -> String {
            failure.detail
        }
    }
    run_batch(SliceBatch { docs, limit, runs, score })
}

#[cfg(test)]
#[path = "runs_tests.rs"]
mod tests;
