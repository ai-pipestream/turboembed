//! The runs `score_documents` cuts across documents, through a scorer that
//! records each run and names each window's candidate by its first id.

use std::cell::Cell;
use std::rc::Rc;

use super::*;

/// A window whose first id names it.
fn window(id: u32) -> PackedInput {
    PackedInput { ids: vec![id], prompts: Vec::new(), words: Vec::new() }
}

/// One candidate a window, its start the window's first id.
fn named(packed: &[&PackedInput]) -> Vec<Vec<Candidate>> {
    packed
        .iter()
        .map(|p| vec![Candidate { start: p.ids[0] as usize, end: 0, label: 0, logit: 0.0, score: 0.0 }])
        .collect()
}

/// Each window's name in a document's candidates, or its error.
fn names(out: &Result<Vec<Vec<Candidate>>, String>) -> Result<Vec<usize>, String> {
    out.as_ref().map(|w| w.iter().map(|c| c[0].start).collect()).map_err(Clone::clone)
}

/// The windows of documents of `sizes` windows each, named from 1 on.
fn documents(sizes: &[u32]) -> Vec<Vec<PackedInput>> {
    let mut next = 0;
    sizes
        .iter()
        .map(|&n| {
            next += n;
            (next - n + 1..=next).map(window).collect()
        })
        .collect()
}

fn refs(docs: &[Vec<PackedInput>]) -> Vec<Vec<&PackedInput>> {
    docs.iter().map(|d| d.iter().collect()).collect()
}

#[test]
fn a_run_takes_the_windows_of_several_documents() {
    // Six documents of one window, one of three, one of none.
    let docs = documents(&[1, 1, 1, 1, 3, 0, 1, 1]);
    let mut runs = Vec::new();
    let out = score_documents(&refs(&docs), 4, |run| {
        runs.push(run.iter().map(|p| p.ids[0]).collect::<Vec<_>>());
        Ok(named(run))
    });
    assert_eq!(runs, [vec![1, 2, 3, 4], vec![5, 6, 7, 8], vec![9]]);
    let got: Vec<_> = out.iter().map(names).collect();
    assert_eq!(
        got,
        [Ok(vec![1]), Ok(vec![2]), Ok(vec![3]), Ok(vec![4]), Ok(vec![5, 6, 7]), Ok(vec![]), Ok(vec![8]), Ok(vec![9])]
    );

    // A limit of 0 is one window a run, as the model's is at least one.
    let mut count = 0;
    score_documents(&refs(&docs), 0, |run| {
        assert_eq!(run.len(), 1);
        count += 1;
        Ok(named(run))
    });
    assert_eq!(count, 9);
    assert!(score_documents(&[], 4, |_| unreachable!("no windows, no runs")).is_empty());
}

#[test]
fn a_failed_run_of_several_documents_fails_only_the_one_that_causes_it() {
    // Window 3 fails any run it is in. The first run, windows 1 to 4 of
    // documents 0 and 1, is run again a document at a time; document 1
    // fails on its own, and its window 5 takes no row of the next run.
    let docs = documents(&[2, 3, 2, 1]);
    let mut runs = Vec::new();
    let out = score_documents(&refs(&docs), 4, |run| {
        let ids: Vec<u32> = run.iter().map(|p| p.ids[0]).collect();
        runs.push(ids.clone());
        if ids.contains(&3) { Err(format!("window 3 of {ids:?}")) } else { Ok(named(run)) }
    });
    assert_eq!(runs, [vec![1, 2, 3, 4], vec![1, 2], vec![3, 4], vec![6, 7, 8]]);
    let got: Vec<_> = out.iter().map(names).collect();
    assert_eq!(got, [Ok(vec![1, 2]), Err("window 3 of [3, 4]".into()), Ok(vec![6, 7]), Ok(vec![8])]);
}

#[test]
fn a_failed_run_of_one_documents_windows_fails_it_once() {
    let docs = documents(&[4, 1]);
    let mut calls = 0;
    let out = score_documents(&refs(&docs), 4, |run| {
        calls += 1;
        if run[0].ids[0] == 1 { Err("the run of document 0".into()) } else { Ok(named(run)) }
    });
    assert_eq!(calls, 2, "a run of one document's windows is not run again");
    let got: Vec<_> = out.iter().map(names).collect();
    assert_eq!(got, [Err("the run of document 0".into()), Ok(vec![5])]);
}

#[test]
fn a_scorer_that_answers_for_fewer_windows_fails_the_run() {
    let docs = documents(&[1, 1]);
    let out = score_documents(&refs(&docs), 2, |run| {
        let mut scored = named(run);
        if run.len() > 1 {
            scored.pop();
        }
        Ok(scored)
    });
    // Run again a document at a time, each answered in full.
    let got: Vec<_> = out.iter().map(names).collect();
    assert_eq!(got, [Ok(vec![1]), Ok(vec![2])]);
    let out = score_documents(&refs(&docs), 2, |_| Ok(Vec::new()));
    let got: Vec<_> = out.iter().map(names).collect();
    let short = |n| Err(format!("gliner scored 0 of a run of {n} windows"));
    assert_eq!(got, [short(1), short(1)]);
}

/// The same ids in several documents stay separate results, in order, and a
/// document whose windows fall on either side of a run keeps both.
#[test]
fn duplicate_texts_stay_separate_and_a_split_document_keeps_window_order() {
    let docs = vec![vec![window(7), window(8)], vec![window(7)], vec![window(8), window(7)]];
    let mut runs = Vec::new();
    let out = score_documents(&refs(&docs), 4, |run| {
        runs.push(run.iter().map(|p| p.ids[0]).collect::<Vec<_>>());
        Ok(named(run))
    });
    assert_eq!(runs, [vec![7, 8, 7, 8], vec![7]]);
    let got: Vec<_> = out.iter().map(names).collect();
    assert_eq!(got, [Ok(vec![7, 8]), Ok(vec![7]), Ok(vec![8, 7])]);
}

/// A document that fails on a later window drops the candidates it already
/// collected, and the documents that follow keep every window, including
/// one that shared the failed run.
#[test]
fn a_later_failure_drops_partial_candidates_and_later_documents_stay_whole() {
    // Windows 1 | 2, 3, 4 | 5, 6. Limit 3. The first run stores document
    // 1's first two windows, then window 4 fails beside document 2.
    let docs = documents(&[1, 3, 2]);
    let mut runs = Vec::new();
    let out = score_documents(&refs(&docs), 3, |run| {
        let ids: Vec<u32> = run.iter().map(|p| p.ids[0]).collect();
        runs.push(ids.clone());
        if ids.contains(&4) { Err(format!("window 4 of {ids:?}")) } else { Ok(named(run)) }
    });
    assert_eq!(runs, [vec![1, 2, 3], vec![4, 5, 6], vec![4], vec![5, 6]]);
    let got: Vec<_> = out.iter().map(names).collect();
    assert_eq!(got, [Ok(vec![1]), Err("window 4 of [4]".into()), Ok(vec![5, 6])]);
}

/// How many runs a call takes changes neither the runs made nor what each
/// document gets, whichever window or run fails: once, or from there on.
#[test]
fn a_call_of_several_runs_ends_as_the_runs_one_at_a_time() {
    type Fails<'a> = &'a dyn Fn(usize, &[u32]) -> bool;
    let docs = documents(&[1, 3, 2, 0, 5, 1, 1, 2]);
    let ends = |rows: usize, runs: usize, fails: Fails| {
        let mut made: Vec<Vec<u32>> = Vec::new();
        let out = score_in_calls(&refs(&docs), rows, runs, |run| {
            let ids: Vec<u32> = run.iter().map(|p| p.ids[0]).collect();
            made.push(ids.clone());
            if fails(made.len(), &ids) { Err(format!("a failure of {ids:?}")) } else { Ok(named(run)) }
        });
        (made, out.iter().map(names).collect::<Vec<_>>())
    };
    for rows in 1..=3 {
        for at in 1..=16 {
            let failures: [Fails; 3] = [&|_, ids| ids.contains(&(at as u32)), &|n, _| n == at, &|n, _| n >= at];
            for (kind, fails) in failures.into_iter().enumerate() {
                let want = ends(rows, 1, fails);
                for runs in [2, 3, 8] {
                    assert_eq!(
                        ends(rows, runs, fails),
                        want,
                        "{rows} rows, {runs} runs a call, failure {kind} at {at}"
                    );
                }
            }
        }
    }
}

#[derive(Default)]
struct LiveCounter {
    alive: Cell<usize>,
    peak: Cell<usize>,
}

struct TrackedWindow {
    packed: PackedInput,
    counter: Rc<LiveCounter>,
}

impl LiveCounter {
    fn new() -> Rc<Self> {
        Rc::new(Self::default())
    }

    fn window(self: &Rc<Self>, id: u32) -> TrackedWindow {
        let alive = self.alive.get() + 1;
        self.alive.set(alive);
        self.peak.set(self.peak.get().max(alive));
        TrackedWindow { packed: window(id), counter: Rc::clone(self) }
    }
}

impl Drop for TrackedWindow {
    fn drop(&mut self) {
        self.counter.alive.set(self.counter.alive.get() - 1);
    }
}

impl AsRef<PackedInput> for TrackedWindow {
    fn as_ref(&self) -> &PackedInput {
        &self.packed
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Step {
    Pack(usize),
    Score(Vec<u32>),
    Finish(usize),
}

struct ScriptedBatch<P, S> {
    count: usize,
    limit: usize,
    counter: Rc<LiveCounter>,
    poisoned: Cell<bool>,
    score_calls: usize,
    steps: Vec<Step>,
    telemetry: BatchRunTelemetry,
    pack: P,
    score: S,
}

impl<P, S> ScriptedBatch<P, S>
where
    P: FnMut(usize, &Rc<LiveCounter>) -> Result<Vec<TrackedWindow>, String>,
    S: FnMut(&[&PackedInput], &Cell<bool>) -> Result<Vec<Vec<Candidate>>, String>,
{
    fn new(count: usize, limit: usize, pack: P, score: S) -> Self {
        Self {
            count,
            limit,
            counter: LiveCounter::new(),
            poisoned: Cell::new(false),
            score_calls: 0,
            steps: Vec::new(),
            telemetry: BatchRunTelemetry::default(),
            pack,
            score,
        }
    }
}

impl<P, S> BatchDriver for &mut ScriptedBatch<P, S>
where
    P: FnMut(usize, &Rc<LiveCounter>) -> Result<Vec<TrackedWindow>, String>,
    S: FnMut(&[&PackedInput], &Cell<bool>) -> Result<Vec<Vec<Candidate>>, String>,
{
    type Window = TrackedWindow;
    type Acc = Vec<usize>;
    type Output = Vec<usize>;
    type Error = String;

    fn doc_count(&self) -> usize {
        self.count
    }
    fn batch_limit(&self) -> usize {
        self.limit
    }
    fn pack(&mut self, doc: usize) -> Result<Vec<TrackedWindow>, String> {
        self.steps.push(Step::Pack(doc));
        (self.pack)(doc, &self.counter)
    }
    fn init(&mut self, _doc: usize, window_count: usize) -> Vec<usize> {
        Vec::with_capacity(window_count)
    }
    fn fold(&mut self, _doc: usize, acc: &mut Vec<usize>, window: TrackedWindow, candidates: Vec<Candidate>) {
        assert_eq!(window.packed.ids[0] as usize, candidates[0].start);
        acc.push(candidates[0].start);
    }
    fn finish(&mut self, doc: usize, acc: Vec<usize>) -> Vec<usize> {
        self.steps.push(Step::Finish(doc));
        acc
    }
    fn score(&mut self, packed: &[&PackedInput], scored: &mut Vec<Vec<Candidate>>) -> Result<(), RunFailure> {
        self.score_calls += 1;
        self.steps.push(Step::Score(packed.iter().map(|p| p.ids[0]).collect()));
        *scored = (self.score)(packed, &self.poisoned)?;
        Ok(())
    }
    fn score_error(&mut self, failure: RunFailure) -> String {
        failure.detail
    }
    fn is_poisoned(&self) -> bool {
        self.poisoned.get()
    }
    fn record_batch_error(&mut self, error: &str) {
        self.telemetry.record(error);
    }
}

fn tracked_pack(sizes: &[u32]) -> impl FnMut(usize, &Rc<LiveCounter>) -> Result<Vec<TrackedWindow>, String> + '_ {
    let mut next_id = 0u32;
    move |doc, counter| {
        let n = sizes[doc];
        next_id += n;
        Ok((next_id - n + 1..=next_id).map(|id| counter.window(id)).collect())
    }
}

/// Each document's window names when every window scores, built from
/// `sizes` alone so the lazy runner is not checked against itself.
fn window_names(sizes: &[u32]) -> Vec<Result<Vec<usize>, String>> {
    documents(sizes).iter().map(|d| Ok(d.iter().map(|w| w.ids[0] as usize).collect())).collect()
}

#[test]
fn lazy_packing_bounds_peak_live_windows_and_finishes_documents_early() {
    let sizes = [1, 2, 1, 3, 1, 2, 4, 1, 1, 2, 3, 1, 2, 1, 4, 2, 1, 3, 1, 1, 2, 1, 3, 2];
    let limit = 4;
    let max_doc = *sizes.iter().max().unwrap() as usize;
    let total_windows: u32 = sizes.iter().sum();
    assert_eq!(total_windows, 45);

    let mut batch = ScriptedBatch::new(sizes.len(), limit, tracked_pack(&sizes), |run, _| Ok(named(run)));
    let got = run_batch(&mut batch);
    assert_eq!(got, window_names(&sizes));
    assert_eq!(batch.counter.alive.get(), 0, "all packed windows dropped");
    assert!(
        batch.counter.peak.get() <= limit + max_doc,
        "peak live windows {} exceeded limit + max_doc ({})",
        batch.counter.peak.get(),
        limit + max_doc
    );
    assert!(batch.counter.peak.get() < total_windows as usize);

    // Documents 0, 1, and 2 fill the first run of 4 windows and finish before document 3 is packed.
    let finish_2 = batch.steps.iter().position(|s| *s == Step::Finish(2)).unwrap();
    let pack_3 = batch.steps.iter().position(|s| *s == Step::Pack(3)).unwrap();
    assert!(finish_2 < pack_3, "completed documents finish before packing later documents: {:?}", batch.steps);
}

#[test]
fn lazy_packing_handles_empty_batches_zero_window_documents_and_pack_refusals() {
    let mut empty = ScriptedBatch::new(0, 4, |_, _| unreachable!(), |_, _| unreachable!());
    assert!(run_batch(&mut empty).is_empty());
    assert_eq!((empty.counter.peak.get(), empty.counter.alive.get()), (0, 0));

    let sizes = [0, 0, 2, 0, 3, 0, 0, 1, 0, 4, 0];
    let limit = 3;
    let max_doc = 4;
    let mut sparse = ScriptedBatch::new(sizes.len(), limit, tracked_pack(&sizes), |run, _| Ok(named(run)));
    let got = run_batch(&mut sparse);
    assert_eq!(got, window_names(&sizes));
    assert!(sparse.counter.peak.get() <= limit + max_doc);
    assert_eq!(sparse.counter.alive.get(), 0);

    // Interspersed pack refusals alongside empty and multi-window documents.
    let mut next_id = 0u32;
    let mut mixed = ScriptedBatch::new(
        6,
        3,
        |doc, counter| match doc {
            0 => Ok(Vec::new()),
            2 => Err("pack refusal on doc 2".into()),
            _ => {
                next_id += 2;
                Ok((next_id - 1..=next_id).map(|id| counter.window(id)).collect())
            }
        },
        |run, _| Ok(named(run)),
    );
    let got = run_batch(&mut mixed);
    assert_eq!(
        got,
        [
            Ok(vec![]),
            Ok(vec![1, 2]),
            Err("pack refusal on doc 2".into()),
            Ok(vec![3, 4]),
            Ok(vec![5, 6]),
            Ok(vec![7, 8]),
        ]
    );
    assert!(mixed.counter.peak.get() <= 3 + 2);
    assert_eq!(mixed.counter.alive.get(), 0);
}

#[test]
fn lazy_packing_streams_single_oversized_document_and_unit_batch_limit() {
    // One document of 11 windows spans four runs of limit 3 before finishing,
    // and drops each run's windows before packing the trailing document.
    for sizes in [&[11u32][..], &[2, 11, 2][..]] {
        let limit = 3;
        let max_doc = 11;
        let mut batch = ScriptedBatch::new(sizes.len(), limit, tracked_pack(sizes), |run, _| Ok(named(run)));
        let got = run_batch(&mut batch);
        assert_eq!(got, window_names(sizes));
        assert!(batch.counter.peak.get() <= limit + max_doc);
        assert_eq!(batch.counter.alive.get(), 0);
    }

    // batch_limit == 1 (and 0) holds at most one document's windows at any time.
    let sizes = [1, 3, 0, 2, 4, 1];
    let max_doc = 4;
    for limit in [1, 0] {
        let mut batch = ScriptedBatch::new(sizes.len(), limit, tracked_pack(&sizes), |run, _| {
            assert_eq!(run.len(), 1);
            Ok(named(run))
        });
        let got = run_batch(&mut batch);
        assert_eq!(got, window_names(&sizes));
        assert_eq!(batch.counter.peak.get(), max_doc);
        assert!(batch.counter.peak.get() <= 1 + max_doc);
        assert_eq!(batch.counter.alive.get(), 0);
    }
}

#[test]
fn an_always_failing_scorer_calls_the_batch_once_and_the_first_two_documents_once() {
    let sizes = [1, 2, 1, 1, 2, 1];
    let mut batch =
        ScriptedBatch::new(sizes.len(), 4, tracked_pack(&sizes), |_, _| Err("cuda device 0: device lost".into()));
    let got = run_batch(&mut batch);
    assert_eq!(batch.score_calls, 3, "one multi-document call plus two single-document retries");
    let scores: Vec<_> = batch
        .steps
        .iter()
        .filter_map(|s| match s {
            Step::Score(ids) => Some(ids.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(scores, [vec![1, 2, 3, 4], vec![1], vec![2, 3]]);
    assert!(!batch.steps.contains(&Step::Pack(3)), "later documents are not packed after device fast-fail");
    assert!(got.iter().all(|r| r == &Err("cuda device 0: device lost".into())));
    assert_eq!(
        (batch.telemetry.failed_runs, batch.telemetry.first_error.as_deref()),
        (1, Some("cuda device 0: device lost"))
    );
    assert_eq!(batch.telemetry.last_error.as_deref(), Some("cuda device 0: device lost"));
    assert_eq!(batch.counter.alive.get(), 0);

    // If the device fails on a later run, completed earlier documents keep their outputs.
    let mut later = ScriptedBatch::new(sizes.len(), 3, tracked_pack(&sizes), |run, _| {
        if run[0].ids[0] >= 4 { Err("device lost on run 2".into()) } else { Ok(named(run)) }
    });
    let got = run_batch(&mut later);
    assert_eq!(later.score_calls, 4, "run 1 succeeded, run 2 failed once and retried twice");
    assert_eq!(got[0], Ok(vec![1]));
    assert_eq!(got[1], Ok(vec![2, 3]));
    assert!(got[2..].iter().all(|r| r == &Err("device lost on run 2".into())));
    assert_eq!(later.counter.alive.get(), 0);
}

#[test]
fn a_poisoned_session_stops_retrying_without_hitting_remaining_documents() {
    let sizes = [1, 1, 1, 1];
    let mut poisoned_in_batch = ScriptedBatch::new(sizes.len(), 4, tracked_pack(&sizes), |_, poisoned| {
        poisoned.set(true);
        Err("encoder session poisoned".into())
    });
    let got = run_batch(&mut poisoned_in_batch);
    assert_eq!(poisoned_in_batch.score_calls, 1, "poisoned batch run stops before per-document retries");
    assert!(got.iter().all(|r| r == &Err("encoder session poisoned".into())));
    assert_eq!(poisoned_in_batch.telemetry.failed_runs, 1);
    assert_eq!(poisoned_in_batch.counter.alive.get(), 0);

    // Poisoning on the first document retry stops even if the error message changed.
    let mut poisoned_on_retry = ScriptedBatch::new(sizes.len(), 4, tracked_pack(&sizes), |run, poisoned| {
        if run.len() > 1 {
            Err("batch failure".into())
        } else {
            poisoned.set(true);
            Err("retry poisoned session".into())
        }
    });
    let got = run_batch(&mut poisoned_on_retry);
    assert_eq!(poisoned_on_retry.score_calls, 2);
    assert!(got.iter().all(|r| r == &Err("retry poisoned session".into())));
    assert_eq!(poisoned_on_retry.counter.alive.get(), 0);
}

#[test]
fn batch_only_and_single_bad_document_failures_record_telemetry_and_isolate_retries() {
    // Fails only when window count > 1: retries all succeed, and initial failure is recorded.
    let sizes = [1, 1, 1, 1];
    let mut batch_only = ScriptedBatch::new(sizes.len(), 4, tracked_pack(&sizes), |run, _| {
        if run.len() > 1 { Err("multi-row kernel failure".into()) } else { Ok(named(run)) }
    });
    let got = run_batch(&mut batch_only);
    assert_eq!(got, [Ok(vec![1]), Ok(vec![2]), Ok(vec![3]), Ok(vec![4])]);
    assert_eq!(
        batch_only.telemetry,
        BatchRunTelemetry {
            failed_runs: 1,
            first_error: Some("multi-row kernel failure".into()),
            last_error: Some("multi-row kernel failure".into()),
        }
    );
    assert_eq!(batch_only.counter.alive.get(), 0);

    // One bad document (window 3 in doc 1) with a constant error message still isolates doc 1.
    let mixed_sizes = [1, 2, 1, 1];
    let mut isolated = ScriptedBatch::new(mixed_sizes.len(), 4, tracked_pack(&mixed_sizes), |run, _| {
        if run.iter().any(|p| p.ids[0] == 3) { Err("non-finite span logit".into()) } else { Ok(named(run)) }
    });
    let got = run_batch(&mut isolated);
    assert_eq!(got, [Ok(vec![1]), Err("non-finite span logit".into()), Ok(vec![4]), Ok(vec![5])]);
    assert_eq!(isolated.telemetry.failed_runs, 1);
    assert_eq!(isolated.telemetry.first_error.as_deref(), Some("non-finite span logit"));
    assert_eq!(isolated.counter.alive.get(), 0);
}

/// Fails every run that holds window `bad` with one constant message, as
/// a document-specific error such as a non-finite head score does.
fn fails_with_window(bad: u32) -> impl FnMut(&[&PackedInput], &Cell<bool>) -> Result<Vec<Vec<Candidate>>, String> {
    move |run, _| {
        if run.iter().any(|p| p.ids[0] == bad) { Err("gliner non-finite span score".into()) } else { Ok(named(run)) }
    }
}

#[test]
fn a_bad_first_document_whose_error_repeats_on_retry_keeps_later_documents() {
    let bad = || Err("gliner non-finite span score".to_owned());

    let sizes = [1, 1, 1, 1];
    let mut first_in_batch = ScriptedBatch::new(sizes.len(), 4, tracked_pack(&sizes), fails_with_window(1));
    let got = run_batch(&mut first_in_batch);
    assert_eq!(got, [bad(), Ok(vec![2]), Ok(vec![3]), Ok(vec![4])]);
    assert_eq!(first_in_batch.score_calls, 5, "one run plus one retry per document");
    assert_eq!(first_in_batch.counter.alive.get(), 0);

    // The bad document opens the second run: the documents after that run
    // are still packed and scored, not failed unpacked.
    let sizes = [1, 1, 1, 1, 1, 1];
    let mut first_in_later_run = ScriptedBatch::new(sizes.len(), 2, tracked_pack(&sizes), fails_with_window(3));
    let got = run_batch(&mut first_in_later_run);
    assert_eq!(got, [Ok(vec![1]), Ok(vec![2]), bad(), Ok(vec![4]), Ok(vec![5]), Ok(vec![6])]);
    assert!(first_in_later_run.steps.contains(&Step::Pack(5)));
    assert_eq!(first_in_later_run.counter.alive.get(), 0);

    // An empty document beside the bad one keeps its own empty result.
    let sizes = [1, 1, 0, 1];
    let mut with_empty = ScriptedBatch::new(sizes.len(), 2, tracked_pack(&sizes), fails_with_window(1));
    let got = run_batch(&mut with_empty);
    assert_eq!(got, [bad(), Ok(vec![2]), Ok(Vec::new()), Ok(vec![3])]);
}

#[test]
fn a_poison_flag_set_before_the_batch_does_not_abort_it() {
    let sizes = [1, 1, 1, 1];
    let mut isolated = ScriptedBatch::new(sizes.len(), 4, tracked_pack(&sizes), fails_with_window(2));
    isolated.poisoned.set(true);
    let got = run_batch(&mut isolated);
    assert_eq!(got, [Ok(vec![1]), Err("gliner non-finite span score".into()), Ok(vec![3]), Ok(vec![4])]);

    // A single-document run that fails keeps the error on that document.
    let mut single = ScriptedBatch::new(sizes.len(), 1, tracked_pack(&sizes), fails_with_window(1));
    single.poisoned.set(true);
    let got = run_batch(&mut single);
    assert_eq!(got, [Err("gliner non-finite span score".into()), Ok(vec![2]), Ok(vec![3]), Ok(vec![4])]);

    // A dead device still stops after the first two document retries.
    let mut dead = ScriptedBatch::new(sizes.len(), 4, tracked_pack(&sizes), |_, _| Err("device lost".into()));
    dead.poisoned.set(true);
    let got = run_batch(&mut dead);
    assert_eq!(dead.score_calls, 3);
    assert!(got.iter().all(|r| r == &Err("device lost".into())));
}
