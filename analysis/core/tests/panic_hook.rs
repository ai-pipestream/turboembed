//! What a host's panic hook is told by `panic_is_contained` (#4831), for
//! the catches an annotator's own catch does not cover: the DAG
//! scheduler's catch around a step on a pool worker, the conditional
//! step's catch around its predicate, and a step no catch covers.

use std::any::Any;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, mpsc};
use std::thread::ThreadId;
use std::time::Duration;

use turbo_analysis::annotate::AnchorUse;
use turbo_analysis::evidence::{EvidenceStep, Evidenced};
use turbo_analysis::{
    Analyzer, ConditionalAnnotator, Document, Error, Key, KeyId, Layer, Provenance, Span, Status, Step, ViewId,
    panic_is_contained,
};
use turbo_analysis_layers::{Language, Strs};

/// Every panic of these tests carries this, so the hook leaves the rest
/// to the hook that was there before.
const MARK: &str = "panic_hook test: ";

static HOOK: Mutex<()> = Mutex::new(());

/// Runs `f` under a hook that records, for each panic of these tests,
/// what `panic_is_contained` said and the thread it was raised on.
fn hooked<R>(f: impl FnOnce() -> R) -> (R, Vec<(bool, ThreadId)>) {
    let _one = HOOK.lock().unwrap_or_else(|e| e.into_inner());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let previous = Arc::new(std::panic::take_hook());
    let (record, forward) = (Arc::clone(&seen), Arc::clone(&previous));
    std::panic::set_hook(Box::new(move |info| {
        if !info.payload_as_str().is_some_and(|text| text.starts_with(MARK)) {
            return forward(info);
        }
        record.lock().unwrap().push((panic_is_contained(), std::thread::current().id()));
    }));
    let out = f();
    drop(std::panic::take_hook());
    std::panic::set_hook(Box::new(move |info| previous(info)));
    let seen = std::mem::take(&mut *seen.lock().unwrap());
    (out, seen)
}

fn language_key() -> Key<Language> {
    Key::<Language>::DEFAULT
}

/// A step written out by hand, with no catch of its own: its computation
/// panics when told to, and otherwise it stores the language.
struct ByHand {
    panics: bool,
}

impl Step for ByHand {
    fn id(&self) -> &'static str {
        "test:by-hand"
    }
    fn reads(&self) -> Vec<KeyId> {
        Vec::new()
    }
    fn required(&self) -> Vec<bool> {
        Vec::new()
    }
    fn writes(&self) -> Vec<KeyId> {
        vec![language_key().id()]
    }
    fn anchors(&self) -> Vec<AnchorUse> {
        vec![AnchorUse::None]
    }
    fn compute(&self, _: &[Document]) -> Box<dyn Any + Send> {
        assert!(!self.panics, "{MARK}a step with no catch of its own");
        Box::new(())
    }
    fn store(&self, _: Box<dyn Any + Send>, docs: &mut [Document], status: &mut [Result<(), Error>]) {
        for (doc, status) in docs.iter_mut().zip(status) {
            let mut code = Strs::default();
            code.push("eng");
            let stored = doc.add(&language_key(), Language { code, score: vec![0.99] }, Provenance::by(self.id()));
            if status.is_ok() {
                *status = stored;
            }
        }
    }
}

fn two_documents() -> Vec<Document> {
    vec![Document::new("one"), Document::new("two")]
}

fn panicked(results: &[Result<(), Error>]) -> bool {
    results.len() == 2 && results.iter().all(|r| matches!(r, Err(e) if e.to_string().contains("panicked")))
}

/// The scheduler's own catch, on a pool worker: the step has none, so
/// this is the catch that makes the panic the documents' error.
#[test]
fn a_step_that_panics_on_a_pool_worker_is_contained() {
    let analyzer = Analyzer::builder().step(ByHand { panics: true }).build().unwrap();
    let me = std::thread::current().id();
    for workers in [1usize, 2, 4] {
        let mut docs = two_documents();
        let (results, seen) = hooked(|| analyzer.run_with_workers(&mut docs, workers));
        assert!(panicked(&results), "{workers} workers: {results:?}");
        assert_eq!(seen.len(), 1, "{workers} workers: {seen:?}");
        assert!(seen[0].0, "{workers} workers: the scheduler caught a panic reported as not contained");
        assert_ne!(seen[0].1, me, "{workers} workers: the step ran on the calling thread");
    }
}

/// The same step run stage by stage is under no catch of the library: its
/// panic unwinds into the caller, and the hook is told so.
#[test]
fn a_step_panic_that_reaches_the_caller_is_not_contained() {
    let analyzer = Analyzer::builder().step(ByHand { panics: true }).build().unwrap();
    let mut docs = two_documents();
    let (reached_caller, seen) =
        hooked(|| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| analyzer.run_staged(&mut docs))).is_err());
    assert!(reached_caller, "the staged run caught the panic of a step with no catch");
    assert_eq!(seen.iter().map(|&(contained, _)| contained).collect::<Vec<_>>(), [false]);
}

/// The conditional step's catch around its predicate, stage by stage on
/// the calling thread and on pool workers.
#[test]
fn a_predicate_that_panics_is_contained() {
    let conditional = || ConditionalAnnotator::new("panics", |_| panic!("{MARK}a predicate"), ByHand { panics: false });
    let analyzer = Analyzer::builder().step(conditional()).build().unwrap();
    for workers in [0usize, 1, 4] {
        let mut docs = two_documents();
        let (results, seen) = hooked(|| match workers {
            0 => analyzer.run_staged(&mut docs),
            n => analyzer.run_with_workers(&mut docs, n),
        });
        assert!(panicked(&results), "{workers} workers: {results:?}");
        assert!(!seen.is_empty(), "{workers} workers: the predicate did not run");
        assert!(seen.iter().all(|&(contained, _)| contained), "{workers} workers: {seen:?}");
    }
    // After all of that, a panic outside the library is still not contained.
    let (_, seen) = hooked(|| std::panic::catch_unwind(|| panic!("{MARK}the host")).is_err());
    assert_eq!(seen.iter().map(|&(contained, _)| contained).collect::<Vec<_>>(), [false]);
}

/// A predicate that panics while the conditional step works out its
/// expected provenance is caught too, and reported as contained, but it
/// fails no document there: the step falls back to its base provenance.
/// Run on the same document, the predicate is asked again and its panic
/// is the document's error.
#[test]
fn a_predicate_that_panics_for_the_provenance_is_contained_and_fails_the_document_when_run() {
    let conditional = ConditionalAnnotator::new("panics", |_| panic!("{MARK}a predicate"), ByHand { panics: false });
    let mut doc = Document::new("one");
    let (provenance, seen) = hooked(|| conditional.expected_provenance(&doc));
    assert_eq!(provenance.annotator, ConditionalAnnotator::ID);
    assert_eq!(seen.iter().map(|&(contained, _)| contained).collect::<Vec<_>>(), [true]);
    assert_eq!(doc.status(language_key().id()), None, "working out the provenance changed the document");
    assert!(!panic_is_contained());

    let (result, seen) = hooked(|| conditional.run_one(&mut doc));
    assert!(matches!(&result, Err(e) if e.to_string().contains("panicked")), "{result:?}");
    assert!(!seen.is_empty() && seen.iter().all(|&(contained, _)| contained), "{seen:?}");
}

/// Runs the progressive run on its own thread with a watchdog: a run that
/// waits forever on a step that never sends fails the test here instead
/// of hanging it (#4836).
fn with_watchdog<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || tx.send(work()));
    rx.recv_timeout(Duration::from_secs(30)).expect("the progressive run hung: a step never sent its outcome")
}

/// The progressive run's own catch, on its scoped thread: the step has
/// none, so without this catch the run would wait forever on a sender
/// that never comes, with `inflight` stuck above zero (#4836).
#[test]
fn a_step_that_panics_in_the_progressive_run_is_contained() {
    let me = std::thread::current().id();
    let ((first, first_docs, second), seen) = hooked(|| {
        with_watchdog(move || {
            let analyzer = Analyzer::builder().step(ByHand { panics: true }).build().unwrap();
            let cancel = AtomicBool::new(false);
            let mut docs = two_documents();
            let first = analyzer.run_progressive(&mut docs, &cancel, |_| {});
            // The run came back, so its channel and inflight count are
            // gone with it. A second run on the same analyzer must come
            // back too, with the same documents' error.
            let first_docs = docs;
            let mut docs = two_documents();
            let second = analyzer.run_progressive(&mut docs, &cancel, |_| {});
            (first, first_docs, second)
        })
    });
    assert!(panicked(&first), "{first:?}");
    assert!(panicked(&second), "{second:?}");
    for doc in &first_docs {
        assert!(
            matches!(doc.status(language_key().id()), Some(Status::Failed(_))),
            "the panic is not the document's error for the step's layer"
        );
    }
    assert_eq!(seen.len(), 2, "{seen:?}");
    assert!(seen.iter().all(|&(contained, _)| contained), "a caught panic was reported as not contained: {seen:?}");
    assert!(seen.iter().all(|&(_, thread)| thread != me), "the step ran on the calling thread");
    assert!(!panic_is_contained());
}

/// The same panic, raised inside an `EvidenceStep` by the layer it builds
/// evidence for: the step has no catch of its own either, and the run
/// still cannot hang (#4836).
struct PanicEvidence;

impl Layer for PanicEvidence {
    const ID: &'static str = "test:panic-evidence";
    fn len(&self) -> usize {
        1
    }
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
}

impl Evidenced for PanicEvidence {
    fn evidence_spans(
        &self,
        _: &Document,
        _: &Provenance,
        _: &mut Vec<u32>,
        _: &mut Vec<Span>,
    ) -> Result<ViewId, Error> {
        panic!("{MARK}an evidence step with no catch of its own");
    }
    fn raw_scores(&self, _: &Provenance, _: &mut Vec<(u32, f64)>) {}
}

/// Writes `PanicEvidence`, so the analyzer takes the `EvidenceStep` that
/// reads it and the progressive run drives the panic on its own thread.
struct ProducePanicEvidence;

impl Step for ProducePanicEvidence {
    fn id(&self) -> &'static str {
        "test:produce-panic-evidence"
    }
    fn reads(&self) -> Vec<KeyId> {
        Vec::new()
    }
    fn required(&self) -> Vec<bool> {
        Vec::new()
    }
    fn writes(&self) -> Vec<KeyId> {
        vec![Key::<PanicEvidence>::DEFAULT.id()]
    }
    fn anchors(&self) -> Vec<AnchorUse> {
        vec![AnchorUse::None]
    }
    fn compute(&self, _: &[Document]) -> Box<dyn Any + Send> {
        Box::new(())
    }
    fn store(&self, _: Box<dyn Any + Send>, docs: &mut [Document], status: &mut [Result<(), Error>]) {
        for (doc, status) in docs.iter_mut().zip(status) {
            let stored = doc.add(&Key::<PanicEvidence>::DEFAULT, PanicEvidence, Provenance::by(self.id()));
            if status.is_ok() {
                *status = stored;
            }
        }
    }
}

#[test]
fn an_evidence_step_that_panics_in_the_progressive_run_is_contained() {
    let me = std::thread::current().id();
    let ((results, docs), seen) = hooked(|| {
        with_watchdog(move || {
            let step = EvidenceStep::new(Key::<PanicEvidence>::DEFAULT);
            let out = step.output();
            let analyzer = Analyzer::builder().step(ProducePanicEvidence).step(step).build().unwrap();
            let mut docs = two_documents();
            let cancel = AtomicBool::new(false);
            let results = analyzer.run_progressive(&mut docs, &cancel, |ev| {
                if ev.timing.step_id == EvidenceStep::<PanicEvidence>::ID {
                    assert!(ev.failure.is_some(), "the panic is not the step event's failure");
                }
            });
            (results, (docs, out))
        })
    });
    assert!(panicked(&results), "{results:?}");
    let (docs, out) = docs;
    for doc in &docs {
        assert!(
            matches!(doc.status(out.id()), Some(Status::Failed(_))),
            "the panic is not the document's error for the evidence layer"
        );
    }
    assert_eq!(seen.len(), 1, "{seen:?}");
    assert!(seen[0].0, "the caught panic was reported as not contained: {seen:?}");
    assert_ne!(seen[0].1, me, "the step ran on the calling thread");
    assert!(!panic_is_contained());
}
