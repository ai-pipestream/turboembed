//! A failure's scan of the steps not yet started asks about each step
//! once, however many paths lead to it.

use std::any::Any;
use std::sync::mpsc;

use turbo_analysis::annotate::AnchorUse;
use turbo_analysis::{KeyId, Step};

use super::order::CopyLanguage;
use super::*;

/// Makes a language of two.
struct JoinLanguages;
impl Annotator for JoinLanguages {
    const ID: &'static str = "test:join-languages";
    type Reads = (Language, Language);
    type Writes = (Language,);

    fn annotate(&self, (left, _): (&Language, &Language)) -> Result<(Language,), Error> {
        Ok((Language { code: left.code.clone(), score: left.score.clone() },))
    }
}

/// Forty diamonds sit one behind the other: two steps copy the language
/// below them and a third joins the copies. The language at the bottom is
/// held until the tokenizer has failed the first document, so the failure
/// is scanned while every diamond waits and none lacks an input. A scan
/// that followed each path would ask about the bottom 2^40 times for the
/// last join alone; one that asks about a step once ends at once. The
/// failure stops none of them, and each runs on both documents.
#[test]
fn a_failure_scan_asks_about_a_shared_ancestor_once() {
    const DIAMONDS: usize = 40;
    let name = |kind: &str, at: usize| -> &'static str { Box::leak(format!("{kind}-{at}").into_boxed_str()) };
    let held = Arc::new(AtomicBool::new(false));
    let mut builder = Analyzer::builder()
        .add(Sentencer)
        .add(Tokenizer { fail_on_marker: true })
        .step(Bound::new(Held(LangDetector, held.clone())).write(0, name("join", 0)));
    for at in 1..=DIAMONDS {
        let (below, left, right) = (name("join", at - 1), name("left", at), name("right", at));
        builder = builder
            .step(Bound::new(CopyLanguage).read(0, below).write(0, left))
            .step(Bound::new(CopyLanguage).read(0, below).write(0, right))
            .step(Bound::new(JoinLanguages).read(0, left).read(1, right).write(0, name("join", at)));
    }
    let analyzer = builder.build().unwrap();

    let (done, finished) = mpsc::channel();
    std::thread::spawn(move || {
        let mut docs = vec![Document::new("FAIL_TOKENS now"), Document::new("Hello world")];
        let mut named = None;
        analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |event| {
            if event.timing.step_id == Tokenizer::ID {
                held.store(true, Ordering::SeqCst);
                named = Some(event.skipped_dependents);
            }
        });
        let last = Key::<Language>::named(name("join", DIAMONDS)).id();
        let _ = done.send((named, docs.iter().all(|doc| doc.present(last))));
    });
    let (named, all_ran) = finished.recv_timeout(Duration::from_secs(60)).expect("the scan of forty diamonds ends");
    assert_eq!(named, Some(vec![]));
    assert!(all_ran);
}

struct CountReads<S>(S, Arc<AtomicUsize>);

impl<S: Step> Step for CountReads<S> {
    fn id(&self) -> &'static str {
        self.0.id()
    }
    fn reads(&self) -> Vec<KeyId> {
        self.1.fetch_add(1, Ordering::SeqCst);
        self.0.reads()
    }
    fn required(&self) -> Vec<bool> {
        self.0.required()
    }
    fn writes(&self) -> Vec<KeyId> {
        self.0.writes()
    }
    fn anchors(&self) -> Vec<AnchorUse> {
        self.0.anchors()
    }
    fn compute(&self, docs: &[Document]) -> Box<dyn Any + Send> {
        self.0.compute(docs)
    }
    fn store(&self, out: Box<dyn Any + Send>, docs: &mut [Document], status: &mut [Result<(), Error>]) {
        self.0.store(out, docs, status);
    }
}

#[test]
fn a_failure_scan_reuses_its_answer_across_pending_consumers() {
    let held = Arc::new(AtomicBool::new(false));
    let reads = Arc::new(AtomicUsize::new(0));
    let analyzer = Analyzer::builder()
        .add(Sentencer)
        .add(Tokenizer { fail_on_marker: true })
        .step(CountReads(Bound::new(Held(LangDetector, held.clone())), reads.clone()))
        .step(Bound::new(CopyLanguage).write(0, "left"))
        .step(Bound::new(CopyLanguage).write(0, "right"))
        .add(Tagger)
        .step(Bound::new(JoinLanguages).read(0, "left").read(1, "right").write(0, "join"))
        .build()
        .unwrap();

    let mut docs = [Document::new("FAIL_TOKENS now"), Document::new("FAIL_TOKENS too")];
    let mut scan = None;
    let results = analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |event| {
        if event.timing.step_id == Sentencer::ID {
            // The producer is already running. Only the failure scan asks
            // for its reads before the tokenizer event releases it.
            reads.store(0, Ordering::SeqCst);
        } else if event.timing.step_id == Tokenizer::ID {
            scan = Some((event.skipped_dependents, reads.load(Ordering::SeqCst)));
            held.store(true, Ordering::SeqCst);
        }
    });

    assert!(results.iter().all(Result::is_err));
    assert!(docs.iter().all(|doc| doc.present(Key::<Language>::named("join").id())));
    assert_eq!(scan, Some((vec![Tagger::ID], 1)));
}

#[test]
fn a_skip_through_a_later_input_invalidates_an_earlier_prediction() {
    let held = Arc::new(AtomicBool::new(false));
    let late = Key::<Language>::named("late").id();
    let middle = Key::<Language>::named("middle").id();
    let end = Key::<Language>::named("end").id();
    let analyzer = Analyzer::builder()
        .step(Bound::new(Held(LangDetector, held.clone())).write(0, "held"))
        // The probe asks about middle before the scan names source.
        .step(Bound::new(JoinLanguages).read(0, "middle").read(1, "held").write(0, "probe"))
        .step(Bound::new(JoinLanguages).read(0, "held").read(1, "late").write(0, "source"))
        .step(Bound::new(CopyLanguage).read(0, "source").write(0, "middle"))
        .step(Bound::new(CopyLanguage).read(0, "middle").write(0, "end"))
        .step(Bound::new(LangDetector).write(0, "late"))
        .build_unvalidated();
    analyzer.validate_dag().unwrap();

    let mut docs = [Document::new("Hello"), Document::new("World")];
    for doc in &mut docs {
        doc.skip(late, "came skipped".into(), Provenance::by("test:given")).unwrap();
    }
    // The middle producer can run on the second document, but its existing
    // skipped output still blocks end there.
    docs[1].add(&Key::named("source"), super::put_off::english(), Provenance::by("test:given")).unwrap();
    docs[1].skip(middle, "came skipped".into(), Provenance::by("test:given")).unwrap();

    let mut staged = docs.clone();
    let mut named = None;
    let mut end_events = 0;
    let results = analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |event| {
        if event.timing.written == [late] {
            held.store(true, Ordering::SeqCst);
            named = Some(event.skipped_dependents);
        }
        if event.timing.written == [end] {
            end_events += 1;
        }
    });
    // Each result is the document's first failure in stage order, not the
    // late refusal that completes first.
    assert_eq!(results, [Err(Error::Missing(middle)), Err(Error::Duplicate(Key::<Language>::named("source").id()))]);
    assert_eq!(analyzer.run_staged(&mut staged), results);
    assert_eq!(named, Some(vec![JoinLanguages::ID, CopyLanguage::ID]));
    assert_eq!(end_events, 0);
    assert!(docs.iter().all(|d| matches!(d.status(end), Some(Status::Skipped(_)))));
}
