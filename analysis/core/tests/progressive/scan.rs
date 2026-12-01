//! A failure's scan of the steps not yet started asks about each step
//! once, however many paths lead to it.

use std::sync::mpsc;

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
