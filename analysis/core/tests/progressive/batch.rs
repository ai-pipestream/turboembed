//! A failure in a batch of documents: which steps it names when the
//! documents lack their inputs for different reasons.

use super::put_off::{english, with_language};
use super::*;

/// Makes the language, and declines a document that asks it to.
struct LanguageOrDecline;
impl Annotator for LanguageOrDecline {
    const ID: &'static str = "test:language-or-decline";
    type Reads = (View,);
    type Writes = (Language,);

    fn annotate(&self, (view,): (&View,)) -> Result<(Language,), Error> {
        if view.text().contains("DECLINE") {
            return Err(Error::Skipped("declined".into()));
        }
        Ok((english(),))
    }
}

/// Makes the language where the document has tokens and a second
/// language, the one named "other".
struct LanguageOfTokens;
impl Annotator for LanguageOfTokens {
    const ID: &'static str = "test:language-of-tokens";
    type Reads = (Tokens, Language);
    type Writes = (Language,);

    fn annotate(&self, _: (&Tokens, &Language)) -> Result<(Language,), Error> {
        Ok((english(),))
    }
}

/// Copies the language where the document has the other one too.
struct CopyWithOther;
impl Annotator for CopyWithOther {
    const ID: &'static str = "test:copy-with-other";
    type Reads = (Language, Language);
    type Writes = (Language,);

    fn annotate(&self, (language, _): (&Language, &Language)) -> Result<(Language,), Error> {
        Ok((Language { code: language.code.clone(), score: language.score.clone() },))
    }
}

fn copy_with_other() -> Bound<CopyWithOther> {
    Bound::new(CopyWithOther).read(1, "other").write(0, "copy")
}

/// Declines every document: written as the language named "other", it
/// leaves that layer skipped on all of them, and no step fails for it.
struct NoOther;
impl Annotator for NoOther {
    const ID: &'static str = "test:no-other";
    type Reads = (View,);
    type Writes = (Language,);

    fn annotate(&self, _: (&View,)) -> Result<(Language,), Error> {
        Err(Error::Skipped("declined".into()))
    }
}

/// The events of a run over `docs` after the sentences: each step,
/// whether it failed, and the steps it named. The step behind `held`
/// reports after the other language is declined.
fn events(
    analyzer: &Analyzer,
    docs: &mut [Document],
    held: &AtomicBool,
) -> Vec<(&'static str, bool, Vec<&'static str>)> {
    let mut events = Vec::new();
    analyzer.run_progressive(docs, &AtomicBool::new(false), |ev| {
        if ev.timing.step_id == NoOther::ID {
            held.store(true, Ordering::SeqCst);
        }
        if ev.timing.step_id != "test:sentences" {
            events.push((ev.timing.step_id, ev.failure.is_some(), ev.skipped_dependents));
        }
    });
    events
}

/// A failure on one document does not claim what another document lost
/// to a decline. The language step's store is refused on the first
/// document, whose language came with it and stays, and it declines the
/// second. The step that copies the language runs on neither: no
/// document has the other language, and the second has no language at
/// all. The refusal stops it on neither, so it is not the failed step's
/// dependent and reports for itself.
#[test]
fn a_failure_on_one_document_does_not_claim_a_decline_on_another() {
    let (copy, open) = (Key::<Language>::named("copy").id(), Arc::new(AtomicBool::new(false)));
    let analyzer = Analyzer::builder()
        .step(Bound::new(NoOther).write(0, "other"))
        .add(Held(LanguageOrDecline, open.clone()))
        .step(copy_with_other())
        .build()
        .unwrap();
    let mut docs = vec![with_language("Hello world"), Document::new("DECLINE now")];
    let declined = (NoOther::ID, false, vec![]);
    let all = [declined, (LanguageOrDecline::ID, true, vec![]), (CopyWithOther::ID, false, vec![])];
    assert_eq!(events(&analyzer, &mut docs, &open), all);
    for doc in &docs {
        assert!(matches!(doc.status(copy), Some(Status::Skipped(_))));
    }
}

/// What a skipped step would have written is lost to the failure only on
/// the documents where the failure stopped that step. No document has the
/// other language, and the step that declines it stored that on its own:
/// the decline stops no step for the failure. The tokenizer fails on the
/// first document, so the step that makes the language from tokens and
/// the other language is stopped there, but on the second it is the
/// decline alone that stops it, and a decline does not count. It reports
/// for itself: its store over the language the first document came with
/// is refused, and it names no one. The step that copies the language is
/// not stopped on either document by the failure, and reports for itself
/// too.
#[test]
fn a_failure_takes_a_skipped_steps_layers_only_where_it_stopped_the_step() {
    let (copy, open) = (Key::<Language>::named("copy").id(), Arc::new(AtomicBool::new(false)));
    let analyzer = Analyzer::builder()
        .add(Sentencer)
        .step(Bound::new(NoOther).write(0, "other"))
        .add(Held(Tokenizer { fail_on_marker: true }, open.clone()))
        .step(Bound::new(LanguageOfTokens).read(1, "other"))
        .step(copy_with_other())
        .build()
        .unwrap();
    let mut docs = vec![with_language("FAIL_TOKENS now"), Document::new("Hello world")];
    let by_tokens = ("test:tokens", true, vec![]);
    let by_language = (LanguageOfTokens::ID, true, vec![]);
    let all = [(NoOther::ID, false, vec![]), by_tokens, by_language, (CopyWithOther::ID, false, vec![])];
    assert_eq!(events(&analyzer, &mut docs, &open), all);
    assert!(docs[0].present(Key::<Language>::DEFAULT.id()));
    assert!(matches!(docs[1].status(Key::<Language>::DEFAULT.id()), Some(Status::Skipped(_))));
    for doc in &docs {
        assert!(matches!(doc.status(copy), Some(Status::Skipped(_))));
    }
}
