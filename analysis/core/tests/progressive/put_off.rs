//! A step put off behind a failure, where a layer came with the
//! document: what the failure names, and what is reported after.

use std::any::Any;

use turbo_analysis::annotate::AnchorUse;
use turbo_analysis::{KeyId, Layer, Step};

use super::*;

pub(super) fn english() -> Language {
    let mut code = Strs::default();
    code.push("eng");
    Language { code, score: vec![0.99] }
}

/// A document that came with its language.
pub(super) fn with_language(text: &str) -> Document {
    let mut d = Document::new(text);
    d.add(&Key::<Language>::DEFAULT, english(), Provenance::by("test:given")).unwrap();
    d
}

/// Makes the language from the tokens and the sentence vectors.
struct LanguageOfBoth;
impl Annotator for LanguageOfBoth {
    const ID: &'static str = "test:language-of-both";
    type Reads = (Tokens, Vectors<Sentences>);
    type Writes = (Language,);

    fn annotate(&self, _: (&Tokens, &Vectors<Sentences>)) -> Result<(Language,), Error> {
        Ok((english(),))
    }
}

/// Copies the language it reads, or fails.
struct LanguageCopy {
    fails: bool,
}
impl Annotator for LanguageCopy {
    const ID: &'static str = "test:language-copy";
    type Reads = (Language,);
    type Writes = (Language,);

    fn annotate(&self, (language,): (&Language,)) -> Result<(Language,), Error> {
        if self.fails {
            return Err(Error::Annotator { annotator: Self::ID, detail: "no copy".into() });
        }
        Ok((Language { code: language.code.clone(), score: language.score.clone() },))
    }
}

/// A layer that came with the document is there for the steps that read
/// it, though the step that would have made it is skipped. The tokenizer
/// fails, so the step that makes the language is skipped, and its skip is
/// refused: the language came with the document. The step that copies
/// the language runs on it and is no dependent of the tokenizer, and a
/// failure of its own is reported. Each round holds the tokenizer or the
/// embedder until the other has reported, so the step that makes the
/// language is skipped on the spot in one and put off in the other.
#[test]
fn a_layer_that_came_with_the_document_keeps_its_readers_running() {
    let copy = Key::<Language>::named("copy").id();
    let rounds = ["test:tokens", "test:sentence-embed"].into_iter().flat_map(|held| [(held, false), (held, true)]);
    for (held, fails) in rounds {
        let open = Arc::new(AtomicBool::new(false));
        let gate = |step: &str| if step == held { open.clone() } else { Arc::new(AtomicBool::new(true)) };
        let embedder = SlowSentenceEmbedder { sleep_ms: 0, ran: Arc::default() };
        let analyzer = Analyzer::builder()
            .add(Sentencer)
            .add(Held(Tokenizer { fail_on_marker: true }, gate("test:tokens")))
            .add(Held(embedder, gate("test:sentence-embed")))
            .add(LanguageOfBoth)
            .step(Bound::new(LanguageCopy { fails }).write(0, "copy"))
            .build()
            .unwrap();
        let mut docs = vec![with_language("FAIL_TOKENS now")];
        let mut events = Vec::new();
        analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
            if ["test:tokens", "test:sentence-embed"].contains(&ev.timing.step_id) {
                open.store(true, Ordering::SeqCst);
            }
            if ["test:tokens", "test:language-copy"].contains(&ev.timing.step_id) {
                events.push((ev.timing.step_id, ev.failure.is_some(), ev.skipped_dependents));
            }
        });
        let by_tokens = ("test:tokens", true, vec!["test:language-of-both"]);
        assert_eq!(events, [by_tokens, ("test:language-copy", fails, vec![])], "{held} held, fails: {fails}");
        assert!(docs[0].present(Key::<Language>::DEFAULT.id()), "{held} held, fails: {fails}");
        assert_eq!(docs[0].present(copy), !fails, "{held} held, fails: {fails}");
    }
}

/// A step skipped for a failure is reported once, as the failed step's
/// dependent, whatever state its own layer came in and whichever of its
/// producers finished first. Its skip is stored or is refused by the
/// layer, and neither is a failure or an event of its own: it ran on no
/// document.
#[test]
fn a_skipped_dependent_is_reported_once_whatever_state_its_layer_came_in() {
    let language = Key::<Language>::DEFAULT;
    let states =
        [Status::Skipped("it came skipped".into()), Status::Failed(Error::Duplicate(language.id())), Status::Complete];
    let rounds = states.iter().flat_map(|came| ["test:tokens", "test:sentence-embed"].map(|held| (came, held)));
    for (came, held) in rounds {
        let open = Arc::new(AtomicBool::new(false));
        let gate = |step: &str| if step == held { open.clone() } else { Arc::new(AtomicBool::new(true)) };
        let embedder = SlowSentenceEmbedder { sleep_ms: 0, ran: Arc::default() };
        let analyzer = Analyzer::builder()
            .add(Sentencer)
            .add(Held(Tokenizer { fail_on_marker: true }, gate("test:tokens")))
            .add(Held(embedder, gate("test:sentence-embed")))
            .add(LanguageOfBoth)
            .build()
            .unwrap();
        let mut docs = vec![Document::new("FAIL_TOKENS now")];
        let by = Provenance::by("test:given");
        match came {
            Status::Skipped(why) => docs[0].skip(language.id(), why.clone(), by).unwrap(),
            Status::Failed(error) => docs[0].fail(language.id(), error.clone(), by).unwrap(),
            Status::Complete => docs[0].add(&language, english(), by).unwrap(),
        }
        let (mut failed, mut reported) = (Vec::new(), Vec::new());
        analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
            if ["test:tokens", "test:sentence-embed"].contains(&ev.timing.step_id) {
                open.store(true, Ordering::SeqCst);
            }
            reported.push(ev.timing.step_id);
            if ev.failure.is_some() {
                failed.push((ev.timing.step_id, ev.skipped_dependents));
            }
        });
        assert_eq!(failed, [("test:tokens", vec!["test:language-of-both"])], "{came:?}, {held} held");
        reported.sort_unstable();
        assert_eq!(reported, ["test:sentence-embed", "test:sentences", "test:tokens"], "{came:?}, {held} held");
        assert_eq!(docs[0].status(language.id()), Some(came), "{came:?}, {held} held");
    }
}

/// A step whose store is refused takes no step with it where the layer
/// it would have written is there all the same. The language came with
/// the document, complete, and the tokens came skipped: both stores are
/// refused. The step that reads both is skipped for want of tokens, and
/// is the tokenizer's dependent whichever of the two reports first.
#[test]
fn a_refused_store_over_a_complete_layer_names_no_step_that_reads_it() {
    let (language, tokens) = (Key::<Language>::DEFAULT.id(), Key::<Tokens>::DEFAULT.id());
    let by_language = ("test:lang", Some(Error::Duplicate(language)), vec![]);
    let by_tokens = ("test:tokens", Some(Error::Duplicate(tokens)), vec!["test:lemmas-by-language"]);
    for held in ["test:lang", "test:tokens"] {
        let open = Arc::new(AtomicBool::new(false));
        let gate = |step: &str| if step == held { open.clone() } else { Arc::new(AtomicBool::new(true)) };
        let analyzer = Analyzer::builder()
            .add(Held(LangDetector, gate("test:lang")))
            .add(Sentencer)
            .add(Held(Tokenizer { fail_on_marker: false }, gate("test:tokens")))
            .add(LemmasByLanguage)
            .build()
            .unwrap();
        let mut docs = vec![with_language("Hello world")];
        docs[0].skip(tokens, "it came skipped".into(), Provenance::by("test:given")).unwrap();
        let mut failed = Vec::new();
        analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
            if ev.failure.is_some() {
                open.store(true, Ordering::SeqCst);
                failed.push((ev.timing.step_id, ev.failure, ev.skipped_dependents));
            }
        });
        let first_then_held = if held == "test:lang" { [&by_tokens, &by_language] } else { [&by_language, &by_tokens] };
        assert_eq!(failed.iter().collect::<Vec<_>>(), first_then_held, "{held} held");
        assert!(matches!(docs[0].status(Key::<Lemmas>::DEFAULT.id()), Some(Status::Skipped(_))), "{held} held");
    }
}

/// A step put off is named once though a second failure settles the last
/// of its inputs. The tokenizer fails while the language is still being
/// made, so the step that reads both is put off and named. The
/// language's store is then refused, the layer having come with the
/// document, complete or skipped: that failure names no one, and the
/// step put off is stored skipped with it.
#[test]
fn a_step_put_off_is_named_by_the_first_failure_alone() {
    for complete in [true, false] {
        let open = Arc::new(AtomicBool::new(false));
        let analyzer = Analyzer::builder()
            .add(Sentencer)
            .add(Tokenizer { fail_on_marker: true })
            .add(Held(LangDetector, open.clone()))
            .add(LemmasByLanguage)
            .build()
            .unwrap();
        let mut docs = vec![Document::new("FAIL_TOKENS now")];
        if complete {
            docs = vec![with_language("FAIL_TOKENS now")];
        } else {
            let language = Key::<Language>::DEFAULT.id();
            docs[0].skip(language, "it came skipped".into(), Provenance::by("test:given")).unwrap();
        }
        let mut events = Vec::new();
        analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
            if ev.failure.is_some() {
                open.store(true, Ordering::SeqCst);
            }
            events.push((ev.timing.step_id, ev.failure.is_some(), ev.skipped_dependents));
        });
        let by_tokens = ("test:tokens", true, vec!["test:lemmas-by-language"]);
        let all = [("test:sentences", false, vec![]), by_tokens, ("test:lang", true, vec![])];
        assert_eq!(events, all, "complete: {complete}");
        assert!(matches!(docs[0].status(Key::<Lemmas>::DEFAULT.id()), Some(Status::Skipped(_))));
    }
}

/// A step that reads what a skipped step would have written is named
/// with it. The tokenizer fails, so the step that makes the language
/// from the tokens and the sentence vectors is skipped, and behind it
/// the step that copies the language, which the document does not have
/// yet. The tokenizer names both and neither has an event, whether the
/// first is stored skipped on the spot or waits for the embedder.
#[test]
fn a_failed_step_names_the_steps_behind_a_step_put_off() {
    let (language, copy) = (Key::<Language>::DEFAULT.id(), Key::<Language>::named("copy").id());
    for held in ["test:tokens", "test:sentence-embed"] {
        let open = Arc::new(AtomicBool::new(false));
        let gate = |step: &str| if step == held { open.clone() } else { Arc::new(AtomicBool::new(true)) };
        let embedder = SlowSentenceEmbedder { sleep_ms: 0, ran: Arc::default() };
        let analyzer = Analyzer::builder()
            .add(Sentencer)
            .add(Held(Tokenizer { fail_on_marker: true }, gate("test:tokens")))
            .add(Held(embedder, gate("test:sentence-embed")))
            .add(LanguageOfBoth)
            .step(Bound::new(LanguageCopy { fails: false }).write(0, "copy"))
            .build()
            .unwrap();
        let mut docs = vec![Document::new("FAIL_TOKENS now")];
        let (mut failed, mut reported) = (Vec::new(), Vec::new());
        analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
            if ["test:tokens", "test:sentence-embed"].contains(&ev.timing.step_id) {
                open.store(true, Ordering::SeqCst);
            }
            reported.push(ev.timing.step_id);
            if ev.failure.is_some() {
                failed.push((ev.timing.step_id, ev.skipped_dependents));
            }
        });
        let both = vec!["test:language-of-both", "test:language-copy"];
        assert_eq!(failed, [("test:tokens", both)], "{held} held");
        reported.sort_unstable();
        assert_eq!(reported, ["test:sentence-embed", "test:sentences", "test:tokens"], "{held} held");
        for key in [language, copy] {
            assert!(matches!(docs[0].status(key), Some(Status::Skipped(_))), "{held} held");
        }
    }
}

/// A step that can run on no document is the dependent of the failure
/// that stopped it on one of them. The tokenizer fails on the first
/// document, and the second came with its language skipped, so the step
/// that reads both layers runs on neither. It is the tokenizer's
/// dependent, though the second document has its tokens, and the refused
/// store of the language names no one, whichever reports first.
#[test]
fn a_step_stopped_on_one_document_by_a_failure_is_its_dependent() {
    let (language, lemmas) = (Key::<Language>::DEFAULT.id(), Key::<Lemmas>::DEFAULT.id());
    let by_language = ("test:lang", vec![]);
    let by_tokens = ("test:tokens", vec!["test:lemmas-by-language"]);
    for held in ["test:lang", "test:tokens"] {
        let open = Arc::new(AtomicBool::new(false));
        let gate = |step: &str| if step == held { open.clone() } else { Arc::new(AtomicBool::new(true)) };
        let analyzer = Analyzer::builder()
            .add(Held(LangDetector, gate("test:lang")))
            .add(Sentencer)
            .add(Held(Tokenizer { fail_on_marker: true }, gate("test:tokens")))
            .add(LemmasByLanguage)
            .build()
            .unwrap();
        let mut docs = vec![Document::new("FAIL_TOKENS now"), Document::new("Hello world")];
        docs[1].skip(language, "it came skipped".into(), Provenance::by("test:given")).unwrap();
        let (mut failed, mut reported) = (Vec::new(), Vec::new());
        analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
            reported.push(ev.timing.step_id);
            if ev.failure.is_some() {
                open.store(true, Ordering::SeqCst);
                failed.push((ev.timing.step_id, ev.skipped_dependents));
            }
        });
        let first_then_held = if held == "test:lang" { [&by_tokens, &by_language] } else { [&by_language, &by_tokens] };
        assert_eq!(failed.iter().collect::<Vec<_>>(), first_then_held, "{held} held");
        assert!(!reported.contains(&"test:lemmas-by-language"), "{held} held");
        for doc in &docs {
            assert!(matches!(doc.status(lemmas), Some(Status::Skipped(_))), "{held} held");
        }
    }
}

/// Makes the language where the document has its tokens. It is a step
/// written out by hand: its store adds the layer or skips it, and does
/// nothing else to the document.
struct LanguageByHand;
impl Step for LanguageByHand {
    fn id(&self) -> &'static str {
        "test:language-by-hand"
    }

    fn reads(&self) -> Vec<KeyId> {
        vec![Key::<Tokens>::DEFAULT.id()]
    }

    fn required(&self) -> Vec<bool> {
        vec![true]
    }

    fn writes(&self) -> Vec<KeyId> {
        vec![Key::<Language>::DEFAULT.id()]
    }

    fn anchors(&self) -> Vec<AnchorUse> {
        vec![AnchorUse::None]
    }

    fn compute(&self, _: &[Document]) -> Box<dyn Any + Send> {
        Box::new(())
    }

    fn store(&self, _: Box<dyn Any + Send>, docs: &mut [Document], status: &mut [Result<(), Error>]) {
        let key = Key::<Language>::DEFAULT;
        for (doc, status) in docs.iter_mut().zip(status) {
            let by = self.expected_provenance(doc);
            let stored = match doc.present(Key::<Tokens>::DEFAULT.id()) {
                true => doc.add(&key, english(), by),
                false => doc.skip(key.id(), "no tokens".into(), by),
            };
            if status.is_ok() {
                *status = stored;
            }
        }
    }
}

/// A layer that came with the document, and that a skipped step would
/// have written, is left as a run stage by stage leaves it: the same
/// record, with what a layer under a key the pipeline writes carries.
#[test]
fn a_skipped_step_leaves_a_layer_that_came_as_a_run_stage_by_stage_does() {
    let analyzer = Analyzer::builder()
        .add(Sentencer)
        .add(Tokenizer { fail_on_marker: true })
        .step(LanguageByHand)
        .build()
        .unwrap();
    let record = |doc: &Document| {
        let graph = export(doc, &codecs()).unwrap();
        graph.layers.into_iter().find(|l| l.layer == Language::NAME.id).unwrap()
    };
    let mut staged = vec![with_language("FAIL_TOKENS now")];
    assert!(analyzer.run(&mut staged)[0].is_err());

    let mut streamed = vec![with_language("FAIL_TOKENS now")];
    let mut failed = Vec::new();
    analyzer.run_progressive(&mut streamed, &AtomicBool::new(false), |ev| {
        if ev.failure.is_some() {
            failed.push((ev.timing.step_id, ev.skipped_dependents));
        }
    });
    assert_eq!(failed, [("test:tokens", vec!["test:language-by-hand"])]);
    assert!(record(&staged[0]).provenance.provenance_digest.is_some());
    assert_eq!(record(&streamed[0]), record(&staged[0]));
}

/// A cancelled run stores nothing for a step skipped for a failure. In
/// the first round the tokenizer fails while the language is still being
/// made, and the run is cancelled in that event: the step that reads
/// both is named, and has no lemmas when the language comes in. In the
/// second the run is cancelled while the tokenizer is still at work: the
/// stemmer is named when it fails, and has no stems.
#[test]
fn a_cancelled_run_stores_no_skip_for_a_step_skipped_for_a_failure() {
    let (lemmas, stems) = (Key::<Lemmas>::DEFAULT.id(), Key::<Stems>::DEFAULT.id());
    let (open, cancel) = (Arc::new(AtomicBool::new(false)), AtomicBool::new(false));
    let analyzer = Analyzer::builder()
        .add(Sentencer)
        .add(Tokenizer { fail_on_marker: true })
        .add(Held(LangDetector, open.clone()))
        .add(LemmasByLanguage)
        .build()
        .unwrap();
    let mut docs = vec![Document::new("FAIL_TOKENS now")];
    let mut events = Vec::new();
    analyzer.run_progressive(&mut docs, &cancel, |ev| {
        if ev.failure.is_some() {
            cancel.store(true, Ordering::SeqCst);
            open.store(true, Ordering::SeqCst);
        }
        events.push((ev.timing.step_id, ev.failure.is_some(), ev.skipped_dependents));
    });
    let by_tokens = ("test:tokens", true, vec!["test:lemmas-by-language"]);
    assert_eq!(events, [("test:sentences", false, vec![]), by_tokens, ("test:lang", false, vec![])]);
    assert_eq!(docs[0].status(lemmas), None);

    let (open, cancel) = (Arc::new(AtomicBool::new(false)), AtomicBool::new(false));
    let analyzer = Analyzer::builder()
        .add(Sentencer)
        .add(Held(Tokenizer { fail_on_marker: true }, open.clone()))
        .add(SlowSentenceEmbedder { sleep_ms: 0, ran: Arc::default() })
        .add(Stemmer)
        .build()
        .unwrap();
    let mut docs = vec![Document::new("FAIL_TOKENS now")];
    let mut events = Vec::new();
    analyzer.run_progressive(&mut docs, &cancel, |ev| {
        if ev.timing.step_id == "test:sentence-embed" {
            cancel.store(true, Ordering::SeqCst);
            open.store(true, Ordering::SeqCst);
        }
        events.push((ev.timing.step_id, ev.failure.is_some(), ev.skipped_dependents));
    });
    let by_tokens = ("test:tokens", true, vec!["test:stems"]);
    assert_eq!(events, [("test:sentences", false, vec![]), ("test:sentence-embed", false, vec![]), by_tokens]);
    assert_eq!(docs[0].status(stems), None);
}

/// Skips its language under a name, and cancels the run from its store.
/// It is a step written out by hand, so that its store can set the flag.
struct CancelsFromItsStore {
    id: &'static str,
    name: &'static str,
    cancel: Arc<AtomicBool>,
}
impl Step for CancelsFromItsStore {
    fn id(&self) -> &'static str {
        self.id
    }

    fn reads(&self) -> Vec<KeyId> {
        vec![Key::<Tokens>::DEFAULT.id()]
    }

    fn required(&self) -> Vec<bool> {
        vec![true]
    }

    fn writes(&self) -> Vec<KeyId> {
        vec![Key::<Language>::named(self.name).id()]
    }

    fn anchors(&self) -> Vec<AnchorUse> {
        vec![AnchorUse::None]
    }

    fn compute(&self, _: &[Document]) -> Box<dyn Any + Send> {
        Box::new(())
    }

    fn store(&self, _: Box<dyn Any + Send>, docs: &mut [Document], status: &mut [Result<(), Error>]) {
        self.cancel.store(true, Ordering::SeqCst);
        for (doc, status) in docs.iter_mut().zip(status) {
            let stored = doc.skip(self.writes()[0], "no tokens".into(), self.expected_provenance(doc));
            if status.is_ok() {
                *status = stored;
            }
        }
    }
}

/// A run cancelled between two steps skipped for one failure stores the
/// skip of the first alone. The tokenizer fails and names the two steps
/// that read its tokens. The store of the one settled first cancels the
/// run, and the other leaves nothing on the document.
#[test]
fn a_run_cancelled_between_two_skipped_steps_stores_the_first_alone() {
    let cancel = Arc::new(AtomicBool::new(false));
    let step = |id, name| CancelsFromItsStore { id, name, cancel: cancel.clone() };
    let analyzer = Analyzer::builder()
        .add(Sentencer)
        .add(Tokenizer { fail_on_marker: true })
        .step(step("test:first", "first"))
        .step(step("test:second", "second"))
        .build()
        .unwrap();
    let mut docs = vec![Document::new("FAIL_TOKENS now")];
    let mut failed = Vec::new();
    analyzer.run_progressive(&mut docs, &cancel, |ev| {
        if ev.failure.is_some() {
            failed.push((ev.timing.step_id, ev.skipped_dependents));
        }
    });
    assert_eq!(failed, [("test:tokens", vec!["test:first", "test:second"])]);
    let stored = ["first", "second"].map(|name| docs[0].status(Key::<Language>::named(name).id()).is_some());
    assert_eq!(stored.iter().filter(|&&stored| stored).count(), 1, "{stored:?}");
}
