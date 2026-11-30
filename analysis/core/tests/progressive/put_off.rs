//! A step put off behind a failure, where a layer came with the
//! document: what the failure names, and what is reported after.

use super::*;

fn english() -> Language {
    let mut code = Strs::default();
    code.push("eng");
    Language { code, score: vec![0.99] }
}

/// A document that came with its language.
fn with_language(text: &str) -> Document {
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
/// layer, and neither is a failure of its own: it ran on no document.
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
        let mut failed = Vec::new();
        analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
            if ["test:tokens", "test:sentence-embed"].contains(&ev.timing.step_id) {
                open.store(true, Ordering::SeqCst);
            }
            if ev.failure.is_some() {
                failed.push((ev.timing.step_id, ev.skipped_dependents));
            }
        });
        assert_eq!(failed, [("test:tokens", vec!["test:language-of-both"])], "{came:?}, {held} held");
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

/// A step put off is stored with the failure that settles the last of
/// its inputs, and has no event of its own after it. The tokenizer fails
/// while the language is still being made, so the step that reads both
/// is put off. The language's store is then refused, the layer having
/// come with the document: that failure names no one, and the step put
/// off is stored skipped with it.
#[test]
fn a_step_put_off_is_stored_with_the_failure_that_settles_its_inputs() {
    let open = Arc::new(AtomicBool::new(false));
    let analyzer = Analyzer::builder()
        .add(Sentencer)
        .add(Tokenizer { fail_on_marker: true })
        .add(Held(LangDetector, open.clone()))
        .add(LemmasByLanguage)
        .build()
        .unwrap();
    let mut docs = vec![with_language("FAIL_TOKENS now")];
    let mut events = Vec::new();
    analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
        if ev.failure.is_some() {
            open.store(true, Ordering::SeqCst);
        }
        events.push((ev.timing.step_id, ev.failure.is_some(), ev.skipped_dependents));
    });
    let by_tokens = ("test:tokens", true, vec!["test:lemmas-by-language"]);
    assert_eq!(events, [("test:sentences", false, vec![]), by_tokens, ("test:lang", true, vec![])]);
    assert!(matches!(docs[0].status(Key::<Lemmas>::DEFAULT.id()), Some(Status::Skipped(_))));
}
