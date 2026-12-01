//! A step stopped through the skip of a healthy step is stopped alike in
//! either completion order: where the healthy step's input came with the
//! document skipped, and where it was lost to a failure two steps back.

use super::cause::language_skipped;
use super::put_off::{english, with_language};
use super::*;

/// Copies the language it reads.
struct CopyLanguage;
impl Annotator for CopyLanguage {
    const ID: &'static str = "test:copy-language";
    type Reads = (Language,);
    type Writes = (Language,);

    fn annotate(&self, (language,): (&Language,)) -> Result<(Language,), Error> {
        Ok((Language { code: language.code.clone(), score: language.score.clone() },))
    }
}

/// Makes the language from the part of speech tags alone.
struct LanguageOfTags;
impl Annotator for LanguageOfTags {
    const ID: &'static str = "test:language-of-tags";
    type Reads = (PosTags,);
    type Writes = (Language,);

    fn annotate(&self, _: (&PosTags,)) -> Result<(Language,), Error> {
        Ok((english(),))
    }
}

/// Fails the FAIL_VECTORS document, else embeds the sentences.
struct VectorsOrFail;
impl Annotator for VectorsOrFail {
    const ID: &'static str = "test:vectors-or-fail";
    type Reads = (View, Sentences);
    type Writes = (Vectors<Sentences>,);

    fn annotate(&self, (view, sents): (&View, &Sentences)) -> Result<(Vectors<Sentences>,), Error> {
        if view.text().contains("FAIL_VECTORS") {
            return Err(Error::Annotator { annotator: Self::ID, detail: "no embedding".into() });
        }
        let model = ModelRef { id: "toy".into(), revision: "1".into(), sha256: "00".into() };
        Ok((Vectors::<Sentences>::new(2, vec![1.0_f32; sents.spans.len() * 2], Vec::new(), model),))
    }
}

/// Copies the language where the document has it and its sentence
/// vectors.
struct LanguageWithVectors;
impl Annotator for LanguageWithVectors {
    const ID: &'static str = "test:language-with-vectors";
    type Reads = (Language, Vectors<Sentences>);
    type Writes = (Language,);

    fn annotate(&self, (language, _): (&Language, &Vectors<Sentences>)) -> Result<(Language,), Error> {
        Ok((Language { code: language.code.clone(), score: language.score.clone() },))
    }
}

/// What one run gave: the step whose event came first, every event
/// sorted by its step (the step, whether it failed, the steps it named),
/// and the exported graphs.
type Outcome = (&'static str, Vec<(&'static str, bool, Vec<&'static str>)>, Vec<Vec<u8>>);

/// Runs `docs` through the pipeline `build` makes of two gates: the first
/// is open from the start, and the second opens with the event of the
/// step `opens`.
fn run(build: impl Fn(Arc<AtomicBool>, Arc<AtomicBool>) -> Analyzer, opens: &str, mut docs: Vec<Document>) -> Outcome {
    let held = Arc::new(AtomicBool::new(false));
    let analyzer = build(Arc::new(AtomicBool::new(true)), held.clone());
    let mut events = Vec::new();
    analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |event| {
        if event.timing.step_id == opens {
            held.store(true, Ordering::SeqCst);
        }
        if event.timing.step_id != Sentencer::ID {
            events.push((event.timing.step_id, event.failure.is_some(), event.skipped_dependents));
        }
    });
    let first = events[0].0;
    events.sort_unstable_by_key(|event| event.0);
    let graphs = docs.iter().map(|doc| export(doc, &codecs()).unwrap().to_bytes().unwrap()).collect();
    (first, events, graphs)
}

/// The first document came with its language skipped, so the healthy step
/// that copies the language skips it there; the tokenizer fails the
/// second. The step that reads the tokens and the copy can run on
/// neither, and the tokenizer's failure stops it on the second: the
/// tokenizer names it, and it has no event of its own, whether the copy
/// is stored before the tokenizer fails or after. The graphs are the same
/// bytes in both orders.
#[test]
fn a_skip_behind_a_layer_that_came_skipped_stops_a_step_alike_in_either_order() {
    let copy = Key::<Language>::named("copy").id();
    let docs = || vec![language_skipped("Hello world"), with_language("FAIL_TOKENS now")];
    let pipeline = |tokens: Arc<AtomicBool>, copies: Arc<AtomicBool>| {
        Analyzer::builder()
            .given(Key::<Language>::DEFAULT)
            .add(Sentencer)
            .add(Held(Tokenizer { fail_on_marker: true }, tokens))
            .step(Bound::new(Held(CopyLanguage, copies)).write(0, "copy"))
            .step(Bound::new(LemmasByLanguage).read(1, "copy"))
            .build()
            .unwrap()
    };
    let copy_first = run(|open, held| pipeline(held, open), "test:copy-language", docs());
    let tokens_first = run(pipeline, "test:tokens", docs());
    assert_eq!((copy_first.0, tokens_first.0), ("test:copy-language", "test:tokens"));
    for (_, events, _) in [&copy_first, &tokens_first] {
        assert_eq!(
            events,
            &[("test:copy-language", false, vec![]), ("test:tokens", true, vec!["test:lemmas-by-language"])]
        );
    }
    assert_eq!(copy_first.2, tokens_first.2);

    let mut stored = docs();
    pipeline(Arc::new(AtomicBool::new(true)), Arc::new(AtomicBool::new(true))).run(&mut stored);
    assert!(matches!(stored[0].status(copy), Some(Status::Skipped(_))));
    assert!(stored[1].present(copy));
    for doc in &stored {
        assert!(matches!(doc.status(Key::<Lemmas>::DEFAULT.id()), Some(Status::Skipped(_))));
    }
}

/// A failure reaches a step through two healthy steps that each skip for
/// it. The tokenizer fails the first document; the tagger skips it there,
/// and the step that makes a language of the tags behind it; the embedder
/// fails the second document. The step that reads that language and the
/// vectors can run on neither. Whichever failure completes that names it,
/// the embedder when the language of the tags is stored first and the
/// tokenizer when the embedder failed first, and in neither order has it
/// an event of its own. The graphs are the same bytes in both orders.
#[test]
fn a_failure_reaches_a_step_through_two_healthy_skips_in_either_order() {
    let docs = || vec![Document::new("FAIL_TOKENS now"), Document::new("FAIL_VECTORS now")];
    let pipeline = |tokens: Arc<AtomicBool>, vectors: Arc<AtomicBool>| {
        Analyzer::builder()
            .add(Sentencer)
            .add(Held(Tokenizer { fail_on_marker: true }, tokens))
            .add(Tagger)
            .step(Bound::new(LanguageOfTags).write(0, "of-tags"))
            .add(Held(VectorsOrFail, vectors))
            .step(Bound::new(LanguageWithVectors).read(0, "of-tags").write(0, "with-vectors"))
            .build()
            .unwrap()
    };
    // The embedder is held until the language of the tags is stored,
    // skipped on the first document.
    let chain_first = run(pipeline, "test:language-of-tags", docs());
    assert_eq!(chain_first.0, "test:tokens");
    assert_eq!(
        chain_first.1,
        [
            ("test:language-of-tags", false, vec![]),
            ("test:pos", false, vec![]),
            ("test:tokens", true, vec![]),
            ("test:vectors-or-fail", true, vec!["test:language-with-vectors"]),
        ]
    );
    // The tokenizer is held until the embedder has failed.
    let vectors_first = run(|open, held| pipeline(held, open), "test:vectors-or-fail", docs());
    assert_eq!(vectors_first.0, "test:vectors-or-fail");
    assert_eq!(
        vectors_first.1,
        [
            ("test:language-of-tags", false, vec![]),
            ("test:pos", false, vec![]),
            ("test:tokens", true, vec!["test:language-with-vectors"]),
            ("test:vectors-or-fail", true, vec![]),
        ]
    );
    assert_eq!(chain_first.2, vectors_first.2);
}
