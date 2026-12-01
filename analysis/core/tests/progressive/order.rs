//! A step stopped through the skip of a healthy step is stopped alike in
//! either completion order: where the healthy step's input came with the
//! document skipped, where it was lost to a failure two steps back, and
//! where it is the skip of a step named as skipped for a failure.

use super::cause::{LanguageOfTokensAndVectors, language_skipped};
use super::put_off::{english, with_language};
use super::*;

/// Copies the language it reads.
pub(super) struct CopyLanguage;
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

/// Fails the FAIL_OTHER document.
struct OtherLanguage;
impl Annotator for OtherLanguage {
    const ID: &'static str = "test:other-language";
    type Reads = (View,);
    type Writes = (Language,);

    fn annotate(&self, (view,): (&View,)) -> Result<(Language,), Error> {
        if view.text().contains("FAIL_OTHER") {
            return Err(Error::Annotator { annotator: Self::ID, detail: "no other language".into() });
        }
        Ok((english(),))
    }
}

/// Makes a language where the document has its lemmas and a language.
struct LanguageOfLemmas;
impl Annotator for LanguageOfLemmas {
    const ID: &'static str = "test:language-of-lemmas";
    type Reads = (Lemmas, Language);
    type Writes = (Language,);

    fn annotate(&self, _: (&Lemmas, &Language)) -> Result<(Language,), Error> {
        Ok((english(),))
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

/// The skip of a step named as skipped for a failure is the failure's on
/// every document, also where the step was stopped by a layer that came
/// skipped, and a healthy step that skips behind it carries that on. The
/// tokenizer fails the first document and names the step that makes the
/// language of the tokens and the vectors: the vectors of the other two
/// came skipped. The second document came with its language, so the
/// lemmatizer is not named and runs there; on the third it skips for the
/// language the named step did not make. The step that reads the lemmas
/// and another language, which fails the second document, can then run
/// on none. Whichever failure completes that names it, and in neither
/// order has it an event of its own.
#[test]
fn a_skip_behind_a_step_named_for_a_failure_stops_a_step_alike_in_either_order() {
    let vectors = Key::<Vectors<Sentences>>::DEFAULT.id();
    let docs = || {
        let mut docs =
            vec![Document::new("FAIL_TOKENS now"), with_language("FAIL_OTHER now"), Document::new("Hello world")];
        for doc in &mut docs[1..] {
            doc.skip(vectors, "it came skipped".into(), Provenance::by("test:given")).unwrap();
        }
        docs
    };
    let pipeline = |tokens: Arc<AtomicBool>, other: Arc<AtomicBool>| {
        Analyzer::builder()
            .add(Sentencer)
            .add(Held(Tokenizer { fail_on_marker: true }, tokens))
            .add(SlowSentenceEmbedder { sleep_ms: 0, ran: Arc::default() })
            .add(LanguageOfTokensAndVectors)
            .add(LemmasByLanguage)
            .step(Bound::new(Held(OtherLanguage, other)).write(0, "other"))
            .step(Bound::new(LanguageOfLemmas).read(1, "other").write(0, "of-lemmas"))
            .build()
            .unwrap()
    };
    let named = |by: &'static str| {
        let names = |step: &'static str, others: &[&'static str]| {
            let mut all = others.to_vec();
            all.extend((step == by).then_some("test:language-of-lemmas"));
            (step, true, all)
        };
        [
            ("test:lemmas-by-language", false, vec![]),
            names("test:other-language", &[]),
            ("test:sentence-embed", true, vec![]),
            names("test:tokens", &["test:language-tv"]),
        ]
    };
    // The other language is held until the lemmatizer has stored its
    // skips, behind the named step's.
    let lemmas_first = run(pipeline, "test:lemmas-by-language", docs());
    assert_eq!(lemmas_first.1, named("test:other-language"));
    // The tokenizer is held until the other language has failed.
    let other_first = run(|open, held| pipeline(held, open), "test:other-language", docs());
    assert_eq!(other_first.1, named("test:tokens"));
    assert_eq!(lemmas_first.2, other_first.2);
}

struct RefuseThenDecline;
impl Annotator for RefuseThenDecline {
    const ID: &'static str = "test:refuse-decline";
    type Reads = (View, Sentences);
    type Writes = (Language,);
    fn annotate(&self, (view, _): (&View, &Sentences)) -> Result<(Language,), Error> {
        if view.text().contains("DECLINE") { Err(Error::Skipped("declined".into())) } else { Ok((english(),)) }
    }
}

#[test]
fn mixed_store_failure_and_decline_names_dependent_in_both_orders() {
    let language = Key::<Language>::DEFAULT.id();
    for first in [Tokenizer::ID, RefuseThenDecline::ID] {
        let held = Arc::new(AtomicBool::new(false));
        let gate = |id| if id == first { Arc::new(AtomicBool::new(true)) } else { held.clone() };
        let analyzer = Analyzer::builder()
            .add(Sentencer)
            .add(Held(Tokenizer { fail_on_marker: true }, gate(Tokenizer::ID)))
            .add(Held(RefuseThenDecline, gate(RefuseThenDecline::ID)))
            .add(LemmasByLanguage)
            .build()
            .unwrap();
        let mut docs = [with_language("FAIL_TOKENS now"), Document::new("DECLINE now")];
        let mut events = Vec::new();
        let statuses = analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |event| {
            if event.timing.step_id == first {
                held.store(true, Ordering::SeqCst);
            }
            if event.timing.step_id != Sentencer::ID {
                events.push((event.timing.step_id, event.failure.is_some(), event.skipped_dependents));
            }
        });
        assert_eq!(events[0].0, first);
        let second = if first == Tokenizer::ID { RefuseThenDecline::ID } else { Tokenizer::ID };
        assert_eq!(events, [(first, true, vec![]), (second, true, vec![LemmasByLanguage::ID])]);
        assert!(docs[0].present(language));
        assert_eq!(docs[0].get::<Language>().unwrap().score, english().score);
        assert!(matches!(docs[1].status(language), Some(Status::Skipped(_))));
        assert!(statuses[0].is_err());
        assert_eq!(statuses[1], Ok(()));
    }
}
