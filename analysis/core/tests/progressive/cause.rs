//! Which failure a batch skip belongs to: a decline a healthy step stored
//! on its own keeps a step out of a failure's cascade, while a skip that
//! traces to a failure keeps it in, on every document and in either
//! completion order.

use super::put_off::{english, with_language};
use super::*;

/// Declines a document that asks it to.
struct DecliningLanguage;
impl Annotator for DecliningLanguage {
    const ID: &'static str = "test:lang-decline";
    type Reads = (View,);
    type Writes = (Language,);

    fn annotate(&self, (view,): (&View,)) -> Result<(Language,), Error> {
        if view.text().contains("DECLINE") {
            return Err(Error::Skipped("language declined".into()));
        }
        Ok((english(),))
    }
}

/// Fails the FAIL_TOKENS document and declines the DECLINE one in one
/// compute.
struct SplitTokens;
impl Annotator for SplitTokens {
    const ID: &'static str = "test:split-tokens";
    type Reads = (View, Sentences);
    type Writes = (Tokens,);

    fn annotate(&self, (view, sents): (&View, &Sentences)) -> Result<(Tokens,), Error> {
        if view.text().contains("FAIL_TOKENS") {
            return Err(Error::Annotator { annotator: Self::ID, detail: "tokenization failed".into() });
        }
        if view.text().contains("DECLINE") {
            return Err(Error::Skipped("declined".into()));
        }
        Tokenizer { fail_on_marker: false }.annotate((view, sents))
    }
}

/// Fails the FAIL_LANG document.
struct FailingLanguage;
impl Annotator for FailingLanguage {
    const ID: &'static str = "test:lang-fail";
    type Reads = (View,);
    type Writes = (Language,);

    fn annotate(&self, (view,): (&View,)) -> Result<(Language,), Error> {
        if view.text().contains("FAIL_LANG") {
            return Err(Error::Annotator { annotator: Self::ID, detail: "language failed".into() });
        }
        Ok((english(),))
    }
}

/// Makes the language where the document has its tokens and its sentence
/// vectors.
pub(super) struct LanguageOfTokensAndVectors;
impl Annotator for LanguageOfTokensAndVectors {
    const ID: &'static str = "test:language-tv";
    type Reads = (Tokens, Vectors<Sentences>);
    type Writes = (Language,);

    fn annotate(&self, _: (&Tokens, &Vectors<Sentences>)) -> Result<(Language,), Error> {
        Ok((english(),))
    }
}

/// Tags where the document has its tokens and its language.
struct PosTagsOfBoth;
impl Annotator for PosTagsOfBoth {
    const ID: &'static str = "test:pos-of-both";
    type Reads = (Tokens, Language);
    type Writes = (PosTags,);

    fn annotate(&self, (tokens, _): (&Tokens, &Language)) -> Result<(PosTags,), Error> {
        let tagset = TagSet::new("pos", &["NOUN"]);
        let tags = vec![Tag(0); tokens.spans.len()];
        Ok((PosTags { tagset, tags, prob: None },))
    }
}

/// Fails the FAIL_TOKENS document, else embeds the sentences.
struct EmbedFail;
impl Annotator for EmbedFail {
    const ID: &'static str = "test:embed-fail";
    type Reads = (View, Sentences);
    type Writes = (Vectors<Sentences>,);

    fn annotate(&self, (view, sents): (&View, &Sentences)) -> Result<(Vectors<Sentences>,), Error> {
        if view.text().contains("FAIL_TOKENS") {
            return Err(Error::Annotator { annotator: Self::ID, detail: "no embedding".into() });
        }
        let n = sents.spans.len();
        let data = vec![1.0_f32; n * 2];
        let model = ModelRef { id: "toy".into(), revision: "1".into(), sha256: "00".into() };
        Ok((Vectors::<Sentences>::new(2, data, Vec::new(), model),))
    }
}

/// Copies the language beside one made from the part of speech tags and
/// the language, written under the name "of-pos".
struct LanguageOfPos;
impl Annotator for LanguageOfPos {
    const ID: &'static str = "test:lang-of-pos";
    type Reads = (PosTags, Language);
    type Writes = (Language,);

    fn annotate(&self, (pos, language): (&PosTags, &Language)) -> Result<(Language,), Error> {
        let _ = pos;
        Ok((Language { code: language.code.clone(), score: language.score.clone() },))
    }
}

/// Copies the language beside one made from the part of speech tags and
/// the sentence vectors, written under the name "pv".
struct LanguageOfPosVec;
impl Annotator for LanguageOfPosVec {
    const ID: &'static str = "test:lang-pos-vec";
    type Reads = (PosTags, Vectors<Sentences>);
    type Writes = (Language,);

    fn annotate(&self, (_pos, _): (&PosTags, &Vectors<Sentences>)) -> Result<(Language,), Error> {
        Ok((english(),))
    }
}

/// The events of a run over `docs` after the sentences: each step, whether
/// it failed, and the steps it named.
fn events(analyzer: &Analyzer, docs: &mut [Document]) -> Vec<(&'static str, bool, Vec<&'static str>)> {
    let mut events = Vec::new();
    analyzer.run_progressive(docs, &AtomicBool::new(false), |ev| {
        if ev.timing.step_id != Sentencer::ID {
            events.push((ev.timing.step_id, ev.failure.is_some(), ev.skipped_dependents));
        }
    });
    events
}

/// A document that came with its language skipped.
pub(super) fn language_skipped(text: &str) -> Document {
    let mut doc = Document::new(text);
    doc.skip(Key::<Language>::DEFAULT.id(), "it came skipped".into(), Provenance::by("test:given")).unwrap();
    doc
}

/// An independent decline in a batch does not make the failure that
/// settles later name the step that needs it on every document: one step
/// fails the first document, another declines the second, and the step
/// that reads both runs on neither. Whichever producer reports first, the
/// failure names no one, the dependent reports its own skip exactly once,
/// and both orders export byte-identical graphs.
#[test]
fn an_independent_batch_decline_has_the_same_event_in_either_order() {
    let mut graphs = Vec::new();
    for first in ["test:tokens", "test:lang-decline"] {
        let held = Arc::new(AtomicBool::new(false));
        let gate = |id: &str| if id == first { Arc::new(AtomicBool::new(true)) } else { held.clone() };
        let analyzer = Analyzer::builder()
            .add(Sentencer)
            .add(Held(Tokenizer { fail_on_marker: true }, gate("test:tokens")))
            .add(Held(DecliningLanguage, gate("test:lang-decline")))
            .add(LemmasByLanguage)
            .build()
            .unwrap();
        let mut docs = vec![Document::new("FAIL_TOKENS now"), Document::new("DECLINE now")];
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
        events.sort_unstable_by_key(|event| event.0);
        assert_eq!(
            events,
            [
                ("test:lang-decline", false, vec![]),
                ("test:lemmas-by-language", false, vec![]),
                ("test:tokens", true, vec![]),
            ]
        );
        assert!(matches!(statuses[0], Err(Error::Annotator { annotator: "test:tokens", .. })));
        assert_eq!(statuses[1], Ok(()));
        for doc in &docs {
            assert!(matches!(doc.status(Key::<Lemmas>::DEFAULT.id()), Some(Status::Skipped(_))));
        }
        graphs.push(docs.iter().map(|doc| export(doc, &codecs()).unwrap().to_bytes().unwrap()).collect::<Vec<_>>());
    }
    assert_eq!(graphs[0], graphs[1]);
}

/// A step that hard-fails one document and declines another in one compute
/// failed as a step: every document that lacks what it wrote lacks it to
/// this failure. The dependent is named in the failure's event on both
/// documents and has no event of its own.
#[test]
fn a_step_that_fails_one_document_and_declines_another_names_its_dependent() {
    let analyzer = Analyzer::builder().add(Sentencer).add(SplitTokens).add(Stemmer).build().unwrap();
    let mut docs = vec![Document::new("FAIL_TOKENS now"), Document::new("DECLINE now")];
    let mut staged = docs.clone();
    let staged_status = analyzer.run(&mut staged);

    let mut events = Vec::new();
    let statuses = analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
        if ev.timing.step_id != Sentencer::ID {
            events.push((ev.timing.step_id, ev.failure.is_some(), ev.skipped_dependents));
        }
    });
    assert_eq!(events, [("test:split-tokens", true, vec!["test:stems"])]);
    assert_eq!(statuses, staged_status);
    assert!(matches!(statuses[0], Err(Error::Annotator { annotator: "test:split-tokens", .. })));
    assert_eq!(statuses[1], Ok(()));
    for doc in &docs {
        assert!(matches!(doc.status(Key::<Stems>::DEFAULT.id()), Some(Status::Skipped(_))));
    }
}

/// A skip a healthy step stored because a required input failed is the
/// failure's, not an independent decline. The tokenizer fails the first
/// document; the tagger runs, and its skipped tags on that document trace
/// to the failure through its required read. When the held language step
/// then fails the second document, the step that reads the tags and the
/// language is the language step's dependent: it is named and has no
/// event of its own.
#[test]
fn a_failure_caused_skip_stays_in_the_cascade() {
    let held = Arc::new(AtomicBool::new(false));
    let analyzer = Analyzer::builder()
        .add(Sentencer)
        .add(Tokenizer { fail_on_marker: true })
        .add(Tagger)
        .add(Held(FailingLanguage, held.clone()))
        .step(Bound::new(LanguageOfPos).write(0, "of-pos"))
        .build()
        .unwrap();
    let mut docs = vec![Document::new("FAIL_TOKENS now"), Document::new("FAIL_LANG now")];
    let mut events = Vec::new();
    let statuses = analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
        if ev.timing.step_id == Tagger::ID {
            held.store(true, Ordering::SeqCst);
        }
        if ev.timing.step_id != Sentencer::ID {
            events.push((ev.timing.step_id, ev.failure.is_some(), ev.skipped_dependents));
        }
    });
    assert_eq!(
        events,
        [
            ("test:tokens", true, vec![]),
            ("test:pos", false, vec![]),
            ("test:lang-fail", true, vec!["test:lang-of-pos"]),
        ]
    );
    assert!(matches!(statuses[0], Err(Error::Annotator { annotator: "test:tokens", .. })));
    assert!(matches!(statuses[1], Err(Error::Annotator { annotator: "test:lang-fail", .. })));
    let of_pos = Key::<Language>::named("of-pos").id();
    for doc in &docs {
        assert!(matches!(doc.status(of_pos), Some(Status::Skipped(_))));
    }
}

/// The same pipeline with the other order: the language step fails the
/// second document first, when the first is not yet stopped, so it names
/// no one. The tokenizer's failure then stops the tagger on the first
/// document, and through the tags it will not write there the step that
/// reads them and the language. That step is named by the tokenizer and,
/// as in the other order, has no event of its own.
#[test]
fn a_failure_reaches_a_step_through_a_producer_that_still_runs() {
    let held = Arc::new(AtomicBool::new(false));
    let analyzer = Analyzer::builder()
        .add(Sentencer)
        .add(Held(Tokenizer { fail_on_marker: true }, held.clone()))
        .add(Tagger)
        .add(FailingLanguage)
        .step(Bound::new(LanguageOfPos).write(0, "of-pos"))
        .build()
        .unwrap();
    let mut docs = vec![Document::new("FAIL_TOKENS now"), Document::new("FAIL_LANG now")];
    let mut events = Vec::new();
    let statuses = analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
        if ev.timing.step_id == "test:lang-fail" {
            held.store(true, Ordering::SeqCst);
        }
        if ev.timing.step_id != Sentencer::ID {
            events.push((ev.timing.step_id, ev.failure.is_some(), ev.skipped_dependents));
        }
    });
    assert_eq!(
        events,
        [
            ("test:lang-fail", true, vec![]),
            ("test:tokens", true, vec!["test:lang-of-pos"]),
            ("test:pos", false, vec![]),
        ]
    );
    assert!(matches!(statuses[0], Err(Error::Annotator { annotator: "test:tokens", .. })));
    assert!(matches!(statuses[1], Err(Error::Annotator { annotator: "test:lang-fail", .. })));
    let of_pos = Key::<Language>::named("of-pos").id();
    for doc in &docs {
        assert!(matches!(doc.status(of_pos), Some(Status::Skipped(_))));
    }
    assert!(docs[1].present(Key::<PosTags>::DEFAULT.id()));
}

/// A step named as skipped for a failure can settle in the same event, but
/// a step behind it that reads only what it will write is named from the
/// absent output and the claim on its producer. The tokenizer fails the
/// first document; the tagger of tokens and language and the lemmatizer
/// are both named at once; the second document's tags were stopped by the
/// language that came skipped, a reason of its own.
#[test]
fn a_step_reading_what_a_put_off_step_will_write_is_named() {
    let analyzer = Analyzer::builder()
        .given(Key::<Language>::DEFAULT)
        .add(Sentencer)
        .add(Tokenizer { fail_on_marker: true })
        .add(PosTagsOfBoth)
        .add(Lemmatizer)
        .build()
        .unwrap();
    let mut docs = vec![Document::new("FAIL_TOKENS now"), language_skipped("Hello world")];
    let events = events(&analyzer, &mut docs);
    assert_eq!(events, [("test:tokens", true, vec!["test:pos-of-both", "test:lemmas"])]);
    for doc in &docs {
        assert!(matches!(doc.status(Key::<PosTags>::DEFAULT.id()), Some(Status::Skipped(_))));
        assert!(matches!(doc.status(Key::<Lemmas>::DEFAULT.id()), Some(Status::Skipped(_))));
    }
}

/// A layer the document came with, complete, stays though the step that
/// would have written it is named as skipped for a failure: it does not
/// count against the step that reads it. The tokenizer fails the first
/// document; the language step is named and put off behind the held
/// embedder. The step that reads the tokens and the language is not
/// named: it reports for itself once the language step's skip is refused
/// by the language that came complete, and it runs on the second
/// document.
#[test]
fn a_document_that_came_complete_keeps_its_layer_though_its_producer_is_put_off() {
    let (lemmas, vectors) = (Key::<Lemmas>::DEFAULT.id(), Key::<Vectors<Sentences>>::DEFAULT.id());
    let held = Arc::new(AtomicBool::new(false));
    let analyzer = Analyzer::builder()
        .add(Sentencer)
        .add(Tokenizer { fail_on_marker: true })
        .add(Held(SlowSentenceEmbedder { sleep_ms: 0, ran: Arc::default() }, held.clone()))
        .add(LanguageOfTokensAndVectors)
        .add(LemmasByLanguage)
        .build()
        .unwrap();
    let mut docs = vec![Document::new("FAIL_TOKENS now"), with_language("Hello world")];
    docs[1].skip(vectors, "it came skipped".into(), Provenance::by("test:given")).unwrap();
    let mut staged = docs.clone();
    let staged_status = analyzer.run(&mut staged);

    let mut events = Vec::new();
    let statuses = analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
        if ev.timing.step_id == "test:tokens" {
            held.store(true, Ordering::SeqCst);
        }
        if ev.timing.step_id != Sentencer::ID {
            events.push((ev.timing.step_id, ev.failure.is_some(), ev.skipped_dependents));
        }
    });
    assert_eq!(
        events,
        [
            ("test:tokens", true, vec!["test:language-tv"]),
            ("test:sentence-embed", true, vec![]),
            ("test:lemmas-by-language", false, vec![]),
        ]
    );
    assert_eq!(statuses, staged_status);
    assert!(matches!(statuses[0], Err(Error::Annotator { annotator: "test:tokens", .. })));
    assert_eq!(statuses[1], Err(Error::Duplicate(vectors)));
    assert!(matches!(docs[0].status(lemmas), Some(Status::Skipped(_))));
    assert!(docs[1].present(lemmas));
}

/// The cascade claims the steps behind a claimed step in the same event,
/// in a batch, whatever its producers settle later. The tokenizer fails
/// the first document and names the tagger of tokens and language; the
/// step behind the tagger is named with it, though on the second document
/// its tags are missing only because the tagger was claimed. The language
/// step's refused store and the embedder's later failure name no one new.
#[test]
fn a_step_behind_a_claimed_step_is_named_with_it_in_a_batch() {
    let (lang_pv, language) = (Key::<Language>::named("pv").id(), Key::<Language>::DEFAULT.id());
    let (lang_gate, embed_gate) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let analyzer = Analyzer::builder()
        .add(Sentencer)
        .add(Tokenizer { fail_on_marker: true })
        .add(Held(LangDetector, lang_gate.clone()))
        .add(PosTagsOfBoth)
        .add(Held(EmbedFail, embed_gate.clone()))
        .step(Bound::new(LanguageOfPosVec).write(0, "pv"))
        .build()
        .unwrap();
    let mut docs = vec![Document::new("FAIL_TOKENS now"), language_skipped("Hello world")];
    let mut events = Vec::new();
    let statuses = analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
        match ev.timing.step_id {
            "test:tokens" => lang_gate.store(true, Ordering::SeqCst),
            "test:lang" => embed_gate.store(true, Ordering::SeqCst),
            _ => {}
        }
        if ev.timing.step_id != Sentencer::ID {
            events.push((ev.timing.step_id, ev.failure.is_some(), ev.skipped_dependents));
        }
    });
    assert_eq!(
        events,
        [
            ("test:tokens", true, vec!["test:pos-of-both", "test:lang-pos-vec"]),
            ("test:lang", true, vec![]),
            ("test:embed-fail", true, vec![]),
        ]
    );
    assert!(matches!(statuses[0], Err(Error::Annotator { annotator: "test:tokens", .. })));
    assert_eq!(statuses[1], Err(Error::Duplicate(language)));
    for doc in &docs {
        assert!(matches!(doc.status(lang_pv), Some(Status::Skipped(_))));
    }
}

/// A failure and a decline on other documents do not stop the step that
/// reads both from the document that has both: it is not named, and it
/// runs there and is skipped on the stopped documents only.
#[test]
fn an_independent_decline_leaves_the_clean_document_running() {
    let held = Arc::new(AtomicBool::new(false));
    let analyzer = Analyzer::builder()
        .add(Sentencer)
        .add(Tokenizer { fail_on_marker: true })
        .add(Held(DecliningLanguage, held.clone()))
        .add(LemmasByLanguage)
        .build()
        .unwrap();
    let mut docs = vec![Document::new("FAIL_TOKENS now"), Document::new("DECLINE now"), Document::new("clean slate")];
    let mut events = Vec::new();
    analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
        if ev.timing.step_id == "test:tokens" {
            held.store(true, Ordering::SeqCst);
        }
        if ev.timing.step_id != Sentencer::ID {
            events.push((ev.timing.step_id, ev.failure.is_some(), ev.skipped_dependents));
        }
    });
    assert_eq!(
        events,
        [
            ("test:tokens", true, vec![]),
            ("test:lang-decline", false, vec![]),
            ("test:lemmas-by-language", false, vec![]),
        ]
    );
    let lemmas = Key::<Lemmas>::DEFAULT.id();
    assert!(matches!(docs[0].status(lemmas), Some(Status::Skipped(_))));
    assert!(matches!(docs[1].status(lemmas), Some(Status::Skipped(_))));
    assert!(docs[2].present(lemmas));
}
