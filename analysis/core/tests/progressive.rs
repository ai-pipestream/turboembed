use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use turbo_analysis::{
    Analyzer, Annotator, Bound, Document, Error, Key, ModelRef, Provenance, Refs, Span, Spans, Status, Tag, TagSet,
    View, export,
};
use turbo_analysis_layers::{Language, Lemmas, PosTags, Sentences, Stems, Strs, Tokens, Vectors, export::codecs};

struct Sentencer;
impl Annotator for Sentencer {
    const ID: &'static str = "test:sentences";
    type Reads = (View,);
    type Writes = (Sentences,);

    fn annotate(&self, (view,): (&View,)) -> Result<(Sentences,), Error> {
        let mut spans = Spans::new(view.id());
        let text = view.text();
        if !text.is_empty() {
            spans.push(Span::new(0, text.len() as u32));
        }
        Ok((Sentences { spans },))
    }
}

struct Tokenizer {
    fail_on_marker: bool,
}
impl Annotator for Tokenizer {
    const ID: &'static str = "test:tokens";
    type Reads = (View, Sentences);
    type Writes = (Tokens,);

    fn annotate(&self, (view, sents): (&View, &Sentences)) -> Result<(Tokens,), Error> {
        if self.fail_on_marker && view.text().contains("FAIL_TOKENS") {
            return Err(Error::Annotator { annotator: Self::ID, detail: "tokenization failed".into() });
        }
        let mut spans = Spans::new(view.id());
        let mut sentence = Vec::new();
        for (s_ix, s_span) in sents.spans.iter() {
            let slice = &view.text()[s_span.range()];
            let mut offset = 0usize;
            for word in slice.split(' ') {
                if !word.is_empty() {
                    let start = s_span.start + offset as u32;
                    let end = start + word.len() as u32;
                    spans.push(Span::new(start, end));
                    sentence.push(s_ix);
                }
                offset += word.len() + 1;
            }
        }
        Ok((Tokens { spans, sentence: Some(sentence) },))
    }
}

struct Tagger;
impl Annotator for Tagger {
    const ID: &'static str = "test:pos";
    type Reads = (Tokens,);
    type Writes = (PosTags,);

    fn annotate(&self, (tokens,): (&Tokens,)) -> Result<(PosTags,), Error> {
        let tagset = TagSet::new("pos", &["NOUN"]);
        let tags = vec![Tag(0); tokens.spans.len()];
        Ok((PosTags { tagset, tags, prob: None },))
    }
}

struct Lemmatizer;
impl Annotator for Lemmatizer {
    const ID: &'static str = "test:lemmas";
    type Reads = (View, Tokens, PosTags);
    type Writes = (Lemmas,);

    fn annotate(&self, (view, tokens, _pos): (&View, &Tokens, &PosTags)) -> Result<(Lemmas,), Error> {
        let mut lemma = Strs::default();
        for (_, span) in tokens.spans.iter() {
            lemma.push(&view.text()[span.range()].to_ascii_lowercase());
        }
        Ok((Lemmas { lemma },))
    }
}

struct Stemmer;
impl Annotator for Stemmer {
    const ID: &'static str = "test:stems";
    type Reads = (View, Tokens);
    type Writes = (Stems,);

    fn annotate(&self, (view, tokens): (&View, &Tokens)) -> Result<(Stems,), Error> {
        let mut stem = Strs::default();
        for (_, span) in tokens.spans.iter() {
            stem.push(&view.text()[span.range()]);
        }
        Ok((Stems { stem },))
    }
}

struct SlowSentenceEmbedder {
    sleep_ms: u64,
    ran: Arc<AtomicUsize>,
}
impl Annotator for SlowSentenceEmbedder {
    const ID: &'static str = "test:sentence-embed";
    type Reads = (Sentences,);
    type Writes = (Vectors<Sentences>,);

    fn annotate(&self, (sents,): (&Sentences,)) -> Result<(Vectors<Sentences>,), Error> {
        self.ran.fetch_add(1, Ordering::SeqCst);
        if self.sleep_ms > 0 {
            std::thread::sleep(Duration::from_millis(self.sleep_ms));
        }
        let n = sents.spans.len();
        let data = vec![1.0_f32; n * 2];
        let model = ModelRef { id: "toy".into(), revision: "1".into(), sha256: "00".into() };
        Ok((Vectors::<Sentences>::new(2, data, Vec::new(), model),))
    }
}

struct LangDetector;
impl Annotator for LangDetector {
    const ID: &'static str = "test:lang";
    type Reads = (View,);
    type Writes = (Language,);

    fn annotate(&self, (_view,): (&View,)) -> Result<(Language,), Error> {
        let mut code = Strs::default();
        code.push("eng");
        Ok((Language { code, score: vec![0.99] },))
    }
}

#[test]
fn run_progressive_matches_run_and_streams_fast_dag_branches_early() {
    let ran_slow = Arc::new(AtomicUsize::new(0));
    let analyzer = Analyzer::builder()
        .add(Sentencer)
        .add(LangDetector)
        .add(Tokenizer { fail_on_marker: false })
        .add(SlowSentenceEmbedder { sleep_ms: 40, ran: ran_slow.clone() })
        .add(Tagger)
        .add(Stemmer)
        .add(Lemmatizer)
        .build()
        .unwrap();

    let mut batch_docs = vec![Document::new("Hello world"), Document::new("Rust pipelines stream fast")];
    let batch_status = analyzer.run(&mut batch_docs);
    assert!(batch_status.iter().all(|r| r.is_ok()));

    let mut prog_docs = vec![Document::new("Hello world"), Document::new("Rust pipelines stream fast")];
    let cancel = AtomicBool::new(false);
    let mut completed_steps = Vec::new();
    let prog_status = analyzer.run_progressive(&mut prog_docs, &cancel, |ev| {
        assert!(ev.failure.is_none());
        assert!(ev.skipped_dependents.is_empty());
        // Every written key of the completed step must already be present on docs.
        for &k in &ev.timing.written {
            assert!(ev.docs[0].present(k));
        }
        completed_steps.push(ev.timing.step_id);
    });
    assert_eq!(prog_status, batch_status);
    assert_eq!(completed_steps.len(), 7);

    // Verify topological ordering:
    // - test:sentences before test:tokens and test:sentence-embed
    // - test:tokens before test:pos and test:stems
    // - test:pos before test:lemmas
    let pos_of = |id: &str| completed_steps.iter().position(|&s| s == id).unwrap();
    assert!(pos_of("test:sentences") < pos_of("test:tokens"));
    assert!(pos_of("test:sentences") < pos_of("test:sentence-embed"));
    assert!(pos_of("test:tokens") < pos_of("test:pos"));
    assert!(pos_of("test:tokens") < pos_of("test:stems"));
    assert!(pos_of("test:pos") < pos_of("test:lemmas"));

    // Fast token/POS/lemma branch (stage 1..3) unlocks and finishes before the 40ms slow sentence embedder!
    assert!(
        pos_of("test:tokens") < pos_of("test:sentence-embed"),
        "expected fast token branch to finish before slow sibling sentence-embed: {completed_steps:?}"
    );

    // Final exported DocumentGraphs must be byte-for-byte identical to Analyzer::run.
    let c = codecs();
    for (b_doc, p_doc) in batch_docs.iter().zip(prog_docs.iter()) {
        let b_bytes = export(b_doc, &c).unwrap().to_bytes().unwrap();
        let p_bytes = export(p_doc, &c).unwrap().to_bytes().unwrap();
        assert_eq!(p_bytes, b_bytes);
    }
}

#[test]
fn non_backbone_step_failure_emits_skipped_dependents_and_completes_siblings() {
    let ran_embed = Arc::new(AtomicUsize::new(0));
    let analyzer = Analyzer::builder()
        .add(Sentencer)
        .add(LangDetector)
        .add(Tokenizer { fail_on_marker: true })
        .add(SlowSentenceEmbedder { sleep_ms: 0, ran: ran_embed.clone() })
        .add(Tagger)
        .add(Stemmer)
        .add(Lemmatizer)
        .build()
        .unwrap();

    let mut batch_docs = vec![Document::new("FAIL_TOKENS now")];
    let batch_status = analyzer.run(&mut batch_docs);

    let mut prog_docs = vec![Document::new("FAIL_TOKENS now")];
    let cancel = AtomicBool::new(false);
    let mut failed_event = None;
    let mut ok_steps = Vec::new();
    let prog_status = analyzer.run_progressive(&mut prog_docs, &cancel, |ev| {
        if let Some(err) = ev.failure {
            failed_event = Some((ev.timing.step_id, err, ev.skipped_dependents));
        } else {
            ok_steps.push(ev.timing.step_id);
        }
    });

    assert_eq!(prog_status, batch_status);
    let (failed_id, _err, skipped_deps) = failed_event.expect("expected test:tokens failure event");
    assert_eq!(failed_id, "test:tokens");
    assert!(skipped_deps.contains(&"test:pos"));
    assert!(skipped_deps.contains(&"test:stems"));
    assert!(skipped_deps.contains(&"test:lemmas"));

    // Independent sibling branches (test:sentences, test:lang, test:sentence-embed) all succeeded.
    assert!(ok_steps.contains(&"test:sentences"));
    assert!(ok_steps.contains(&"test:lang"));
    assert!(ok_steps.contains(&"test:sentence-embed"));
    assert_eq!(ran_embed.load(Ordering::SeqCst), 2);

    // Dependent layers are marked Status::Skipped on prog_docs[0], identical to Analyzer::run.
    assert!(matches!(prog_docs[0].status(Key::<PosTags>::DEFAULT.id()), Some(Status::Skipped(_))));
    assert!(matches!(prog_docs[0].status(Key::<Stems>::DEFAULT.id()), Some(Status::Skipped(_))));
    assert!(matches!(prog_docs[0].status(Key::<Lemmas>::DEFAULT.id()), Some(Status::Skipped(_))));

    let c = codecs();
    let b_bytes = export(&batch_docs[0], &c).unwrap().to_bytes().unwrap();
    let p_bytes = export(&prog_docs[0], &c).unwrap().to_bytes().unwrap();
    assert_eq!(p_bytes, b_bytes);
}

#[test]
fn cancellation_flag_stops_unstarted_downstream_steps() {
    let ran_downstream = Arc::new(AtomicUsize::new(0));
    let analyzer = Analyzer::builder()
        .add(Sentencer)
        .step(Bound::new(Tokenizer { fail_on_marker: false }))
        .add(Tagger)
        .add(Lemmatizer)
        .add(SlowSentenceEmbedder { sleep_ms: 0, ran: ran_downstream.clone() })
        .build()
        .unwrap();

    let mut docs = vec![Document::new("Cancel after stage 0")];
    let cancel = AtomicBool::new(false);
    let mut seen = Vec::new();
    analyzer.run_progressive(&mut docs, &cancel, |ev| {
        seen.push(ev.timing.step_id);
        if ev.timing.step_id == "test:sentences" {
            cancel.store(true, Ordering::Relaxed);
        }
    });

    assert_eq!(seen, vec!["test:sentences"]);
    assert_eq!(ran_downstream.load(Ordering::SeqCst), 0);
    assert!(docs[0].get::<Sentences>().is_some());
    assert!(docs[0].get::<Tokens>().is_none());
    assert!(docs[0].get::<PosTags>().is_none());
}

/// A step whose store is refused fails in its event. The tokens are on
/// the document already, skipped, so the tokenizer's own cannot be
/// stored: the layer stays as it came, and the event carries the
/// refusal and names the step that reads the layer.
#[test]
fn a_step_whose_store_is_refused_fails_in_its_event() {
    let analyzer =
        Analyzer::builder().add(Sentencer).add(Tokenizer { fail_on_marker: false }).add(Stemmer).build().unwrap();
    let tokens = Key::<Tokens>::DEFAULT.id();
    let came = |text: &str| {
        let mut d = Document::new(text);
        d.skip(tokens, "it came skipped".into(), Provenance::by("test:given")).unwrap();
        d
    };
    let mut batch_docs = vec![came("Hello world")];
    let batch_status = analyzer.run(&mut batch_docs);
    assert_eq!(batch_status, [Err(Error::Duplicate(tokens))]);

    let mut docs = vec![came("Hello world")];
    let mut events = Vec::new();
    let status = analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
        events.push((ev.timing.step_id, ev.failure, ev.skipped_dependents));
    });
    assert_eq!(status, batch_status);
    let refused = ("test:tokens", Some(Error::Duplicate(tokens)), vec!["test:stems"]);
    assert_eq!(events, [("test:sentences", None, vec![]), refused]);
    assert!(matches!(docs[0].status(tokens), Some(Status::Skipped(why)) if why == "it came skipped"));
    assert!(matches!(docs[0].status(Key::<Stems>::DEFAULT.id()), Some(Status::Skipped(_))));
    // Beside a document the step stores for, the refusal is still the
    // event's failure, and the step after it runs for the other. That
    // step's own output is refused too where its layer came with the
    // document, and the document keeps its first error.
    let stems = Key::<Stems>::DEFAULT.id();
    let mut docs = vec![came("Hello world"), Document::new("Rust pipelines")];
    docs[0].skip(stems, "it came skipped".into(), Provenance::by("test:given")).unwrap();
    let mut events = Vec::new();
    let status = analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
        events.push((ev.timing.step_id, ev.failure, ev.skipped_dependents));
    });
    assert_eq!(status, [Err(Error::Duplicate(tokens)), Ok(())]);
    let refused = ("test:tokens", Some(Error::Duplicate(tokens)), vec![]);
    let after = ("test:stems", Some(Error::Duplicate(stems)), vec![]);
    assert_eq!(events, [("test:sentences", None, vec![]), refused, after]);
    assert!(docs[1].present(stems));

    // The failure of an event is the first document's: here a refusal,
    // before another document's failed annotation.
    let analyzer =
        Analyzer::builder().add(Sentencer).add(Tokenizer { fail_on_marker: true }).add(Stemmer).build().unwrap();
    let mut docs = vec![came("Hello world"), Document::new("FAIL_TOKENS now")];
    let mut failures = Vec::new();
    let status = analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
        failures.push((ev.timing.step_id, ev.failure, ev.skipped_dependents));
    });
    assert_eq!(failures[1], ("test:tokens", Some(Error::Duplicate(tokens)), vec!["test:stems"]));
    assert_eq!(status[0], Err(Error::Duplicate(tokens)));
    assert!(matches!(status[1], Err(Error::Annotator { annotator: "test:tokens", .. })));
    assert!(matches!(docs[1].status(tokens), Some(Status::Failed(_))));
}

/// An annotator held until its gate opens, or ten seconds pass: with
/// it a test picks which of two steps reports first.
struct Held<A>(A, Arc<AtomicBool>);
impl<A: Annotator> Annotator for Held<A> {
    const ID: &'static str = A::ID;
    type Reads = A::Reads;
    type Writes = A::Writes;

    fn annotate(&self, input: Refs<'_, Self>) -> Result<Self::Writes, Error> {
        for _ in 0..10_000 {
            if self.1.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        self.0.annotate(input)
    }
}

/// A failed step names the steps skipped for it, and no others. The
/// language and the tokens both came with the document, skipped, so two
/// steps' stores are refused. The stemmer reads the tokens and not the
/// language: it is the tokenizer's dependent whichever of the two
/// reports first. Each round holds one of them until the other has.
#[test]
fn a_failed_step_names_only_the_steps_skipped_for_it() {
    let (language, tokens) = (Key::<Language>::DEFAULT.id(), Key::<Tokens>::DEFAULT.id());
    let by_language = ("test:lang", Some(Error::Duplicate(language)), vec![]);
    let by_tokens = ("test:tokens", Some(Error::Duplicate(tokens)), vec!["test:stems"]);
    for held in ["test:lang", "test:tokens"] {
        let open = Arc::new(AtomicBool::new(false));
        let gate = |step: &str| if step == held { open.clone() } else { Arc::new(AtomicBool::new(true)) };
        let analyzer = Analyzer::builder()
            .add(Held(LangDetector, gate("test:lang")))
            .add(Sentencer)
            .add(Held(Tokenizer { fail_on_marker: false }, gate("test:tokens")))
            .add(Stemmer)
            .build()
            .unwrap();
        let mut docs = vec![Document::new("Hello world")];
        for key in [language, tokens] {
            docs[0].skip(key, "it came skipped".into(), Provenance::by("test:given")).unwrap();
        }
        let mut failed = Vec::new();
        analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
            if ev.failure.is_some() {
                open.store(true, Ordering::SeqCst);
                failed.push((ev.timing.step_id, ev.failure, ev.skipped_dependents));
            }
        });
        let first_then_held = if held == "test:lang" { [&by_tokens, &by_language] } else { [&by_language, &by_tokens] };
        assert_eq!(failed.iter().collect::<Vec<_>>(), first_then_held, "{held} held");
        assert!(matches!(docs[0].status(Key::<Stems>::DEFAULT.id()), Some(Status::Skipped(_))), "{held} held");
    }
}

/// Reads the tokens and the language, two layers no step here makes
/// from one another.
struct LemmasByLanguage;
impl Annotator for LemmasByLanguage {
    const ID: &'static str = "test:lemmas-by-language";
    type Reads = (Tokens, Language);
    type Writes = (Lemmas,);

    fn annotate(&self, (tokens, language): (&Tokens, &Language)) -> Result<(Lemmas,), Error> {
        let mut lemma = Strs::default();
        for _ in tokens.spans.iter() {
            lemma.push(language.code.get(0));
        }
        Ok((Lemmas { lemma },))
    }
}

/// A deferred step declines only when every output is skipped. A complete
/// input is available, and either complete or failed output still lets the
/// step's own refused store report its error.
#[test]
fn a_dependent_put_off_is_reported_once_though_its_store_is_refused() {
    let put_off = "test:lemmas-by-language";
    let lemmas = Key::<Lemmas>::DEFAULT.id();
    for arrived in
        [Status::Skipped("it came skipped".into()), Status::Failed(Error::Duplicate(lemmas)), Status::Complete]
    {
        let open = Arc::new(AtomicBool::new(false));
        let analyzer = Analyzer::builder()
            .add(Sentencer)
            .add(Tokenizer { fail_on_marker: true })
            .add(Held(LangDetector, open.clone()))
            .add(LemmasByLanguage)
            .build()
            .unwrap();
        let mut docs = vec![Document::new("FAIL_TOKENS now")];
        match &arrived {
            Status::Skipped(why) => docs[0].skip(lemmas, why.clone(), Provenance::by("test:given")).unwrap(),
            Status::Failed(error) => docs[0].fail(lemmas, error.clone(), Provenance::by("test:given")).unwrap(),
            Status::Complete => {
                let tokens = Tokens { spans: Spans::new(turbo_analysis::ViewId::SOURCE), sentence: None };
                docs[0].add(&Key::<Tokens>::DEFAULT, tokens, Provenance::by("test:given")).unwrap();
                docs[0]
                    .add(&Key::<Lemmas>::DEFAULT, Lemmas { lemma: Strs::default() }, Provenance::by("test:given"))
                    .unwrap();
            }
        }
        let mut events = Vec::new();
        let status = analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
            if ev.failure.is_some() {
                open.store(true, Ordering::SeqCst);
            }
            events.push((ev.timing.step_id, ev.failure.is_some(), ev.skipped_dependents));
        });
        let by_tokens =
            ("test:tokens", true, if matches!(&arrived, Status::Complete) { vec![] } else { vec![put_off] });
        let failed = !matches!(&arrived, Status::Skipped(_));
        assert_eq!(
            events,
            [("test:sentences", false, vec![]), by_tokens, ("test:lang", false, vec![]), (put_off, failed, vec![])],
            "{arrived:?}"
        );
        assert!(matches!(status[0], Err(Error::Annotator { annotator: "test:tokens", .. })));
        assert_eq!(docs[0].status(lemmas), Some(&arrived));
    }
}

/// Reads the stems alone: nothing the tokenizer writes.
struct LanguageOfStems;
impl Annotator for LanguageOfStems {
    const ID: &'static str = "test:language-of-stems";
    type Reads = (Stems,);
    type Writes = (Language,);

    fn annotate(&self, (stems,): (&Stems,)) -> Result<(Language,), Error> {
        Ok((Language { code: stems.stem.clone(), score: vec![1.0] },))
    }
}

/// A failed step names the steps skipped behind its dependents too. The
/// tokenizer fails, the stemmer is skipped for want of tokens, and the
/// step that reads only the stems is skipped for want of those: both
/// are the tokenizer's.
#[test]
fn a_failed_step_names_the_steps_skipped_behind_its_dependents() {
    let analyzer = Analyzer::builder()
        .add(Sentencer)
        .add(Tokenizer { fail_on_marker: true })
        .add(Stemmer)
        .add(LanguageOfStems)
        .build()
        .unwrap();
    let mut docs = vec![Document::new("FAIL_TOKENS now")];
    let mut events = Vec::new();
    analyzer.run_progressive(&mut docs, &AtomicBool::new(false), |ev| {
        events.push((ev.timing.step_id, ev.failure.is_some(), ev.skipped_dependents));
    });
    let by_tokens = ("test:tokens", true, vec!["test:stems", "test:language-of-stems"]);
    assert_eq!(events, [("test:sentences", false, vec![]), by_tokens]);
    assert!(matches!(docs[0].status(Key::<Language>::DEFAULT.id()), Some(Status::Skipped(_))));
}
