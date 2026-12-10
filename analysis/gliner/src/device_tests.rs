//! The core bundle's sessions and rows (#2915), on the tiny DeBERTa-v2
//! bundle of testdata through the CPU backend: calls at the same time take
//! a session each, the rows of one run are the rows run alone, and a limit
//! over the bundle's is refused.

use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use turbo_analysis::{Annotator, Document, Key, ModelRef, Span, Spans, View};
use turbo_analysis_layers::Tokens;

use super::*;
use crate::{Config, Decode, ExtractionSchema, GlinerAnnotator, Model};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn options(max_batch: u32) -> EncoderOptions {
    EncoderOptions { max_batch, cpu_threads: 1, ..EncoderOptions::default() }
}

fn table(o: &EncoderOptions) -> Result<(Table, turbo::deberta::Config), turbo::status::Error> {
    let snapshot = BundleSnapshot::open(&root().join("testdata/tiny-deberta-bundle"))?;
    Table::open(&snapshot, o, None)
}

/// An input of `words` words after one prompt, its ids from `seed` on.
fn input(words: usize, seed: u32) -> PackedInput {
    PackedInput {
        ids: (0..words as u32 + 4).map(|i| 1000 + seed + i).collect(),
        prompts: vec![1],
        words: (3..3 + words).collect(),
    }
}

fn states(table: &Table, packed: &[&PackedInput]) -> Vec<f32> {
    let mut out = Vec::new();
    table.states(packed, &mut out).unwrap();
    out
}

/// Whether a call encodes while another caller holds a session, and what
/// it read. A call that has to wait is given half a second to show it.
fn encodes_beside_a_held_session(table: &Table, p: &PackedInput) -> Option<Vec<f32>> {
    let (inside, is_inside) = mpsc::channel();
    let (release, released) = mpsc::channel::<()>();
    let (done, is_done) = mpsc::channel();
    let patience = if table.runs.len() > 1 { Duration::from_secs(120) } else { Duration::from_millis(500) };
    std::thread::scope(|scope| {
        scope.spawn(move || {
            table.runs.with_run(|_| {
                inside.send(()).unwrap();
                released.recv().unwrap();
            })
        });
        is_inside.recv().unwrap();
        scope.spawn(move || done.send(states(table, &[p])).unwrap());
        let read = is_done.recv_timeout(patience).ok();
        release.send(()).unwrap();
        read
    })
}

#[test]
fn a_call_waits_for_the_one_session_and_encodes_beside_a_second() {
    let p = input(6, 0);
    let (mut table, _) = table(&options(0)).unwrap();
    let alone = states(&table, &[&p]);
    assert_eq!(table.session_statuses().len(), 1);
    assert_eq!(encodes_beside_a_held_session(&table, &p), None, "one session: the second call waits for it");

    table.open_sessions(2).unwrap();
    assert_eq!(table.session_statuses().len(), 2);
    let beside = encodes_beside_a_held_session(&table, &p).expect("two sessions: the second call does not wait");
    assert_eq!(beside, alone, "a second session reads what the first reads");
    // Asking for no more than there are makes none.
    table.open_sessions(1).unwrap();
    assert_eq!(table.session_statuses().len(), 2);
    assert!(table.session_statuses().iter().all(|s| !s.active && !s.poisoned));
}

#[test]
fn the_rows_of_one_run_are_the_rows_run_alone() {
    let (one, _) = table(&options(0)).unwrap();
    assert_eq!(one.max_batch(), 1, "max_batch 0 is one row a run");
    let (four, _) = table(&options(4)).unwrap();
    assert_eq!(four.max_batch(), 4);
    // Rows of different lengths, so every row but the longest is padded.
    let inputs = [input(3, 0), input(40, 100), input(1, 200), input(17, 300)];
    let packed: Vec<&PackedInput> = inputs.iter().collect();
    let together = states(&four, &packed);
    let alone: Vec<f32> = packed.iter().flat_map(|p| states(&one, &[p])).collect();
    assert_eq!(together.len(), alone.len());
    let worst = together.iter().zip(&alone).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(worst < 1e-5, "rows of one run differ from the rows alone by {worst:e}");
    four.runs.with_run(|run| assert_eq!(run.rows.len(), 4, "the four inputs were one run"));

    let e = one.states(&packed, &mut Vec::new()).unwrap_err();
    assert!(e.contains("4 rows over max_batch 1"), "{e}");
}

#[test]
fn a_limit_over_the_bundles_is_refused_and_a_lower_one_is_the_sessions() {
    // The tiny bundle takes 8 rows of 128 tokens.
    let over = |o: EncoderOptions| table(&o).err().expect("over the bundle's limit");
    let e = over(EncoderOptions { max_seq: 129, ..options(0) });
    assert_eq!((e.code, e.field), (turbo::status::UNSUPPORTED_OPTION, 2), "{e}");
    assert!(e.message.contains("max_seq 129 is over the model's 128"), "{e}");
    let e = over(options(9));
    assert_eq!((e.code, e.field), (turbo::status::UNSUPPORTED_OPTION, 1), "{e}");
    assert!(e.message.contains("max_batch 9 is over the model's 8"), "{e}");

    let (lower, config) = table(&EncoderOptions { max_seq: 64, ..options(0) }).unwrap();
    assert_eq!(config.max_sequence, 64, "the session's sequence is the encoder's longest");
    assert_eq!((lower.model_max_seq, lower.placement.max_seq), (128, 64));
}

/// The heads fixture over the tiny encoder of width 32, its marker ids
/// past the SentencePiece model's pieces and inside the encoder's
/// vocabulary.
fn model(max_batch: u32, sessions: u32) -> Model {
    let config = Config {
        hidden: 16,
        projection_factor: 4,
        prompt_factor: 4,
        out_project_mlp: true,
        token_level: false,
        prompt_projection: true,
        max_width: 3,
        entity_token: 30000,
        separator_token: 30001,
        cls_token: 101,
        eos_token: 102,
    };
    let spm = std::fs::read(root().join("testdata/sentencepiece/unigram-identity.model")).unwrap();
    let identity = ModelRef { id: "turboembed/tiny-deberta".into(), revision: "1".into(), sha256: String::new() };
    let heads = include_bytes!("../tests/fixtures/heads.safetensors");
    Model::open_on(&root().join("testdata/tiny-deberta-bundle"), &options(max_batch), config, heads, &spm, identity)
        .unwrap()
        .with_sessions(sessions)
        .unwrap()
}

/// The rows each session's last run took.
fn last_runs(model: &Model) -> Vec<u32> {
    let crate::Backend::Table(table, _) = &model.encoder else { panic!("a core bundle") };
    (0..table.runs.len()).map(|_| table.runs.with_run(|run| run.rows.len())).collect()
}

#[test]
fn a_long_documents_windows_go_through_the_encoder_together() {
    let text = "Alice visited Paris in May and Bob met Carol near Lake Geneva before the long winter .".repeat(40);
    let doc = Document::new(text.trim_end());
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let mut spans = Spans::new(view.id());
    let mut at = 0u32;
    for word in view.text().split(' ') {
        spans.push(Span::new(at, at + word.len() as u32));
        at += word.len() as u32 + 1;
    }
    let tokens = Tokens { spans, sentence: None };
    let schema = ExtractionSchema::new(vec!["person".into(), "place".into()], 0.0, Decode::Flat).unwrap();

    let (alone, together) = (Arc::new(model(0, 1)), Arc::new(model(4, 1)));
    assert_eq!((alone.batch_limit(), together.batch_limit()), (1, 4));
    let windows = crate::window::pack_windows(&alone, &schema, view, &tokens, None).map_err(String::from).unwrap();
    let last = (windows.len() - 1) % 4 + 1;
    assert!(windows.len() > 4 && last > 1, "{} windows: a full run and a part of one", windows.len());

    let annotate = |model: &Arc<Model>| {
        GlinerAnnotator::new(Arc::clone(model), schema.clone()).annotate((view, &tokens, None)).unwrap()
    };
    let ((want, want_logits), (got, got_logits)) = (annotate(&alone), annotate(&together));
    assert!(!want.tokens.is_empty());
    assert_eq!((want.spans.columns(), &want.tokens, &want.kind), (got.spans.columns(), &got.tokens, &got.kind));
    for (a, b) in want_logits.logits.iter().zip(&got_logits.logits) {
        assert!((a - b).abs() < 1e-4, "logit {a} alone, {b} in a run of rows");
    }
    assert_eq!(last_runs(&alone), [1], "one row a run");
    assert_eq!(last_runs(&together), [last as u32], "the last run took the windows left over, together");
}

/// A document of `text`'s words, a token each, split at spaces.
fn words(text: &str) -> (Document, Tokens) {
    let doc = Document::new(text);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let mut spans = Spans::new(view.id());
    let mut at = 0u32;
    for word in text.split(' ') {
        spans.push(Span::new(at, at + word.len() as u32));
        at += word.len() as u32 + 1;
    }
    (doc, Tokens { spans, sentence: None })
}

#[test]
fn the_windows_of_several_documents_go_through_the_encoder_together() {
    // Four short documents of one window each, of different lengths, so
    // every row of the run but the longest is padded.
    let texts = [
        "Alice visited Paris in May .",
        "Bob met Carol near Lake Geneva before the long winter and the spring after it .",
        "Dana .",
        "Erin flew from Oslo to Rome with Frank and Grace in June .",
    ];
    let docs: Vec<_> = texts.iter().map(|t| words(t)).collect();
    let schema = ExtractionSchema::new(vec!["person".into(), "place".into()], 0.0, Decode::Flat).unwrap();
    let (alone, together) = (Arc::new(model(0, 1)), Arc::new(model(4, 1)));
    let inputs: Vec<_> = docs.iter().map(|(d, t)| (d.require(&Key::<View>::DEFAULT).unwrap(), t, None)).collect();
    for &(view, tokens, _) in &inputs {
        let windows = crate::window::pack_windows(&alone, &schema, view, tokens, None).map_err(String::from).unwrap();
        assert_eq!(windows.len(), 1, "one window a document");
    }

    let want: Vec<_> = {
        let one = GlinerAnnotator::new(Arc::clone(&alone), schema.clone());
        inputs.iter().map(|&i| one.annotate(i).unwrap()).collect()
    };
    let got = GlinerAnnotator::new(Arc::clone(&together), schema).annotate_batch(inputs);
    assert_eq!(last_runs(&together), [4], "the four documents' windows were the rows of one run");
    assert_eq!(got.len(), want.len());
    let mut found = 0;
    for (d, (got, (want, want_logits))) in got.into_iter().zip(&want).enumerate() {
        let (got, got_logits) = got.unwrap();
        // The logits first, so a difference in the entities is read
        // beside the difference measured.
        assert_eq!(got_logits.logits.len(), want_logits.logits.len(), "document {d}");
        for (a, b) in want_logits.logits.iter().zip(&got_logits.logits) {
            assert!((a - b).abs() < 1e-4, "document {d}: logit {a} alone, {b} in a run of documents");
        }
        assert_eq!(
            (want.spans.columns(), &want.tokens, &want.kind),
            (got.spans.columns(), &got.tokens, &got.kind),
            "document {d}"
        );
        found += want.tokens.len();
    }
    assert!(found > 0, "entities to compare");
}

#[test]
fn a_document_that_does_not_pack_fails_alone_in_a_run_of_documents() {
    let (good, tokens) = words("Alice visited Paris in May .");
    let view = good.require(&Key::<View>::DEFAULT).unwrap();
    let (other, other_tokens) = words("Bob met Carol near Lake Geneva .");
    let other_view = other.require(&Key::<View>::DEFAULT).unwrap();
    // Tokens of another view do not pack.
    let bad = Tokens { spans: Spans::new(turbo_analysis::ViewId(99)), sentence: None };
    let schema = ExtractionSchema::new(vec!["person".into(), "place".into()], 0.0, Decode::Flat).unwrap();
    let together = Arc::new(model(4, 1));
    let annotator = GlinerAnnotator::new(Arc::clone(&together), schema);
    let want = [
        annotator.annotate((view, &tokens, None)).unwrap(),
        annotator.annotate((other_view, &other_tokens, None)).unwrap(),
    ];

    let mut got =
        annotator.annotate_batch(vec![(view, &tokens, None), (view, &bad, None), (other_view, &other_tokens, None)]);
    let refused = got.remove(1).err().expect("tokens of another view are refused");
    assert!(refused.to_string().contains("input view"), "{refused}");
    assert_eq!(last_runs(&together), [2], "the two documents that packed were one run");
    for (d, (got, (want, want_logits))) in got.into_iter().zip(&want).enumerate() {
        let (got, got_logits) = got.unwrap();
        for (a, b) in want_logits.logits.iter().zip(&got_logits.logits) {
            assert!((a - b).abs() < 1e-4, "document {d}: logit {a} alone, {b} in a run of documents");
        }
        assert_eq!((want.spans.columns(), &want.kind), (got.spans.columns(), &got.kind), "document {d}");
    }
}

#[test]
fn an_analyzer_over_several_documents_runs_their_windows_together() {
    use turbo_analysis::{Analyzer, Bound, Provenance};
    use turbo_analysis_layers::Entities;
    let texts = ["Alice visited Paris in May .", "Bob met Carol near Lake Geneva .", "Dana .", "Erin flew to Rome ."];
    let mut docs: Vec<Document> = texts
        .iter()
        .map(|t| {
            let (mut doc, tokens) = words(t);
            doc.add(&Key::DEFAULT, tokens, Provenance::by("fixture:tokens")).unwrap();
            doc
        })
        .collect();
    let schema = ExtractionSchema::new(vec!["person".into(), "place".into()], 0.0, Decode::Flat).unwrap();
    let together = Arc::new(model(4, 1));
    let analyzer = Analyzer::builder()
        .given(Key::<Tokens>::DEFAULT)
        .step(Bound::new(GlinerAnnotator::new(Arc::clone(&together), schema)))
        .build()
        .unwrap();
    assert!(analyzer.run(&mut docs).iter().all(Result::is_ok));
    assert_eq!(last_runs(&together), [4], "the analyzer handed the step the four documents at once");
    assert!(docs.iter().all(|d| d.get::<Entities>().is_some()));
}
