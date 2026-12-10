//! The core bundle's sessions and rows (#2915), on the tiny DeBERTa-v2
//! bundle of testdata through the CPU backend: calls at the same time take
//! a session each, the rows of one run are the rows run alone, and a limit
//! over the bundle's is refused.

use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use turbo_analysis::{Annotator, Document, Key, ModelRef, Provenance, Span, Spans, View, ViewBuilder, ViewId};
use turbo_analysis_layers::{Entities, Tokens};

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

fn schema() -> ExtractionSchema {
    ExtractionSchema::new(vec!["person".into(), "place".into()], 0.0, Decode::Flat).unwrap()
}

fn empty_document() -> (Document, Tokens) {
    let doc = Document::new("");
    let id = doc.require(&Key::<View>::DEFAULT).unwrap().id();
    (doc, Tokens { spans: Spans::new(id), sentence: None })
}

/// A child view whose text is the source without its first byte, so a span
/// in the child is one byte later in the source.
fn child_document(source_text: &str) -> (Document, Tokens) {
    let mut doc = Document::new(source_text);
    let source = doc.require(&Key::<View>::DEFAULT).unwrap().clone();
    let mut builder = ViewBuilder::new(source.text());
    builder.replace(1, "");
    let (text, alignment) = builder.finish();
    doc.add(&Key::<View>::named("child"), View::derived(&source, text, alignment), Provenance::by("fixture:view"))
        .unwrap();
    let tokens = {
        let child = doc.require(&Key::<View>::named("child")).unwrap();
        let mut spans = Spans::new(child.id());
        let mut at = 0u32;
        for word in child.text().split(' ') {
            spans.push(Span::new(at, at + word.len() as u32));
            at += word.len() as u32 + 1;
        }
        Tokens { spans, sentence: None }
    };
    (doc, tokens)
}

fn round_trip_offsets(view: &View, entities: &Entities) {
    assert_eq!(entities.spans.view(), view.id());
    let (starts, ends) = entities.spans.columns();
    for (&start, &end) in starts.iter().zip(ends) {
        let span = Span::new(start, end);
        let text = view.text();
        assert!(text.is_char_boundary(start as usize) && text.is_char_boundary(end as usize));
        assert!(!text[start as usize..end as usize].is_empty());
        assert_eq!(view.span_from_utf16(view.span_to_utf16(span)).unwrap(), span);
        assert_eq!(view.span_from_code_point(view.span_to_code_point(span)).unwrap(), span);
    }
}

fn same_entities(got: (Entities, crate::Decisions), want: &(Entities, crate::Decisions), what: &str) {
    let (got, got_logits) = got;
    let (want, want_logits) = want;
    assert_eq!(got_logits.logits.len(), want_logits.logits.len(), "{what}");
    for (a, b) in want_logits.logits.iter().zip(&got_logits.logits) {
        assert!((a - b).abs() < 1e-4, "{what}: logit {a} alone, {b} in a run of documents");
    }
    assert_eq!(
        (want.spans.columns(), &want.tokens, &want.kind),
        (got.spans.columns(), &got.tokens, &got.kind),
        "{what}"
    );
}

/// The second window of a long document shares a run with the next
/// document. It stays on the long document, and a document that does not
/// pack does not leave a partial run for the call after it.
#[test]
fn a_two_window_document_keeps_its_second_window_off_the_next_document() {
    let schema = schema();
    let (alone, together) = (Arc::new(model(0, 1)), Arc::new(model(2, 1)));
    let sentence = "Zoë met Bob 🙂 in Paris";
    let (long_doc, long_tokens) = {
        let mut found = None;
        for n in 1..400 {
            let text = format!("{sentence} ").repeat(n).trim_end().to_string();
            let (doc, tokens) = words(&text);
            let view = doc.require(&Key::<View>::DEFAULT).unwrap();
            let windows =
                crate::window::pack_windows(&together, &schema, view, &tokens, None).map_err(String::from).unwrap();
            if windows.len() == 2 {
                assert_eq!(windows[0].tokens.start, 0);
                assert_eq!(windows[0].tokens.end, windows[1].tokens.start);
                assert!(windows[1].tokens.end > windows[1].tokens.start);
                assert_eq!(windows[1].tokens.end, tokens.spans.columns().0.len());
                found = Some((doc, tokens));
                break;
            }
            assert!(windows.len() < 2, "{n} sentences jumped past two windows");
        }
        found.expect("a document of two windows")
    };
    let (short_doc, short_tokens) = words("Alice visited Paris in May .");
    let (empty_doc, empty_tokens) = empty_document();
    let (next_doc, next_tokens) = words("Erin flew to Rome .");
    let short_view = short_doc.require(&Key::<View>::DEFAULT).unwrap();
    let empty_view = empty_doc.require(&Key::<View>::DEFAULT).unwrap();
    let long_view = long_doc.require(&Key::<View>::DEFAULT).unwrap();
    let next_view = next_doc.require(&Key::<View>::DEFAULT).unwrap();
    let inputs = vec![
        (short_view, &short_tokens, None),
        (empty_view, &empty_tokens, None),
        (long_view, &long_tokens, None),
        (next_view, &next_tokens, None),
    ];
    let one = GlinerAnnotator::new(Arc::clone(&alone), schema.clone());
    let want: Vec<_> = inputs.iter().map(|&i| one.annotate(i).unwrap()).collect();
    let batch = GlinerAnnotator::new(Arc::clone(&together), schema.clone());
    let got = batch.annotate_batch(inputs);
    // short, the long document's two windows, next: four rows. The last
    // run is the long document's second window beside the next document.
    assert_eq!(last_runs(&together), [2]);
    let views = [short_view, empty_view, long_view, next_view];
    let mut multibyte = false;
    for (i, (got, want)) in got.into_iter().zip(&want).enumerate() {
        let (entities, logits) = got.unwrap();
        round_trip_offsets(views[i], &entities);
        if i == 1 {
            assert!(entities.tokens.is_empty(), "an empty document has no entities");
        }
        if i == 2 {
            assert!(!entities.tokens.is_empty(), "the two-window document has entities");
            let (starts, ends) = entities.spans.columns();
            multibyte = starts
                .iter()
                .zip(ends)
                .any(|(&a, &b)| views[i].text()[a as usize..b as usize].bytes().any(|c| c > 127));
        }
        same_entities((entities, logits), want, &format!("document {i}"));
    }
    assert!(multibyte, "a span of the long document covers Zoë or the emoji");
    let (starts, ends) = long_tokens.spans.columns();
    let token = Span::new(starts[0], ends[0]);
    let utf16 = long_view.span_to_utf16(token);
    let points = long_view.span_to_code_point(token);
    assert_ne!(utf16.len(), token.end - token.start, "Zoë is more bytes than UTF-16 units");
    assert_ne!(points.len(), token.end - token.start, "Zoë is more bytes than code points");
    assert_eq!(long_view.span_from_utf16(utf16).unwrap(), token);
    assert_eq!(long_view.span_from_code_point(points).unwrap(), token);

    let bad = Tokens { spans: Spans::new(ViewId(99)), sentence: None };
    let mut got = batch.annotate_batch(vec![
        (short_view, &short_tokens, None),
        (long_view, &long_tokens, None),
        (long_view, &bad, None),
        (next_view, &next_tokens, None),
    ]);
    let next_got = got.pop().unwrap().unwrap();
    let refused = got.pop().unwrap().err().expect("tokens of another view are refused");
    let long_got = got.pop().unwrap().unwrap();
    let short_got = got.pop().unwrap().unwrap();
    assert!(refused.to_string().contains("input view"), "{refused}");
    same_entities(short_got, &want[0], "short beside a refusal");
    same_entities(long_got, &want[2], "long beside a refusal");
    same_entities(next_got, &want[3], "next beside a refusal");
    let status = together.encoder_session_status().unwrap();
    assert!(!status.active && !status.poisoned, "a refusal leaves the session idle");
    let again = batch.annotate_batch(vec![(next_view, &next_tokens, None)]);
    same_entities(again.into_iter().next().unwrap().unwrap(), &want[3], "the call after a refusal");
    assert_eq!(last_runs(&together), [1], "the next call does not append to the run that failed");
    let status = together.encoder_session_status().unwrap();
    assert!(!status.active && !status.poisoned);
}

/// Spans of a child view stay on that view when its window shares a run
/// with other documents. Duplicate texts stay separate results.
#[test]
fn spans_of_a_child_view_stay_on_that_view_when_documents_share_a_run() {
    let schema = schema();
    let (alone, together) = (Arc::new(model(0, 1)), Arc::new(model(4, 1)));
    let (child_doc, child_tokens) = child_document("XZoë visited Paris 🙂 .");
    let child = child_doc.require(&Key::<View>::named("child")).unwrap();
    assert_eq!(child.text(), "Zoë visited Paris 🙂 .");
    assert_ne!(child.id(), ViewId::SOURCE);
    let (empty_doc, empty_tokens) = empty_document();
    let (bob_doc, bob_tokens) = words("Bob met Carol near Lake Geneva .");
    let (copy_doc, copy_tokens) = words("Bob met Carol near Lake Geneva .");
    let empty_view = empty_doc.require(&Key::<View>::DEFAULT).unwrap();
    let bob_view = bob_doc.require(&Key::<View>::DEFAULT).unwrap();
    let copy_view = copy_doc.require(&Key::<View>::DEFAULT).unwrap();
    let inputs = vec![
        (child, &child_tokens, None),
        (empty_view, &empty_tokens, None),
        (bob_view, &bob_tokens, None),
        (copy_view, &copy_tokens, None),
    ];
    let one = GlinerAnnotator::new(Arc::clone(&alone), schema.clone());
    let want: Vec<_> = inputs.iter().map(|&i| one.annotate(i).unwrap()).collect();
    let batch = GlinerAnnotator::new(Arc::clone(&together), schema);
    let mut got = batch.annotate_batch(inputs);
    assert_eq!(last_runs(&together), [3], "the three windows of text were one run");
    let copy_got = got.pop().unwrap().unwrap();
    let bob_got = got.pop().unwrap().unwrap();
    let empty_got = got.pop().unwrap().unwrap();
    let (child_entities, child_logits) = got.pop().unwrap().unwrap();
    round_trip_offsets(child, &child_entities);
    assert!(!child_entities.tokens.is_empty(), "the child view has entities");
    let source = child_doc.require(&Key::<View>::DEFAULT).unwrap();
    let (starts, ends) = child_entities.spans.columns();
    for (&start, &end) in starts.iter().zip(ends) {
        let span = Span::new(start, end);
        let mapped = child_doc.map_span(child.id(), ViewId::SOURCE, span).unwrap();
        assert_eq!(child_doc.map_span(ViewId::SOURCE, child.id(), mapped).unwrap(), span);
        assert_eq!(mapped, child.alignment().span_to_parent(span));
        assert_eq!((mapped.start, mapped.end), (span.start + 1, span.end + 1));
        assert_eq!(
            &source.text()[mapped.start as usize..mapped.end as usize],
            &child.text()[span.start as usize..span.end as usize]
        );
    }
    same_entities((child_entities, child_logits), &want[0], "child");
    let (empty_entities, empty_logits) = empty_got;
    assert!(empty_entities.tokens.is_empty());
    assert_eq!(empty_entities.spans.view(), empty_view.id());
    same_entities((empty_entities, empty_logits), &want[1], "empty");
    let (bob_entities, bob_logits) = bob_got;
    let (copy_entities, copy_logits) = copy_got;
    assert_eq!(bob_entities.spans.view(), bob_view.id());
    assert_eq!(copy_entities.spans.view(), copy_view.id());
    assert_eq!(bob_entities.spans.columns(), copy_entities.spans.columns());
    round_trip_offsets(bob_view, &bob_entities);
    round_trip_offsets(copy_view, &copy_entities);
    same_entities((bob_entities, bob_logits), &want[2], "bob");
    same_entities((copy_entities, copy_logits), &want[3], "duplicate of bob");
}

/// A row of exactly the session stride is scored. One token past it is
/// refused before `Rows::push`, and the next call is a fresh run.
#[test]
fn a_row_of_the_stride_is_accepted_and_one_past_it_is_refused_before_push() {
    let schema = schema();
    let model = model(2, 1);
    let stride = model.context_limit();
    assert_eq!(stride, 128, "the tiny bundle's session stride");
    let mut exact = model.pack(&["Alice"], &schema).unwrap();
    let fill = exact.ids[exact.words[0]];
    let eos = exact.ids.pop().unwrap();
    assert!(exact.ids.len() < stride - 1);
    exact.ids.resize(stride - 1, fill);
    exact.ids.push(eos);
    assert_eq!(exact.ids.len(), stride);
    let short = model.pack(&["Bob"], &schema).unwrap();
    model.score_batch(&[&exact, &short], &schema).unwrap();
    assert_eq!(last_runs(&model), [2]);

    let mut over = exact.clone();
    over.ids.pop();
    over.ids.push(fill);
    over.ids.push(eos);
    assert_eq!(over.ids.len(), stride + 1);
    let err = model.score_batch(&[&short, &over], &schema).unwrap_err();
    assert!(err.contains("max_sequence"), "{err}");
    assert_eq!(last_runs(&model), [2], "refused before the session was cleared or a row was pushed");
    let status = model.encoder_session_status().unwrap();
    assert!(!status.active && !status.poisoned);

    model.score_batch(&[&short], &schema).unwrap();
    assert_eq!(last_runs(&model), [1], "the next call replaces the run");
    let status = model.encoder_session_status().unwrap();
    assert!(!status.active && !status.poisoned);
}
