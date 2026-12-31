//! The windows of several documents through the encoder together (#3696):
//! a run of the tiny bundle takes the windows of more than one document,
//! and each document is handed back its own entities, on its own view.

use turbo_analysis::{Document, Key, Provenance, Span, Spans, View, ViewBuilder, ViewId};
use turbo_analysis_layers::{Entities, Tokens};

use super::*;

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
    assert_eq!(got.score.len(), want.score.len(), "{what}");
    for (a, b) in want.score.iter().zip(&got.score) {
        assert!((a - b).abs() < 1e-4, "{what}: score {a} alone, {b} in a run of documents");
    }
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

#[test]
fn a_multi_run_batch_across_documents_matches_single_document_annotation() {
    let schema = schema();
    let (alone, together) = (Arc::new(model(1, 1)), Arc::new(model(3, 1)));
    let long_text = "Zoë visited Paris 🙂 and Bob met Carol near Lake Geneva . ".repeat(24);
    let (long_doc, long_tokens) = words(long_text.trim_end());
    let long_view = long_doc.require(&Key::<View>::DEFAULT).unwrap();
    let long_windows =
        crate::window::pack_windows(&together, &schema, long_view, &long_tokens, None).map_err(String::from).unwrap();
    assert!(long_windows.len() >= 4, "single document exceeds batch_limit 3: {}", long_windows.len());

    let short_texts = [
        "Alice visited Paris in May .",
        "Bob met Carol near Lake Geneva .",
        "Dana flew to Oslo .",
        "Erin met Frank in Rome .",
        "Grace visited Tokyo in June .",
    ];
    let shorts: Vec<_> = short_texts.iter().map(|t| words(t)).collect();
    let (empty_doc, empty_tokens) = empty_document();
    let (child_doc, child_tokens) = child_document("XZoë met Bob in Rome 🙂 .");
    let empty_view = empty_doc.require(&Key::<View>::DEFAULT).unwrap();
    let child_view = child_doc.require(&Key::<View>::named("child")).unwrap();
    let bad_tokens = Tokens { spans: Spans::new(ViewId(77)), sentence: None };

    let valid_inputs = vec![
        (shorts[0].0.require(&Key::<View>::DEFAULT).unwrap(), &shorts[0].1, None),
        (empty_view, &empty_tokens, None),
        (long_view, &long_tokens, None),
        (child_view, &child_tokens, None),
        (shorts[1].0.require(&Key::<View>::DEFAULT).unwrap(), &shorts[1].1, None),
        (shorts[2].0.require(&Key::<View>::DEFAULT).unwrap(), &shorts[2].1, None),
        (shorts[3].0.require(&Key::<View>::DEFAULT).unwrap(), &shorts[3].1, None),
        (shorts[4].0.require(&Key::<View>::DEFAULT).unwrap(), &shorts[4].1, None),
    ];
    let single = GlinerAnnotator::new(Arc::clone(&alone), schema.clone());
    let want: Vec<_> = valid_inputs.iter().map(|&input| single.annotate(input).unwrap()).collect();

    let mut batch_inputs = valid_inputs.clone();
    batch_inputs.insert(4, (long_view, &bad_tokens, None));
    let batch = GlinerAnnotator::new(Arc::clone(&together), schema);
    let mut got = batch.annotate_batch(batch_inputs);
    assert!(got.remove(4).is_err(), "mismatched token view fails its document alone");
    assert_eq!(got.len(), want.len());
    for (i, (got_doc, want_doc)) in got.into_iter().zip(&want).enumerate() {
        let (entities, decisions) = got_doc.unwrap();
        round_trip_offsets(valid_inputs[i].0, &entities);
        same_entities((entities, decisions), want_doc, &format!("multi-run document {i}"));
    }
    assert_eq!(batch.batch_run_telemetry(), crate::BatchRunTelemetry::default());
}

/// On a device whose heads stay on the host, the heads read one run while
/// the next is encoded: a call then takes several runs, and gives what it
/// gave a run at a time. The bundle runs on the CPU here, under a device's
/// name.
#[test]
fn runs_that_overlap_the_heads_give_the_same_entities() {
    let long = "Zoë visited Paris 🙂 and Bob met Carol near Lake Geneva . ".repeat(24);
    let docs = [words(long.trim_end()), words("Dana flew to Oslo ."), words("Erin met Frank in Rome .")];
    let inputs: Vec<_> = docs.iter().map(|(d, t)| (d.require(&Key::<View>::DEFAULT).unwrap(), t, None)).collect();
    let (host, mut device) = (model(1, 1), model(1, 1));
    assert_eq!((host.batch_limit(), host.call_limit()), (1, 1), "on the CPU nothing overlaps");
    let crate::Backend::Table(table, _) = &mut device.encoder else { panic!("the model runs on a core bundle") };
    table.execution.backend = "npu".into();
    assert_eq!((device.batch_limit(), device.call_limit()), (1, crate::overlap::RUNS));
    // The caller's thread, at each run, says whether it read the run before.
    let read_here = Arc::new(Asked::default());
    let of = |model: Model| {
        crate::HEADS_THRESHOLD.set(None);
        let model = model.with_run_gate(Arc::clone(&read_here) as _);
        let got = GlinerAnnotator::new(Arc::new(model), schema()).annotate_batch(inputs.clone());
        (got, std::mem::take(&mut *read_here.0.lock().unwrap()))
    };
    let ((got, beside), (want, alone)) = (of(device), of(host));
    for (i, (got, want)) in got.into_iter().zip(want).enumerate() {
        same_entities(got.unwrap(), &want.unwrap(), &format!("document {i}"));
    }
    let runs = alone.len();
    assert!(runs > crate::overlap::RUNS, "{runs} runs are more than one call");
    assert_eq!(alone, (0..runs).map(|run| run > 0).collect::<Vec<_>>());
    // Only a call's last run is read by the caller, with no next one to encode.
    let first_of_a_later_call = |run| run > 0 && run % crate::overlap::RUNS == 0;
    assert_eq!(beside, (0..runs).map(first_of_a_later_call).collect::<Vec<_>>());
}

/// A gate that notes whether its asker has read a run since the last ask.
#[derive(Default)]
struct Asked(std::sync::Mutex<Vec<bool>>);

impl turbo_analysis_embed::encoder::RunGate for Asked {
    fn admit(&self) -> Result<Box<dyn turbo_analysis_embed::encoder::Admitted + '_>, turbo::status::Error> {
        self.0.lock().unwrap().push(crate::HEADS_THRESHOLD.take().is_some());
        Ok(Box::new(Leave))
    }
}

/// A refused or failed run costs its own document, whether or not the call
/// held the runs of other documents.
#[test]
fn a_failed_run_costs_no_more_where_the_heads_overlap() {
    let long = "Zoë visited Paris 🙂 and Bob met Carol near Lake Geneva . ".repeat(24);
    let short = "Dana flew to Oslo .";
    let docs = [short, long.trim_end(), short, short, short].map(words);
    let inputs: Vec<_> = docs.iter().map(|(d, t)| (d.require(&Key::<View>::DEFAULT).unwrap(), t, None)).collect();
    let ends = |backend: &str, refusals: usize, good: Option<usize>| -> Vec<Option<turbo_analysis::Error>> {
        let gate = Refusing { left: refusals.into(), code: turbo::status::BUSY };
        let mut model = model(1, 1).with_run_gate(Arc::new(gate));
        let crate::Backend::Table(table, _) = &mut model.encoder else { panic!("the model runs on a core bundle") };
        table.execution.backend = backend.into();
        *table.fault.lock().unwrap() = good.map(|runs| (runs, turbo::status::RUNTIME));
        let got = GlinerAnnotator::new(Arc::new(model), schema()).annotate_batch(inputs.clone());
        got.into_iter().map(Result::err).collect()
    };
    let count = |ends: &[Option<_>]| ends.iter().flatten().count();
    for refusals in 0..=5 {
        let host = ends("cpu", refusals, None);
        assert_eq!(count(&host), refusals.min(5), "a refusal a document");
        assert_eq!(ends("npu", refusals, None), host, "{refusals} refusals");
    }
    for good in [0, 1, 4, 9] {
        let host = ends("cpu", 0, Some(good));
        assert!(host[0].is_some() == (good == 0) && host[4].is_some(), "{good} good runs");
        assert_eq!(ends("npu", 0, Some(good)), host, "{good} good runs");
    }
}

/// A gate that refuses its first asks with `code` and gives leave to
/// every ask after them.
struct Refusing {
    left: std::sync::Mutex<usize>,
    code: i32,
}

struct Leave;

impl turbo_analysis_embed::encoder::Admitted for Leave {}

impl turbo_analysis_embed::encoder::RunGate for Refusing {
    fn admit(&self) -> Result<Box<dyn turbo_analysis_embed::encoder::Admitted + '_>, turbo::status::Error> {
        let mut left = self.left.lock().unwrap();
        if *left == 0 {
            return Ok(Box::new(Leave));
        }
        *left -= 1;
        Err(turbo::status::Error::new(self.code, "the bulk queue is full"))
    }
}

/// A run the gate refuses with `BUSY` fails its document as refused for
/// now, a kind a server may pass on, and the document whose run is then
/// given leave is served. Any other refusal is the annotator's failure.
#[test]
fn a_run_refused_for_now_fails_its_document_as_busy() {
    let docs = [words("Alice visited Paris in May ."), words("Bob met Carol near Lake Geneva .")];
    let inputs: Vec<_> = docs.iter().map(|(d, t)| (d.require(&Key::<View>::DEFAULT).unwrap(), t, None)).collect();
    let gated = |refusals: usize, code: i32| {
        let gate = Refusing { left: refusals.into(), code };
        GlinerAnnotator::new(Arc::new(model(4, 1).with_run_gate(Arc::new(gate))), schema())
    };

    // The run of both documents is refused, then the first document's
    // own; the second document's own is given leave.
    let got = gated(2, turbo::status::BUSY).annotate_batch(inputs.clone());
    assert_eq!(got[0].as_ref().err(), Some(&turbo_analysis::Error::Busy { annotator: GlinerAnnotator::ID }));
    assert!(got[1].is_ok(), "the document after the refused one is served");

    let ended = gated(1, turbo::status::INVALID_STATE).annotate(inputs[0]).err().expect("a refused run");
    let detail = "gliner encoder bundle: no session for the run: the bulk queue is full".to_owned();
    assert_eq!(ended, turbo_analysis::Error::Annotator { annotator: GlinerAnnotator::ID, detail });
}
