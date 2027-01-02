//! Progressive single-document pipeline analysis (`AnalyzeDocumentProgressive`,
//! issue `#1218`) over a real tonic gRPC channel using first-party workspace
//! annotators (`turbo-structure`, `turbo-sentdetect`, `turbo-tokenize`,
//! `turbo-abbrev`, `turbo-stem`, `turbo-stopword`, `turbo-keywords`,
//! `turbo-chunker`).

#![cfg(feature = "full")]

mod common;

use tokio_stream::StreamExt as _;
use tonic::Code;
use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_analysis::{Document, Ix, Key, Provenance, Span, Spans, View, ViewBuilder, ViewId};
use turbo_analysis_layers::{
    Abbreviations, Boundaries, DocumentDate, Money, Numbers, Pii, Quantities, Sentences, Stems, Structure, Temporals,
    Terms, Times, Tokens,
};
use turbo_keywords::Keywords;
use turbo_kserve::api::TURBO_E_INTERNAL;
use turbo_kserve::progressive::compile_analyzer;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::document::codecs;
use turbo_stopword_layers::Stopwords;

use common::*;

const DEFAULT_STEP_IDS: &[&str] = &[
    "turbo-structure:blocks",
    "turbo-sentdetect:rules",
    "turbo-tokenize:uax29-untyped",
    "turbo-abbrev:schwartz-hearst",
    "turbo-stem:terms",
    "turbo-stem:stemmer",
    "turbo-stopword:bundled",
    "turbo-keywords:yake",
    "turbo:structure-boundaries",
    "turbo:lexical-boundaries",
];

#[tokio::test]
async fn progressive_stream_emits_strict_1_based_sequence_and_matches_analyzer_run() {
    let (server, mut client) = serve().await;
    let source_text =
        "# Heading\n\nWorld Health Organization (WHO) streams DAG branches progressively. Fast stages arrive first!";

    let req = AnalyzePipelineRequest {
        binding: None,
        doc_id: "doc-prog-1".into(),
        text: source_text.into(),
        source_bytes: Vec::new(),
        offsets: OffsetMode::Utf8 as i32,
        profile: "default".into(),
        steps: Vec::new(),
        model: String::new(),
        initial_graph: Vec::new(),
        structure_seed: None,
        pii_output: None,
        operation_key: String::new(),
        pii_redaction: None,
        open_span: None,
        relations: None,
        relation_model: String::new(),
        vocabulary: None,
        typed_result: None,
        chunk_budget: None,
        query: None,
        pipestream_document: Vec::new(),
        concepts: None,
        money_conversion: None,
        money_currency: None,
    };

    let mut stream = client.analyze_document_progressive(req).await.unwrap().into_inner();
    let mut events = Vec::new();
    while let Some(item) = stream.next().await {
        events.push(item.unwrap());
    }

    // Must have `started` (seq 1) + 10 `layers_ready` events (seq 2..=11) + `complete` (seq 12)
    // + the terminal `receipt` (seq 13).
    assert_eq!(events.len(), 13);
    for (idx, ev) in events.iter().enumerate() {
        assert_eq!(ev.sequence, (idx + 1) as u64, "strictly increasing 1-based sequence at index {idx}");
    }

    let Some(Event::Started(started)) = &events[0].event else {
        panic!("expected first event to be AnalysisStarted, got {:?}", events[0]);
    };
    assert_eq!(started.doc_id, "doc-prog-1");
    assert_eq!(started.step_ids.len(), 10);
    assert_eq!(started.views.len(), 1);

    let mut completed_steps = Vec::new();
    for ev in &events[1..events.len() - 2] {
        let Some(Event::LayersReady(batch)) = &ev.event else {
            panic!("expected LayersReady event, got {ev:?}");
        };
        assert!(!batch.layers.is_empty());
        assert!(!batch.graph.is_empty());
        completed_steps.push(batch.completed_step.as_str());
    }

    let pos_of = |step: &str| completed_steps.iter().position(|&s| s == step).unwrap();
    assert!(pos_of("turbo-sentdetect:rules") < pos_of("turbo-tokenize:uax29-untyped"));
    assert!(pos_of("turbo-sentdetect:rules") < pos_of("turbo:structure-boundaries"));
    assert!(pos_of("turbo-structure:blocks") < pos_of("turbo:structure-boundaries"));
    assert!(pos_of("turbo-tokenize:uax29-untyped") < pos_of("turbo-abbrev:schwartz-hearst"));
    assert!(pos_of("turbo-tokenize:uax29-untyped") < pos_of("turbo-stem:terms"));
    assert!(pos_of("turbo-tokenize:uax29-untyped") < pos_of("turbo-stem:stemmer"));
    assert!(pos_of("turbo-tokenize:uax29-untyped") < pos_of("turbo-stopword:bundled"));
    assert!(pos_of("turbo-stem:terms") < pos_of("turbo-keywords:yake"));
    assert!(pos_of("turbo-stem:terms") < pos_of("turbo:lexical-boundaries"));

    let Some(Event::Complete(complete)) = &events[events.len() - 2].event else {
        panic!("expected final event to be Complete");
    };
    assert_eq!(complete.source_text, source_text);
    // 10 steps write 11 layers (`AbbreviationAnnotator` writes both `Abbreviations` and its link `Edges`).
    assert_eq!(complete.layers.len(), 11);

    // Compare terminal Complete graph byte-for-byte with an independent Analyzer::run export.
    let mut ref_doc = Document::new(source_text);
    let ref_analyzer = compile_analyzer(&ref_doc, DEFAULT_STEP_IDS).unwrap();
    let _ = ref_analyzer.run(std::slice::from_mut(&mut ref_doc));
    let expected_graph_bytes = export(&ref_doc, codecs()).unwrap().to_bytes().unwrap();
    assert_eq!(complete.graph, expected_graph_bytes, "progressive Complete graph must equal Analyzer::run export");

    let graph = DocumentGraph::from_bytes(&complete.graph).unwrap();
    let doc = import(&graph, codecs()).unwrap();
    assert!(doc.get::<Structure>().is_some());
    assert!(doc.get::<Sentences>().is_some());
    assert!(doc.get::<Tokens>().is_some());
    assert!(doc.get::<Abbreviations>().is_some());
    assert!(doc.get::<Terms>().is_some());
    assert!(doc.get::<Stems>().is_some());
    assert!(doc.get::<Stopwords>().is_some());
    assert!(doc.get::<Keywords>().is_some());
    assert!(doc.get::<Boundaries>().is_some());
    assert!(doc.get_key(&Key::<Boundaries>::named("lexical")).is_some());

    server.stop().await;
}

fn build_mismatched_view_doc(text: &str) -> Document {
    let mut init_doc = Document::new(text);
    let mut vb = ViewBuilder::new(text);
    vb.keep(text.len());
    let (derived_text, align) = vb.finish();
    let src_view = init_doc.get::<View>().unwrap().clone();
    let child_key = Key::<View>::named("child");
    init_doc.add(&child_key, View::derived(&src_view, derived_text, align), Provenance::by("test:view")).unwrap();
    let child_view = init_doc.get_key(&child_key).unwrap().id();

    let mut sent_spans = Spans::<Sentences>::new(ViewId::SOURCE);
    sent_spans.push(Span::new(0, text.len() as u32));
    init_doc.add(&Key::DEFAULT, Sentences { spans: sent_spans }, Provenance::by("test:sent")).unwrap();

    let mut tok_spans = Spans::<Tokens>::new(child_view);
    tok_spans.push(Span::new(11, 16));
    tok_spans.push(Span::new(17, 21));
    init_doc
        .add(
            &Key::DEFAULT,
            Tokens { spans: tok_spans, sentence: Some(vec![Ix::new(0); 2]) },
            Provenance::by("test:tok"),
        )
        .unwrap();
    init_doc
}

#[tokio::test]
async fn progressive_stream_isolates_real_annotator_failure_and_completes_sibling_branches() {
    let (server, mut client) = serve().await;

    let text = "# Section\n\nAlpha beta gamma.";
    let mut init_doc = build_mismatched_view_doc(text);
    let initial_graph = export(&init_doc, codecs()).unwrap().to_bytes().unwrap();
    let steps = vec![
        "turbo-structure:blocks".to_string(),
        "turbo:structure-boundaries".to_string(),
        "turbo-stem:terms".to_string(),
        "turbo-keywords:yake".to_string(),
    ];

    let req = AnalyzePipelineRequest {
        binding: None,
        doc_id: "doc-branch-fail".into(),
        text: String::new(),
        source_bytes: Vec::new(),
        offsets: OffsetMode::Utf8 as i32,
        profile: String::new(),
        steps: steps.clone(),
        model: String::new(),
        initial_graph,
        structure_seed: None,
        pii_output: None,
        operation_key: String::new(),
        pii_redaction: None,
        open_span: None,
        relations: None,
        relation_model: String::new(),
        vocabulary: None,
        typed_result: None,
        chunk_budget: None,
        query: None,
        pipestream_document: Vec::new(),
        concepts: None,
        money_conversion: None,
        money_currency: None,
    };

    let mut stream = client.analyze_document_progressive(req).await.unwrap().into_inner();
    let mut events = Vec::new();
    while let Some(item) = stream.next().await {
        events.push(item.unwrap());
    }

    for (idx, ev) in events.iter().enumerate() {
        assert_eq!(ev.sequence, (idx + 1) as u64);
    }

    let mut step_failures = Vec::new();
    let mut ready_steps = Vec::new();
    for ev in &events {
        match &ev.event {
            Some(Event::StepFailed(fail)) => step_failures.push(fail.clone()),
            Some(Event::LayersReady(batch)) => ready_steps.push(batch.completed_step.clone()),
            _ => {}
        }
    }

    assert_eq!(step_failures.len(), 1);
    let fail = &step_failures[0];
    assert_eq!(fail.step_id, "turbo-stem:terms");
    assert_eq!(fail.skipped_dependents, vec!["turbo-keywords:yake".to_string()]);
    let failure_info = fail.failure.as_ref().unwrap();
    assert_eq!(failure_info.turbo_code, TURBO_E_INTERNAL);
    // The message names the step and the error kind only; the annotator's
    // own detail never reaches the wire (issue #1908).
    assert_eq!(failure_info.message, "step 'turbo-stem:terms' failed: annotator failure");
    assert!(!failure_info.message.contains("another view"), "got: {}", failure_info.message);
    let error = fail.error.as_ref().unwrap();
    assert_eq!(error.kind, LayerErrorKind::Annotator as i32);
    assert_eq!(error.turbo_code, TURBO_E_INTERNAL);

    for sibling in ["turbo-structure:blocks", "turbo:structure-boundaries"] {
        assert!(ready_steps.iter().any(|s| s == sibling), "missing sibling step {sibling}");
    }

    let Some(Event::Complete(complete)) = &events[events.len() - 2].event else {
        panic!("expected final Complete event");
    };
    let terms_info = complete.layers.iter().find(|l| l.layer == "turbo:terms").unwrap();
    assert_eq!(terms_info.status, LayerWireStatus::Failed as i32);
    let kw_info = complete.layers.iter().find(|l| l.layer == "turbo:keywords").unwrap();
    assert_eq!(kw_info.status, LayerWireStatus::Skipped as i32);
    assert_eq!(kw_info.error.as_ref().unwrap().kind, LayerErrorKind::Upstream as i32);
    let Some(Event::Receipt(receipt)) = &events[events.len() - 1].event else { panic!("no terminal receipt") };
    assert_eq!(receipt.status, ProcessingStatus::Failed as i32);

    // Compare terminal Complete graph byte-for-byte with Analyzer::run on the same failure case.
    let step_refs: Vec<&str> = steps.iter().map(String::as_str).collect();
    let ref_analyzer = compile_analyzer(&init_doc, &step_refs).unwrap();
    let _ = ref_analyzer.run(std::slice::from_mut(&mut init_doc));
    let expected_bytes = export(&init_doc, codecs()).unwrap().to_bytes().unwrap();
    assert_eq!(complete.graph, expected_bytes);

    server.stop().await;
}

#[tokio::test]
async fn progressive_stream_cancellation_and_validation_refusals() {
    let (server, mut client) = serve().await;

    let req = AnalyzePipelineRequest {
        binding: None,
        doc_id: "doc-cancel".into(),
        text: "Cancel this progressive stream right after started. Second sentence here.".into(),
        source_bytes: Vec::new(),
        offsets: OffsetMode::Utf8 as i32,
        profile: "default".into(),
        steps: Vec::new(),
        model: String::new(),
        initial_graph: Vec::new(),
        structure_seed: None,
        pii_output: None,
        operation_key: String::new(),
        pii_redaction: None,
        open_span: None,
        relations: None,
        relation_model: String::new(),
        vocabulary: None,
        typed_result: None,
        chunk_budget: None,
        query: None,
        pipestream_document: Vec::new(),
        concepts: None,
        money_conversion: None,
        money_currency: None,
    };
    let mut stream = client.analyze_document_progressive(req).await.unwrap().into_inner();
    let first = stream.next().await.unwrap().unwrap();
    assert_eq!(first.sequence, 1);
    assert!(matches!(first.event, Some(Event::Started(_))));
    drop(stream);

    // Unknown step is refused with INVALID_ARGUMENT.
    let bad_step_req = AnalyzePipelineRequest {
        binding: None,
        doc_id: "doc-bad".into(),
        text: "Hello.".into(),
        source_bytes: Vec::new(),
        offsets: OffsetMode::Utf8 as i32,
        profile: String::new(),
        steps: vec!["turbo:nonexistent".into()],
        model: String::new(),
        initial_graph: Vec::new(),
        structure_seed: None,
        pii_output: None,
        operation_key: String::new(),
        pii_redaction: None,
        open_span: None,
        relations: None,
        relation_model: String::new(),
        vocabulary: None,
        typed_result: None,
        chunk_budget: None,
        query: None,
        pipestream_document: Vec::new(),
        concepts: None,
        money_conversion: None,
        money_currency: None,
    };
    let err = client.analyze_document_progressive(bad_step_req).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(err.message().contains("unknown pipeline step"));

    // A model that is not served is not found, also where the profile reads none.
    let bad_model_req = AnalyzePipelineRequest {
        binding: None,
        doc_id: "doc-bad-model".into(),
        text: "Hello.".into(),
        source_bytes: Vec::new(),
        offsets: OffsetMode::Utf8 as i32,
        profile: "minimal".into(),
        steps: Vec::new(),
        model: "unknown-bundle".into(),
        initial_graph: Vec::new(),
        structure_seed: None,
        pii_output: None,
        operation_key: String::new(),
        pii_redaction: None,
        open_span: None,
        relations: None,
        relation_model: String::new(),
        vocabulary: None,
        typed_result: None,
        chunk_budget: None,
        query: None,
        pipestream_document: Vec::new(),
        concepts: None,
        money_conversion: None,
        money_currency: None,
    };
    let err = client.analyze_document_progressive(bad_model_req).await.unwrap_err();
    assert_eq!(err.code(), Code::NotFound);
    assert!(err.message().contains("no model unknown-bundle is served here"), "{}", err.message());

    server.stop().await;
}

#[test]
fn block5_opt_in_steps_write_pii_masked_and_numeric_layers() {
    let text = "Email alice@example.com about $12.50 for 3 kg on 2026-01-15.";
    let mut doc = Document::new(text.to_string());
    let analyzer = compile_analyzer(
        &doc,
        &[
            "turbo-pii:pii",
            "turbo-pii:masked",
            "turbo-numeric:numbers",
            "turbo-numeric:money",
            "turbo-numeric:quantities",
            "turbo-numeric:temporal",
            "turbo-numeric:document-date",
        ],
    )
    .unwrap();
    let status = analyzer.run(std::slice::from_mut(&mut doc));
    assert!(status[0].is_ok(), "{:?}", status[0]);

    assert!(!doc.get::<Pii>().unwrap().spans.is_empty());
    let masked = doc.get_key(&Key::<View>::named("masked")).unwrap();
    assert!(!masked.text().contains("alice@example.com"), "masked view leaked the email: {}", masked.text());
    assert!(masked.text().contains('*'));
    assert_eq!(masked.text().len(), text.len());
    assert!(!doc.get::<Numbers>().unwrap().spans.is_empty());
    assert!(!doc.get::<Money>().unwrap().spans.is_empty());
    assert!(!doc.get::<Quantities>().unwrap().spans.is_empty());
    assert!(!doc.get::<Temporals>().unwrap().spans.is_empty());
    assert!(doc.get::<DocumentDate>().unwrap().date.is_some());
}

#[test]
fn sat_step_is_recognized_and_refused_without_a_model() {
    let doc = Document::new("One. Two.".to_string());
    let err = match compile_analyzer(&doc, &["turbo-sat:sat"]) {
        Ok(_) => panic!("SaT step unexpectedly compiled without a loaded bundle"),
        Err(e) => e,
    };
    assert_eq!(err.code, turbo_kserve::api::TURBO_E_INVALID_ARGUMENT);
    assert!(err.message.contains("turbo-sat:sat on a model and names none"), "{}", err.message);
}

#[test]
fn default_steps_do_not_include_block5_opt_in_steps() {
    assert!(
        !DEFAULT_STEP_IDS.iter().any(|step| step.contains("sat") || step.contains("pii") || step.contains("numeric"))
    );
}

/// Both planning and running the pipeline use spawn_blocking. With a
/// single worker the second request cannot complete while the dropped
/// stream's analysis is still running (#5122).
#[test]
fn a_dropped_time_request_releases_the_worker_for_the_next_document() {
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().max_blocking_threads(1).build().unwrap();
    runtime.block_on(async {
        let (server, mut client) = serve().await;
        let request = |text: String| AnalyzePipelineRequest {
            doc_id: "time".into(),
            text,
            offsets: OffsetMode::Utf8 as i32,
            steps: vec!["turbo-grammar:times".into()],
            ..Default::default()
        };
        let mut stream = client.analyze_document_progressive(request("-".repeat(512))).await.unwrap().into_inner();
        assert!(matches!(stream.message().await.unwrap().unwrap().event, Some(Event::Started(_))));
        drop(stream);
        let next = async {
            let mut stream =
                client.analyze_document_progressive(request("9am to 11am".into())).await.unwrap().into_inner();
            while let Some(event) = stream.message().await.unwrap() {
                if let Some(Event::Complete(done)) = event.event {
                    let graph = DocumentGraph::from_bytes(&done.graph).unwrap();
                    let doc = import(&graph, codecs()).unwrap();
                    assert_eq!(doc.get::<Times>().unwrap().spans.len(), 1);
                    return;
                }
            }
            panic!("the next time request did not complete");
        };
        tokio::time::timeout(std::time::Duration::from_secs(5), next).await.expect("time worker still busy");
        server.stop().await;
    });
}
