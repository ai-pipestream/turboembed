//! Every progressive snapshot remains a transportable graph when a real
//! annotator fails before another required producer finishes. No test
//! annotators, fault hooks, sleeps or elapsed-time assertions are used.

#![cfg(feature = "full")]

use std::sync::atomic::AtomicBool;

use tokio_stream::StreamExt;
use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_analysis::{Analyzer, Bound, Document, Error, Key, Provenance, Status, ViewId};
use turbo_analysis_layers::{LayoutBoxes, Sentences, Terms};
use turbo_keywords::Keywords;
use turbo_kserve::api::TURBO_E_INTERNAL;
use turbo_kserve::progressive::compile_analyzer;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::{AnalyzePipelineRequest, LayerWireStatus};
use turbo_kserve::results::document::codecs;
use turbo_kserve::{Serve, Server};
use turbo_normalize::{NormalizeStep, UnicodeForm};
use turbo_sentdetect::NewlineDetector;
use turbo_tokenize::uax29::UntypedWordTokenizer;

const STEPS: &[&str] = &["turbo-sentdetect:rules", "turbo-stem:terms", "turbo-keywords:yake", "turbo-structure:blocks"];

fn seed() -> Document {
    let text = "# Heading\n\n".to_owned() + &"Café grew. ".repeat(4096);
    let a = Analyzer::builder()
        .step(Bound::new(NormalizeStep::new(UnicodeForm::nfc())).write(0, "nfc"))
        .step(Bound::new(NewlineDetector::new()).read(0, "nfc").write(0, "nfc"))
        .step(Bound::new(UntypedWordTokenizer::default()).read(0, "nfc").read(1, "nfc"))
        .build()
        .unwrap();
    let mut d = Document::new(text);
    assert_eq!(a.run(std::slice::from_mut(&mut d)), [Ok(())]);
    assert!(d.get::<Sentences>().is_none());
    assert!(d.get_key(&Key::<Sentences>::named("nfc")).is_some());
    import(&export(&d, codecs()).unwrap(), codecs()).unwrap()
}

fn graph(d: &Document) -> Vec<u8> {
    export(d, codecs()).unwrap().to_bytes().unwrap()
}

/// The step series of a metrics page, as the page writes them.
fn step_series(metrics: &str) -> Vec<&str> {
    metrics.lines().filter_map(|l| l.strip_prefix("turbo_kserve_steps_total")).collect()
}

fn series(step: &str, outcome: &str, code: &str) -> String {
    format!("{{step=\"{step}\",outcome=\"{outcome}\",turbo_code=\"{code}\"}} 1")
}

fn check_snapshot(bytes: &[u8]) -> Result<(), String> {
    let g = DocumentGraph::from_bytes(bytes).map_err(|e| e.to_string())?;
    let restored = import(&g, codecs()).map_err(|e| e.to_string())?;
    assert_eq!(graph(&restored), bytes);
    Ok(())
}

#[test]
fn scheduler_failure_cascade_keeps_every_snapshot_importable() {
    let initial = seed();
    let a = compile_analyzer(&initial, STEPS).unwrap();
    let mut expected = initial.clone();
    assert!(a.run(std::slice::from_mut(&mut expected))[0].is_err());
    let mut actual = initial;
    let mut invalid = Vec::new();
    let mut reported_skip = false;
    let status = a.run_progressive(std::slice::from_mut(&mut actual), &AtomicBool::new(false), |e| {
        if e.timing.step_id == "turbo-stem:terms" {
            assert!(e.failure.is_some());
            reported_skip = e.skipped_dependents.contains(&"turbo-keywords:yake");
        }
        if let Err(error) = check_snapshot(&graph(&e.docs[0])) {
            invalid.push((e.timing.step_id, error));
        }
    });
    assert!(status[0].is_err());
    assert!(reported_skip, "the failure must still advertise its skipped dependent");
    assert!(matches!(actual.status(Key::<Terms>::DEFAULT.id()), Some(Status::Failed(_))));
    assert!(matches!(actual.status(Key::<Keywords>::DEFAULT.id()), Some(Status::Skipped(_))));
    assert_eq!(graph(&actual), graph(&expected));
    assert!(invalid.is_empty(), "scheduler snapshots cannot cross the graph transport: {invalid:?}");
}

#[tokio::test]
async fn rpc_failure_cascade_keeps_every_layer_batch_importable() {
    let initial = seed();
    let mut expected = initial.clone();
    let a = compile_analyzer(&initial, STEPS).unwrap();
    assert!(a.run(std::slice::from_mut(&mut expected))[0].is_err());
    let server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![],
        8 * 1024 * 1024,
        Serve { admin: true, ..Default::default() },
    )
    .await
    .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr())).await.unwrap();
    let request = AnalyzePipelineRequest {
        initial_graph: graph(&initial),
        steps: STEPS.iter().map(|s| (*s).to_owned()).collect(),
        ..Default::default()
    };
    let mut stream = client.analyze_document_progressive(request).await.unwrap().into_inner();
    let mut sequence = 0;
    let mut invalid = Vec::new();
    let mut reported_skip = false;
    let mut failed_with = None;
    let mut complete = None;
    while let Some(event) = stream.next().await {
        let event = event.unwrap();
        sequence += 1;
        assert_eq!(event.sequence, sequence);
        match event.event.unwrap() {
            Event::Started(_) => assert_eq!(sequence, 1),
            Event::StepFailed(f) => {
                assert_eq!(f.step_id, "turbo-stem:terms");
                reported_skip = f.skipped_dependents.iter().any(|s| s == "turbo-keywords:yake");
                failed_with = f.failure.map(|failure| failure.turbo_code);
            }
            Event::LayersReady(batch) => {
                if let Err(error) = check_snapshot(&batch.graph) {
                    invalid.push((batch.completed_step, error));
                }
            }
            Event::Complete(c) => {
                assert!(
                    c.layers.iter().any(|l| l.layer == "turbo:keywords" && l.status == LayerWireStatus::Skipped as i32)
                );
                complete = Some(c);
            }
            Event::Receipt(_) => {}
        }
    }
    let metrics = server.metrics();
    server.stop().await;
    assert!(reported_skip);
    // Each step is counted once (#2517 F11): the deferred skip, which
    // stores its skipped outputs after the failure names it, is not
    // counted again, and never as ok. It carries the status of the
    // failure it depends on, the one the failure's own event gave.
    assert_eq!(failed_with, Some(TURBO_E_INTERNAL));
    let want = [
        series("turbo-keywords:yake", "skipped", "TURBO_E_INTERNAL"),
        series("turbo-sentdetect:rules", "ok", "TURBO_OK"),
        series("turbo-stem:terms", "failed", "TURBO_E_INTERNAL"),
        series("turbo-structure:blocks", "ok", "TURBO_OK"),
    ];
    assert_eq!(step_series(&metrics), want);
    let complete = complete.expect("a failed branch still yields a terminal graph");
    check_snapshot(&complete.graph).unwrap();
    assert_eq!(complete.graph, graph(&expected));
    assert!(invalid.is_empty(), "RPC layer batches cannot cross the graph transport: {invalid:?}");
}

/// The projector writes a fresh layout on the normalized view. A skipped
/// source layout makes it skip the projection without a failed step.
#[tokio::test]
async fn skipped_source_layout_counts_the_projector_as_skipped_without_a_failure() {
    const STEPS: [&str; 2] = ["turbo:normalize:unicode-form", "turbo-structure:project-layout"];
    let source = Key::<LayoutBoxes>::DEFAULT.id();
    let projected = Key::<LayoutBoxes>::named("normalized").id();
    let mut initial = Document::new("Layout fixture");
    initial.skip(source, "layout unavailable".into(), Provenance::by("test:layout")).unwrap();
    assert!(!initial.has(projected));
    let mut expected = initial.clone();
    let analyzer = compile_analyzer(&initial, &STEPS).unwrap();
    assert_eq!(analyzer.run(std::slice::from_mut(&mut expected)), [Ok(())]);
    assert!(matches!(expected.status(projected), Some(Status::Skipped(why)) if why.contains("layout unavailable")));
    let server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![],
        8 * 1024 * 1024,
        Serve { admin: true, ..Default::default() },
    )
    .await
    .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr())).await.unwrap();
    let request = AnalyzePipelineRequest {
        initial_graph: graph(&initial),
        steps: STEPS.iter().map(|s| (*s).to_owned()).collect(),
        ..Default::default()
    };
    let mut stream = client.analyze_document_progressive(request).await.unwrap().into_inner();
    let mut complete = None;
    while let Some(event) = stream.next().await {
        match event.unwrap().event.unwrap() {
            Event::StepFailed(f) => panic!("no step fails here: {f:?}"),
            Event::Complete(c) => complete = Some(c),
            Event::Started(_) | Event::LayersReady(_) | Event::Receipt(_) => {}
        }
    }
    let metrics = server.metrics();
    server.stop().await;
    let complete = complete.expect("a complete graph");
    assert_eq!(complete.graph, graph(&expected));
    let want = [series(STEPS[1], "skipped", "TURBO_OK"), series(STEPS[0], "ok", "TURBO_OK")];
    assert_eq!(step_series(&metrics), want);
}

/// The keywords arrive with the document, and their step is put off
/// when the stemmer fails before the sentences are made. Its own skip,
/// stored later, is refused. The step is still reported once, as the
/// stemmer's skipped dependent: never as a failed step or as one that
/// ran, and never counted again, whatever state the layer that refused
/// the skip came in.
#[tokio::test]
async fn a_dependent_put_off_and_then_refused_is_reported_once() {
    let (keywords, by) = (Key::<Keywords>::DEFAULT, || Provenance::by("test:keywords"));
    let mut skipped = seed();
    skipped.skip(keywords.id(), "upstream declined".into(), by()).unwrap();
    put_off_and_refused(skipped).await;
    let mut failed = seed();
    let error = Error::Annotator { annotator: "test:keywords", detail: "upstream failed".into() };
    failed.fail(keywords.id(), error, by()).unwrap();
    put_off_and_refused(failed).await;
    let mut complete = seed();
    complete.add(&keywords, Keywords::new(ViewId::SOURCE), by()).unwrap();
    put_off_and_refused(complete).await;
}

/// Runs the steps over `initial`, which has its keywords already.
async fn put_off_and_refused(initial: Document) {
    let came = initial.status(Key::<Keywords>::DEFAULT.id()).cloned();
    let server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![],
        8 * 1024 * 1024,
        Serve { admin: true, ..Default::default() },
    )
    .await
    .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr())).await.unwrap();
    let request = AnalyzePipelineRequest {
        initial_graph: graph(&initial),
        steps: STEPS.iter().map(|s| (*s).to_owned()).collect(),
        ..Default::default()
    };
    let mut stream = client.analyze_document_progressive(request).await.unwrap().into_inner();
    let (mut failed, mut ready, mut executed, mut left) = (Vec::new(), Vec::new(), None, None);
    while let Some(event) = stream.next().await {
        match event.unwrap().event.unwrap() {
            Event::StepFailed(f) => failed.push((f.step_id, f.skipped_dependents)),
            Event::LayersReady(batch) => ready.push(batch.completed_step),
            Event::Receipt(receipt) => executed = Some(receipt.executed_steps),
            Event::Complete(c) => left = c.layers.iter().find(|l| l.layer == "turbo:keywords").map(|l| l.status),
            Event::Started(_) => {}
        }
    }
    let metrics = server.metrics();
    server.stop().await;
    assert_eq!(failed, [("turbo-stem:terms".to_owned(), vec!["turbo-keywords:yake".to_owned()])], "{came:?}");
    // The step ran on no document: no batch is its own, the receipt does
    // not list it as run, and the layer is left as it came.
    let ran = [ready, executed.expect("a receipt")].concat();
    assert!(!ran.is_empty() && ran.iter().all(|step| step != "turbo-keywords:yake"), "{came:?}: {ran:?}");
    let as_it_came = match &came {
        Some(Status::Skipped(_)) => LayerWireStatus::Skipped,
        Some(Status::Failed(_)) => LayerWireStatus::Failed,
        _ => LayerWireStatus::Ok,
    };
    assert_eq!(left, Some(as_it_came as i32), "{came:?}");
    let counted: Vec<&str> = metrics
        .lines()
        .filter(|l| l.starts_with("turbo_kserve_steps_total") && l.contains("turbo-keywords:yake"))
        .collect();
    assert!(matches!(counted[..], [once] if once.contains("outcome=\"skipped\"")), "{came:?}: {counted:?}");
}
