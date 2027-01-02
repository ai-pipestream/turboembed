//! Shared helpers for `AnalyzeDocumentProgressive` deterministic rule-entity
//! and multi-producer consensus integration tests.

#![allow(dead_code)]

use std::path::Path;

use tokio_stream::StreamExt as _;
use tonic::transport::Channel;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis::{Document, Ix};
use turbo_analysis_layers::Entities;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::typed_annotation::Value as TypedValue;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::document::codecs;
use turbo_kserve::{Serve, Server};

use crate::progressive_rule_entities::common;

pub type Client = AnalysisServiceClient<Channel>;

pub fn model_cfg(bundle: &Path, name: &str) -> ModelConfig {
    ModelConfig {
        bundle: bundle.to_str().unwrap().into(),
        name: Some(name.into()),
        device: Device::Index(common::cpu()),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    }
}

pub async fn serve_with(models: Vec<ModelConfig>) -> (Server, Client) {
    let server = Server::start("127.0.0.1:0".parse().unwrap(), models, MAX, Serve { admin: true, ..Serve::default() })
        .await
        .unwrap();
    server.load().await.unwrap();
    let client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr()))
        .await
        .unwrap()
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);
    (server, client)
}

pub fn pipeline_req(doc_id: &str, text: &str, steps: &[&str]) -> AnalyzePipelineRequest {
    AnalyzePipelineRequest {
        doc_id: doc_id.into(),
        text: text.into(),
        steps: steps.iter().map(|&s| s.to_owned()).collect(),
        ..Default::default()
    }
}

/// Drains `AnalyzeDocumentProgressive`, verifying that every intermediate
/// `AnalysisLayerBatch` with graph bytes imports cleanly through `codecs()`.
pub async fn run_progressive(client: &mut Client, req: AnalyzePipelineRequest) -> (Vec<String>, DocumentGraphResponse) {
    let mut stream = client.analyze_document_progressive(req).await.unwrap().into_inner();
    let mut completed_steps = Vec::new();
    let mut complete = None;
    let mut saw_receipt = false;
    while let Some(ev) = stream.next().await {
        match ev.unwrap().event.expect("progressive event variant") {
            Event::Started(started) => assert!(!started.step_ids.is_empty()),
            Event::LayersReady(batch) => {
                completed_steps.push(batch.completed_step);
                if !batch.graph.is_empty() {
                    let g = DocumentGraph::from_bytes(&batch.graph).unwrap();
                    import(&g, codecs()).unwrap();
                }
            }
            Event::StepFailed(fail) => panic!("unexpected step failure: {fail:?}"),
            Event::Complete(done) => complete = Some(done),
            Event::Receipt(_) => saw_receipt = true,
        }
    }
    assert!(saw_receipt, "expected ProcessingReceipt after DocumentGraphResponse");
    (completed_steps, complete.expect("expected Complete event"))
}

pub fn import_doc(graph_bytes: &[u8]) -> Document {
    import(&DocumentGraph::from_bytes(graph_bytes).unwrap(), codecs()).unwrap()
}

pub fn entity_rows<'a>(text: &'a str, entities: &'a Entities) -> Vec<(&'a str, &'a str, f64)> {
    (0..entities.spans.len())
        .map(|i| {
            let s = entities.spans.get(Ix::new(i as u32));
            let slice = text.get(s.start as usize..s.end as usize).expect("entity span on UTF-8 char boundaries");
            (slice, entities.kinds.label(entities.kind[i]), entities.score[i])
        })
        .collect()
}

/// Converts a UTF-8 byte `(start, end)` span in `text` into the requested
/// [`OffsetMode`] directly from the text's characters and UTF-16 encoding.
pub fn expected_span_in_mode(text: &str, byte_start: u32, byte_end: u32, mode: OffsetMode) -> (u32, u32) {
    let prefix = &text[..byte_start as usize];
    let full = &text[..byte_end as usize];
    match mode {
        OffsetMode::Utf8 => (byte_start, byte_end),
        OffsetMode::Utf16 => (prefix.encode_utf16().count() as u32, full.encode_utf16().count() as u32),
        OffsetMode::CodePoint => (prefix.chars().count() as u32, full.chars().count() as u32),
    }
}

/// Verifies `RoundTripDocumentGraph`, `InspectDocumentGraph`,
/// `RoundTripTypedDocument`, `ProjectSearchDocument`,
/// `RoundTripSearchProjection`, and `FormatDocument` across UTF-8, UTF-16, and
/// Unicode code-point offset modes for `graph_bytes`.
pub async fn verify_all_graph_rpcs(
    client: &mut Client,
    doc_id: &str,
    text: &str,
    graph_bytes: &[u8],
    expected_byte_entities: &[(u32, u32, &str)],
) {
    let rt = client
        .round_trip_document_graph(DocumentGraphRequest { graph: graph_bytes.to_vec().into(), pii_output: None })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(rt.graph.as_ref(), graph_bytes, "RoundTripDocumentGraph must preserve exact graph bytes");
    for layer in &rt.layers {
        assert_eq!(layer.status, LayerWireStatus::Ok as i32, "layer {}@{} failed", layer.layer, layer.instance);
    }

    for mode in [OffsetMode::Utf8, OffsetMode::Utf16, OffsetMode::CodePoint] {
        let typed = client
            .inspect_document_graph(InspectDocumentGraphRequest {
                doc_id: doc_id.into(),
                graph: graph_bytes.to_vec(),
                view: 0,
                offsets: mode as i32,
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let rt_typed = client.round_trip_typed_document(typed.clone()).await.unwrap().into_inner();
        assert_eq!(rt_typed, typed, "RoundTripTypedDocument mismatch in {mode:?}");

        let default_entities = typed
            .layers
            .iter()
            .find(|l| l.id == "turbo:entities" && l.instance.is_empty())
            .expect("default turbo:entities layer in TypedDocumentResult");
        let got_typed: Vec<(u32, u32, &str)> = default_entities
            .annotations
            .iter()
            .map(|ann| {
                assert_eq!(ann.spans.len(), 1);
                let Some(TypedValue::Entity(ent)) = &ann.value else { panic!("expected EntityAnnotation") };
                (ann.spans[0].start, ann.spans[0].end, ent.kind.as_str())
            })
            .collect();
        let want_mode: Vec<(u32, u32, &str)> = expected_byte_entities
            .iter()
            .map(|&(s, e, kind)| {
                let (ms, me) = expected_span_in_mode(text, s, e, mode);
                (ms, me, kind)
            })
            .collect();
        assert_eq!(got_typed, want_mode, "InspectDocumentGraph spans mismatch in {mode:?}");

        let search = client
            .project_search_document(ProjectSearchDocumentRequest {
                doc_id: doc_id.into(),
                graph: graph_bytes.to_vec(),
                view: 0,
                offsets: mode as i32,
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let rt_search = client.round_trip_search_projection(search.clone()).await.unwrap().into_inner();
        assert_eq!(rt_search, search, "RoundTripSearchProjection mismatch in {mode:?}");
        let pol = search.entities.as_ref().expect("SearchEntityPolarities");
        let all_search: Vec<(u32, u32, &str)> = pol
            .affirmed
            .iter()
            .chain(&pol.negated)
            .chain(&pol.uncertain)
            .map(|e| (e.span_start, e.span_end, e.entity_kind.as_str()))
            .collect();
        for want in &want_mode {
            assert!(
                all_search.contains(want),
                "ProjectSearchDocument missing {want:?} in {mode:?}: got {all_search:?}"
            );
        }

        for format_id in ["brat", "jsonld", "markdown", "tsv"] {
            let formatted = client
                .format_document(FormatDocumentRequest {
                    graph: graph_bytes.to_vec(),
                    format_id: format_id.into(),
                    doc_id: doc_id.into(),
                    offsets: mode as i32,
                    pii_output: None,
                })
                .await
                .unwrap()
                .into_inner();
            assert!(!formatted.content.is_empty(), "FormatDocument({format_id}, {mode:?}) returned empty output");
        }
    }
}
