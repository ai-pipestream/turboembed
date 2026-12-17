//! Server-streaming Connect calls through the demo: each server message in
//! its envelope as the server sent it, then the end-of-stream envelope
//! with the call's status and the server's turbo-code and turbo-field.

mod common;

use std::collections::HashMap;
use std::time::Duration;

use common::*;
use turbo_kserve::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::{
    AnalyzePipelineRequest, AnalyzeProgressiveEvent, LoadBundleRequest, OpenRelationLabel, OpenRelationSchema,
    OpenSpanSchema,
};
use turbo_kserve::proto::search::turbo_search_service_client::TurboSearchServiceClient;
use turbo_kserve::proto::search::*;
use turbo_kserve::proto::vocabulary::{DownloadVocabularyRequest, VocabularyArtifactChunk};
use turbo_kserve::{Serve, Server};

const NAME: &str = "tiny-bert-bundle";

#[tokio::test]
async fn analyze_document_progressive_streams_the_servers_events() {
    let s = server(&[NAME], Serve::default()).await;
    let d = demo(&s, &[]).await;
    let req = AnalyzePipelineRequest {
        doc_id: "doc".into(),
        text: "# Report\n\nOur team in Paris evaluated retrieval. They published benchmarks.\n".into(),
        profile: "minimal-v1".into(),
        ..Default::default()
    };
    let path = "/turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive";
    let (got, end) = stream(&d, path, &req).await.frames::<AnalyzeProgressiveEvent>().await;
    assert_eq!(end, "{}");
    let mut grpc = AnalysisServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap();
    let mut want = Vec::new();
    let mut st = grpc.analyze_document_progressive(req).await.unwrap().into_inner();
    while let Some(e) = st.message().await.unwrap() {
        want.push(e);
    }
    assert!(got.len() >= 2);
    assert_eq!(got.len(), want.len());
    assert!(matches!(got[0].event, Some(Event::Started(_))));
    // Complete, then the terminal receipt of each attempt (issue #1908).
    let (Some(Event::Complete(g)), Some(Event::Complete(w))) = (&got[got.len() - 2].event, &want[want.len() - 2].event)
    else {
        panic!("no Complete event")
    };
    assert_eq!(g.graph, w.graph);
    let (Some(Event::Receipt(gr)), Some(Event::Receipt(wr))) =
        (&got.last().unwrap().event, &want.last().unwrap().event)
    else {
        panic!("no terminal receipt")
    };
    assert_eq!(gr.result, wr.result);
    assert_ne!(gr.attempt_id, wr.attempt_id);

    // The server's refusal of the stream: a profile with no model to run.
    let req = AnalyzePipelineRequest { profile: "no-such-profile".into(), ..req_text() };
    let (msgs, end) = stream(&d, path, &req).await.frames::<AnalyzeProgressiveEvent>().await;
    assert!(msgs.is_empty());
    assert!(end.starts_with(r#"{"error":{"code":""#), "{end}");
}

fn req_text() -> AnalyzePipelineRequest {
    AnalyzePipelineRequest { doc_id: "d".into(), text: "Hello world.".into(), ..Default::default() }
}

fn vec16(axis: usize) -> Vec<f32> {
    let mut v = vec![0.1f32; 16];
    v[axis % 16] = 1.0;
    v
}

#[tokio::test]
async fn watch_collection_streams_events_as_documents_are_indexed() {
    let s = server(&[NAME], Serve { admin: true, ..Serve::default() }).await;
    let d = demo(&s, &[]).await;
    let mut c = TurboSearchServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap();
    let col = SetCollectionRequest {
        collection_name: "corpus".into(),
        baseline_terms: vec!["neural".into()],
        oov_alert_threshold: 0.1,
    };
    c.set_collection(col).await.unwrap();
    let spec = IndexSpec {
        index_name: "idx".into(),
        space: Some(SpaceSpec {
            model: Some(ModelIdentity {
                id: "turbo/test-axis-16".into(),
                revision: "v1".into(),
                sha256: "0".repeat(64),
            }),
            dim: 16,
            normalization: NormalizationMode::None as i32,
        }),
        metric: DistanceMetric::Cosine as i32,
        storage: VectorStorageKind::FlatF32 as i32,
        collection_name: "corpus".into(),
        chunk_budget_tokens: 32,
        ..Default::default()
    };
    c.create_index(CreateIndexRequest { spec: Some(spec), load_from_path: String::new() }).await.unwrap();

    let path = "/turbo.search.v1.TurboSearchService/WatchCollection";
    let mut watch =
        stream(&d, path, &WatchCollectionRequest { collection_name: "corpus".into(), min_oov_ratio: 0.0 }).await;
    // The watch is open at the server before the document goes in.
    tokio::time::sleep(Duration::from_millis(200)).await;
    let text = "Sparse retrieval pipeline in Berlin.";
    let doc = IndexDocumentRequest {
        index_name: "idx".into(),
        doc_id: "doc-1".into(),
        text: text.into(),
        chunks: vec![ChunkInput {
            chunk_id: "doc-1#0".into(),
            level_kind: "sentence".into(),
            span_end: text.len() as u32,
            dense_vector: vec16(0),
            sparse_terms: vec![SparseEntryProto {
                term_id: 7,
                term_text: "berlin".into(),
                weight: 1.0,
                ..Default::default()
            }],
            attributes: HashMap::new(),
            ..Default::default()
        }],
        ..Default::default()
    };
    c.index_documents(futures_util::stream::iter([doc])).await.unwrap();
    let (flags, payload) = tokio::time::timeout(Duration::from_secs(5), watch.frame()).await.unwrap().unwrap();
    assert_eq!(flags, 0);
    let ev = <CollectionEvent as prost::Message>::decode(payload.as_slice()).unwrap();
    assert_eq!((ev.collection_name.as_str(), ev.source_index.as_str()), ("corpus", "idx"));

    // The server's refusal of a watch, with its turbo metadata.
    let (msgs, end) = stream(&d, path, &WatchCollectionRequest::default()).await.frames::<CollectionEvent>().await;
    assert!(msgs.is_empty());
    assert!(end.starts_with(r#"{"error":{"code":"invalid_argument","message":"#), "{end}");
    assert!(end.contains(r#""metadata":{"turbo-code":["256"],"turbo-field":["#), "{end}");
}

#[tokio::test]
async fn download_vocabulary_refusal_ends_the_stream_with_the_servers_metadata() {
    let d = scratch("vocab");
    let s = server(&[NAME], Serve { vocabulary: Some(d.join("vocabulary")), ..Serve::default() }).await;
    let demo = demo(&s, &[]).await;
    let path = "/turbo.vocabulary.v1.TurboVocabularyService/DownloadVocabulary";
    let req = DownloadVocabularyRequest { artifact_id: "vocab-none".into() };
    let (msgs, end) = stream(&demo, path, &req).await.frames::<VocabularyArtifactChunk>().await;
    assert!(msgs.is_empty());
    assert!(end.starts_with(r#"{"error":{"code":""#) && end.contains(r#""metadata":{"turbo-code":[""#), "{end}");
}

#[tokio::test]
#[ignore = "requires GLINER_PACKAGE and GLINER2_PACKAGE release candidates"]
async fn document_graph_matches_between_connect_and_grpc() {
    let entity_package = turbo_pins::require(std::env::var("GLINER_PACKAGE").expect("GLINER_PACKAGE"));
    let relation_package = turbo_pins::require(std::env::var("GLINER2_PACKAGE").expect("GLINER2_PACKAGE"));
    let s = Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), MAX, Serve { admin: true, ..Serve::default() })
        .await
        .unwrap();
    let d = demo(&s, &[]).await;
    let mut grpc = AnalysisServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap();
    for (name, package) in [("gliner", entity_package), ("relations", relation_package)] {
        grpc.load_bundle(LoadBundleRequest {
            name: name.into(),
            bundle: package.to_string_lossy().into_owned(),
            device: 0,
            sessions: 1,
            precision: 0,
            max_batch: 0,
            max_seq: 0,
            select_device: true,
            device_name: None,
            user: String::new(),
            vocabulary: None,
            accept_licences: Vec::new(),
        })
        .await
        .unwrap();
    }
    let req = AnalyzePipelineRequest {
        doc_id: "document-graph-connect".into(),
        text: "Steve Jobs founded Apple in Cupertino. Tim Cook works for Apple.".into(),
        model: "gliner".into(),
        relation_model: "relations".into(),
        steps: vec![
            "turbo-sentdetect:rules".into(),
            "turbo-tokenize:uax29-untyped".into(),
            "turbo:gliner".into(),
            "turbo:zero-shot-relations".into(),
        ],
        open_span: Some(OpenSpanSchema {
            labels: vec!["person".into(), "organization".into(), "location".into()],
            threshold: Some(0.8),
            nested: false,
            token_windows: false,
            verify_english_mentions: false,
            prompts: Vec::new(),
            ensemble: None,
        }),
        relations: Some(OpenRelationSchema {
            labels: vec![
                OpenRelationLabel {
                    name: "founded".into(),
                    threshold: None,
                    symmetric: false,
                    domain: vec!["person".into()],
                    range: vec!["organization".into()],
                },
                OpenRelationLabel {
                    name: "works for".into(),
                    threshold: None,
                    symmetric: false,
                    domain: vec!["person".into()],
                    range: vec!["organization".into()],
                },
                OpenRelationLabel {
                    name: "located in".into(),
                    threshold: None,
                    symmetric: false,
                    domain: vec!["organization".into()],
                    range: vec!["location".into()],
                },
            ],
            threshold: Some(0.5),
            within_sentence: true,
        }),
        ..Default::default()
    };
    let path = "/turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive";
    let (got, end) = stream(&d, path, &req).await.frames::<AnalyzeProgressiveEvent>().await;
    assert_eq!(end, "{}");
    let mut want = Vec::new();
    let mut direct = grpc.analyze_document_progressive(req).await.unwrap().into_inner();
    while let Some(event) = direct.message().await.unwrap() {
        want.push(event);
    }
    assert_eq!(got.len(), want.len());
    let (Some(Event::Complete(connect)), Some(Event::Complete(direct))) =
        (&got[got.len() - 2].event, &want[want.len() - 2].event)
    else {
        panic!("no Complete event")
    };
    assert_eq!(connect.graph, direct.graph);
    assert!(connect.layers.iter().any(|l| l.layer == "turbo:entities"));
    assert!(connect.layers.iter().any(|l| l.layer == "turbo:gliner-decisions"));
    assert!(connect.layers.iter().any(|l| l.layer == "turbo:relations"));
    assert!(connect.layers.iter().any(|l| l.layer.starts_with("turbo:edges")));
    s.stop().await;
}
