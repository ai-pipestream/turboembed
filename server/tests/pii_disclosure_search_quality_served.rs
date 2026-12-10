//! The measured per-view quality summaries (#2416, #2427) over the served
//! `ProjectSearchDocument` RPC and on `TurboSinkService` items: both give
//! the answer the request handler gives, hold the original back the same
//! way, and survive the generated client and the wire unchanged.

#![cfg(feature = "full")]

mod common;
#[path = "search_quality/fixture.rs"]
mod fixture;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::tiny;
use fixture::*;
use prost::Message;
use turbo_analysis::Document;
use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::{OffsetMode, SearchDocumentProjection};
use turbo_kserve::proto::sink::DocumentSinkItem;
use turbo_kserve::results::disclosure::Disclosure;
use turbo_kserve::results::document::codecs;
use turbo_kserve::results::search_projection::measure::REWRITTEN as REWRITTEN_NAME;
use turbo_kserve::sink::{SinkConfig, SinkReceiver, SinkSearch, SinkTyped};
use turbo_kserve::{Serve, Server};

fn model() -> ModelConfig {
    ModelConfig {
        bundle: tiny().to_str().unwrap().into(),
        name: None,
        device: Device::Index(common::cpu()),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    }
}

async fn server(serve: Serve) -> Server {
    Server::start("127.0.0.1:0".parse().unwrap(), vec![model()], MAX, serve).await.unwrap()
}

fn graph(doc: &Document) -> Vec<u8> {
    export(doc, codecs()).unwrap().to_bytes().unwrap()
}

fn holds(m: &SearchDocumentProjection, needle: &str) -> bool {
    m.encode_to_vec().windows(needle.len()).any(|w| w == needle.as_bytes())
}

/// A sender that allows a rewrite view's text and no more, forwarding
/// every document with its search projection on the redacted view,
/// measured or not as `measure_quality` says; and what its sink received.
async fn sender(measure_quality: bool) -> (Server, Server, Arc<Mutex<Vec<DocumentSinkItem>>>) {
    let got: Arc<Mutex<Vec<DocumentSinkItem>>> = Arc::default();
    let keep = got.clone();
    let receiver = SinkReceiver::new(move |item| keep.lock().unwrap().push(item));
    let sink = server(Serve { sink_receiver: Some(receiver), ..Serve::default() }).await;
    let config = SinkConfig {
        endpoint: format!("http://{}", sink.local_addr()),
        max_queue_items: 16,
        max_queue_bytes: 64 << 20,
        documents: false,
        typed: None,
        pii_output: REWRITTEN,
    };
    let on = SinkTyped { view: u32::from(REWRITE.0), offsets: OffsetMode::Utf8 };
    let serve = Serve {
        sink: Some(config),
        sink_search_projection: Some(SinkSearch { on, measure_quality }),
        pii_output: REWRITE_ONLY,
        ..Serve::default()
    };
    (server(serve).await, sink, got)
}

#[tokio::test]
async fn the_rpc_and_the_sink_give_the_handlers_measured_answer() {
    let (a, b) = (unmeasured(EMAIL), unmeasured(OTHER));
    let (s, sink, got) = sender(true).await;
    let mut client = AnalysisServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap();

    let over_rpc = client.project_search_document(request(&a, true)).await.unwrap().into_inner();
    assert_eq!(over_rpc, handled_asking(&a), "the RPC is the handler");
    // The handler is the direct call on the graph's document. (A document
    // and its imported graph list their layers in two orders, which is the
    // order of `provenance.models`: the answers are compared like for like.)
    let imported = import(&DocumentGraph::from_bytes(&graph(&a)).unwrap(), codecs()).unwrap();
    assert_eq!(over_rpc, asked(&imported, &REWRITTEN));
    assert_eq!(views(&over_rpc), views(&asked(&a, &REWRITTEN)), "the summaries are the same either way");
    // The original is not measured for an answer that may not carry it;
    // the rewrite is, from its own text.
    for kind in [NOISE, ARTIFACTS, TEXT_QUALITY] {
        assert_eq!(one(&over_rpc, 0, kind).state, UNASSESSED);
        let m = one(&over_rpc, 1, kind);
        assert_eq!((m.state, instance(m), m.lineage_views.as_slice()), (ASSESSED, Some(REWRITTEN_NAME), &[1u32][..]));
    }
    assert!(!holds(&over_rpc, EMAIL));
    // The generated client and the validator carry labels, provenance and
    // states through unchanged.
    let back = client.round_trip_search_projection(over_rpc.clone()).await.unwrap().into_inner();
    assert_eq!(back, over_rpc);
    // Not asked, the same server measures nothing.
    let plain = client.project_search_document(request(&a, false)).await.unwrap().into_inner();
    assert_eq!(plain, handled(&a));
    assert_eq!(one(&plain, 1, NOISE).state, UNASSESSED);

    // Asking for the original's text with the measuring is refused by the
    // server's policy, as it is without the measuring.
    let mut too_much = request(&a, true);
    too_much.pii_output = Some(Disclosure::FULL.to_options());
    let refused = client.project_search_document(too_much).await.unwrap_err();
    assert_eq!(refused.code(), tonic::Code::FailedPrecondition, "{refused:?}");
    assert!(!refused.message().contains(EMAIL));

    // Two originals that redact alike answer with the same bytes over the
    // RPC, and so do their sink items' projections.
    let other = client.project_search_document(request(&b, true)).await.unwrap().into_inner();
    assert_eq!(other.encode_to_vec(), over_rpc.encode_to_vec());

    assert!(s.forward_document("d", graph(&a)).await.unwrap());
    assert!(s.forward_document("d", graph(&b)).await.unwrap());
    let stats = s.close_sink(Duration::from_secs(10)).await.unwrap();
    let summary = stats.last_summary.unwrap();
    assert_eq!((summary.accepted_count, summary.rejected_count), (2, 0), "{:?}", summary.errors);
    s.stop().await;
    sink.stop().await;
    let items = got.lock().unwrap().clone();
    assert_eq!(items.len(), 2);
    for item in &items {
        assert!(item.graph.is_empty(), "the graph of a document holding PII stays");
        assert_eq!(item.search_projection.as_ref(), Some(&over_rpc), "the sink item carries the RPC's answer");
    }
}

#[tokio::test]
async fn a_sink_that_is_not_asked_to_measure_measures_nothing() {
    let doc = unmeasured(EMAIL);
    let (s, sink, got) = sender(false).await;
    assert!(s.forward_document("d", graph(&doc)).await.unwrap());
    s.close_sink(Duration::from_secs(10)).await.unwrap();
    s.stop().await;
    sink.stop().await;
    let items = got.lock().unwrap().clone();
    assert_eq!(items[0].search_projection.as_ref(), Some(&handled(&doc)));
}
