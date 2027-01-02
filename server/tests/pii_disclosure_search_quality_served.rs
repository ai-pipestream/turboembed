//! The measured per-view quality summaries (#2416, #2427) over the served
//! `ProjectSearchDocument` RPC and on `TurboSinkService` items: both give
//! the answer the request handler gives, hold the original back the same
//! way, and survive the generated client and the wire unchanged.

#![cfg(feature = "full")]

use crate::common;
use crate::search_quality_fixture as fixture;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::tiny;
use fixture::*;
use prost::Message;
use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_analysis::{Document, Key, ModelRef, Provenance, Spans, ViewId};
use turbo_analysis_layers::{Sentences, Tokens};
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
    sender_with_language(measure_quality, "").await
}

async fn sender_with_language(
    measure_quality: bool,
    quality_language: &str,
) -> (Server, Server, Arc<Mutex<Vec<DocumentSinkItem>>>) {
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
        sink_search_projection: Some(SinkSearch { on, measure_quality, quality_language: quality_language.into() }),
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
    let direct = asked(&a, &REWRITTEN);
    let imported = import(&DocumentGraph::from_bytes(&graph(&a)).unwrap(), codecs()).unwrap();
    assert_eq!(over_rpc, asked(&imported, &REWRITTEN));
    assert_eq!(over_rpc.provenance.as_ref().unwrap().models, direct.provenance.as_ref().unwrap().models);
    assert_eq!(over_rpc.encode_to_vec(), direct.encode_to_vec());
    // The original is not measured for an answer that may not carry it;
    // the rewrite is, from its own text.
    for kind in KINDS {
        assert_eq!(one(&over_rpc, 0, kind).state, UNASSESSED);
        let m = one(&over_rpc, 1, kind);
        assert_eq!((m.state, instance(m), m.lineage_views.as_slice()), (ASSESSED, Some(REWRITTEN_NAME), &[1u32][..]));
    }
    assert_eq!(span_rows(&over_rpc, 1).len(), 1);
    assert_eq!(span_rows(&over_rpc, 1)[0].span_end, a.text(REWRITE).len() as u32);
    assert!(!holds(&over_rpc, EMAIL));
    // The generated client and the validator carry labels, provenance and
    // states through unchanged.
    let back = client.round_trip_search_projection(over_rpc.clone()).await.unwrap().into_inner();
    assert_eq!(back, over_rpc);
    // Not asked, the same server measures nothing.
    let plain = client.project_search_document(request(&a, false)).await.unwrap().into_inner();
    assert_eq!(plain, handled(&a));
    assert_eq!(plain.encode_to_vec(), projected(&a, &REWRITTEN).encode_to_vec());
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
        assert_eq!(item.search_projection.as_ref(), Some(&direct), "the sink item carries the direct answer");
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

#[test]
fn named_layers_have_stable_model_references_and_keep_the_graph_digest() {
    let build = |names: [&'static str; 3]| {
        let mut doc = unmeasured_text(sentence(EMAIL), true);
        for name in names {
            let id = if name == "third" { "first" } else { name };
            let mut prov = Provenance::by("test:splitter");
            prov.model = Some(ModelRef { id: id.into(), revision: "1".into(), sha256: "1".repeat(64) });
            doc.add(&Key::<Sentences>::named(name), Sentences { spans: Spans::new(ViewId::SOURCE) }, prov).unwrap();
        }
        let direct = asked(&doc, &Disclosure::FULL);
        let bytes = graph(&doc);
        let imported = import(&DocumentGraph::from_bytes(&bytes).unwrap(), codecs()).unwrap();
        let replay = asked(&imported, &Disclosure::FULL);
        assert_eq!(direct.encode_to_vec(), replay.encode_to_vec());
        let p = direct.provenance.unwrap();
        assert_eq!(p.result.unwrap().content_digest, turbo_analysis::export::graph_content_digest(&bytes).as_bytes());
        assert_eq!(p.views.iter().map(|v| v.view_id).collect::<Vec<_>>(), [0, 1, 2]);
        for (i, model) in p.models.iter().enumerate() {
            assert_eq!(model.model_ref, format!("m{i}"));
        }
        let splitters = p.models.iter().filter_map(|m| m.bundle.as_ref().map(|b| b.id.as_str())).collect::<Vec<_>>();
        assert_eq!(splitters, ["first", "second"]);
        p.models
    };
    assert_eq!(build(["second", "third", "first"]), build(["first", "second", "third"]));
}

/// Registration sorts by layer before instance name: a sentences
/// instance named `zzz` still registers ahead of a tokens instance
/// named `aaa`, in either insertion order and across graph import.
#[test]
fn model_references_sort_by_layer_before_instance_name() {
    let build = |sentences_first: bool| {
        let mut doc = unmeasured_text(sentence(EMAIL), true);
        let mut sentences_prov = Provenance::by("test:splitter");
        sentences_prov.model = Some(ModelRef { id: "z-sent".into(), revision: "1".into(), sha256: "1".repeat(64) });
        let mut tokens_prov = Provenance::by("test:tokenizer");
        tokens_prov.model = Some(ModelRef { id: "a-tok".into(), revision: "1".into(), sha256: "2".repeat(64) });
        let add_sentences = |doc: &mut Document| {
            doc.add(
                &Key::<Sentences>::named("zzz"),
                Sentences { spans: Spans::new(ViewId::SOURCE) },
                sentences_prov.clone(),
            )
            .unwrap();
        };
        let add_tokens = |doc: &mut Document| {
            doc.add(
                &Key::<Tokens>::named("aaa"),
                Tokens { spans: Spans::new(ViewId::SOURCE), sentence: None },
                tokens_prov.clone(),
            )
            .unwrap();
        };
        if sentences_first {
            add_sentences(&mut doc);
            add_tokens(&mut doc);
        } else {
            add_tokens(&mut doc);
            add_sentences(&mut doc);
        }
        let direct = asked(&doc, &Disclosure::FULL);
        let imported = import(&DocumentGraph::from_bytes(&graph(&doc)).unwrap(), codecs()).unwrap();
        assert_eq!(direct.encode_to_vec(), asked(&imported, &Disclosure::FULL).encode_to_vec());
        direct.provenance.unwrap()
    };
    let a = build(true);
    let b = build(false);
    assert_eq!(a.models, b.models);
    let bundles: Vec<&str> = a.models.iter().filter_map(|m| m.bundle.as_ref().map(|x| x.id.as_str())).collect();
    assert_eq!(bundles, ["z-sent", "a-tok"]);
}

#[tokio::test]
async fn the_rpc_round_trip_and_sink_agree_on_non_english_quality_language_and_span_quality() {
    use turbo_kserve::results::search_projection::{SearchProjectionAsk, document_to_search_projection_asked};

    let de_text = format!("Wir trafen uns am 12. Juni unter {EMAIL} im B\u{fc}ro. Dann gingen wir.");
    let doc = unmeasured_text(de_text, false);
    let (s, sink, got) = sender_with_language(true, "de").await;
    let mut client = AnalysisServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap();

    let ask = SearchProjectionAsk {
        target_view: REWRITE,
        offsets: turbo_kserve::offsets::OffsetMode::Utf8,
        binding: None,
        analyzer_config_digest: &[],
        disclosure: &REWRITTEN,
        measure_quality: true,
        quality_language: "de",
    };
    let direct = document_to_search_projection_asked("d", &doc, &ask).unwrap();
    let mut req = request(&doc, true);
    req.quality_language = "de".into();
    let over_rpc = client.project_search_document(req).await.unwrap().into_inner();
    assert_eq!(over_rpc.encode_to_vec(), direct.encode_to_vec());
    let round_tripped = client.round_trip_search_projection(over_rpc.clone()).await.unwrap().into_inner();
    assert_eq!(round_tripped, direct);

    let mut bad_req = request(&doc, true);
    bad_req.quality_language = "de\0".into();
    let refused = client.project_search_document(bad_req).await.unwrap_err();
    assert_eq!(refused.code(), tonic::Code::InvalidArgument, "{refused:?}");

    assert!(s.forward_document("d", graph(&doc)).await.unwrap());
    s.close_sink(Duration::from_secs(10)).await.unwrap();
    s.stop().await;
    sink.stop().await;
    let items = got.lock().unwrap().clone();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].search_projection.as_ref(), Some(&direct));
}
