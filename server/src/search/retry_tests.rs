//! A retried `IndexDocuments` or `Reindex` whose first call already
//! committed writes nothing twice (#2634).

use std::time::Duration;

use tonic::Code;
use turbo_analysis::{Document, Key, Provenance, Span, Spans, ViewId};
use turbo_analysis_layers::Tokens;

use crate::api::TURBO_E_BUNDLE_INTEGRITY;
use crate::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use crate::deadline::Deadline;
use crate::priority::Priority;
use crate::proto::search::turbo_search_service_client::TurboSearchServiceClient;
use crate::proto::search::*;
use crate::search::exec::run_reindex;
use crate::search::exec_tests::tiny_embed;
use crate::search::registry::{HybridIndex, RetainedDocument};
use crate::search::snapshot::{decode_snapshot, encode_snapshot};
use crate::{Serve, Server};

pub(super) type Client = TurboSearchServiceClient<tonic::transport::Channel>;

pub(super) fn spec(name: &str, budget: u32) -> IndexSpec {
    IndexSpec {
        index_name: name.into(),
        space: Some(SpaceSpec {
            model: Some(ModelIdentity {
                id: "turbo/test-retry-space".into(),
                revision: "v1".into(),
                sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            }),
            dim: 8,
            normalization: NormalizationMode::Unit as i32,
        }),
        metric: DistanceMetric::Cosine as i32,
        storage: VectorStorageKind::FlatF32 as i32,
        chunk_budget_tokens: budget,
        ..Default::default()
    }
}

pub(super) async fn server_with_index(name: &str) -> (Server, Client) {
    let srv = Server::start("127.0.0.1:0".parse().unwrap(), vec![tiny_embed()], MAX, Serve::default()).await.unwrap();
    let mut client = TurboSearchServiceClient::connect(format!("http://{}", srv.local_addr())).await.unwrap();
    client
        .create_index(CreateIndexRequest { spec: Some(spec(name, 64)), load_from_path: String::new() })
        .await
        .unwrap();
    (srv, client)
}

pub(super) fn doc(index: &str, id: &str, text: &str) -> IndexDocumentRequest {
    IndexDocumentRequest { index_name: index.into(), doc_id: id.into(), text: text.into(), ..Default::default() }
}

pub(super) async fn send(
    client: &mut Client,
    docs: Vec<IndexDocumentRequest>,
) -> Result<IndexDocumentsResponse, tonic::Status> {
    client.index_documents(tokio_stream::iter(docs)).await.map(tonic::Response::into_inner)
}

/// The documents and chunks `index` holds.
fn counts(srv: &Server, index: &str) -> (Vec<String>, usize) {
    let (_, ix) = srv.search_registry.resolve_index(index).unwrap();
    let ix = ix.read().unwrap();
    (ix.docs.iter().map(|d| d.doc_id.clone()).collect(), ix.chunks.len())
}

fn collection_units(srv: &Server, name: &str) -> u64 {
    srv.search_registry.collections.read().unwrap()[name].total_units
}

pub(super) const TEXT: &str = "Alpha beta gamma. Delta epsilon zeta.";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_retried_index_documents_call_writes_no_second_copy() {
    let (srv, mut client) = server_with_index("retry").await;
    let first = send(&mut client, vec![doc("retry", "d1", TEXT), doc("retry", "d2", "Eta theta.")]).await.unwrap();
    assert_eq!(first.indexed_documents, 2);
    let written = counts(&srv, "retry");
    let units = collection_units(&srv, "retry");

    let generation = srv.search_registry.resolve_index("retry").unwrap().1.read().unwrap().generation;
    let again = send(&mut client, vec![doc("retry", "d1", TEXT), doc("retry", "d2", "Eta theta.")]).await.unwrap();
    let after = srv.search_registry.resolve_index("retry").unwrap().1.read().unwrap().generation;
    assert_eq!(after, generation, "a retry that writes nothing is not a write");
    assert_eq!((again.indexed_documents, again.indexed_chunks), (0, 0), "the retry finds both documents written");
    assert!(again.drift.is_none(), "a retry that writes nothing reports no drift");
    assert_eq!(counts(&srv, "retry"), written, "no document or chunk is written twice");
    assert_eq!(collection_units(&srv, "retry"), units, "collection statistics count each chunk once");

    // A retry that carries one new document writes only that one.
    let mixed = send(&mut client, vec![doc("retry", "d1", TEXT), doc("retry", "d3", "Iota kappa.")]).await.unwrap();
    assert_eq!(mixed.indexed_documents, 1);
    assert_eq!(counts(&srv, "retry").0, ["d1", "d2", "d3"]);
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_doc_id_sent_again_with_other_content_is_refused_and_writes_nothing() {
    let (srv, mut client) = server_with_index("changed").await;
    send(&mut client, vec![doc("changed", "d1", TEXT)]).await.unwrap();
    let written = counts(&srv, "changed");

    let changed = send(&mut client, vec![doc("changed", "d2", "Eta theta."), doc("changed", "d1", "Other text.")]);
    let err = changed.await.unwrap_err();
    assert_eq!(err.code(), Code::AlreadyExists, "{err:?}");
    assert!(err.message().contains("`d1`"), "{}", err.message());
    assert_eq!(counts(&srv, "changed"), written, "the refused batch writes none of its documents");

    let mut attrs = doc("changed", "d1", TEXT);
    attrs.attributes.insert("lang".into(), "en".into());
    assert_eq!(send(&mut client, vec![attrs]).await.unwrap_err().code(), Code::AlreadyExists, "attributes count");
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_doc_id_twice_in_one_stream_is_kept_once_or_refused() {
    let (srv, mut client) = server_with_index("twice").await;
    let same = send(&mut client, vec![doc("twice", "d1", TEXT), doc("twice", "d1", TEXT)]).await.unwrap();
    assert_eq!(same.indexed_documents, 1);
    assert_eq!(counts(&srv, "twice").0, ["d1"]);

    let err = send(&mut client, vec![doc("twice", "d2", TEXT), doc("twice", "d2", "Other.")]).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument, "{err:?}");
    assert_eq!(counts(&srv, "twice").0, ["d1"]);
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_retried_reindex_answers_the_target_it_built() {
    let (srv, mut client) = server_with_index("src").await;
    send(&mut client, vec![doc("src", "d1", TEXT)]).await.unwrap();
    let req = |budget: u32, alias: &str| ReindexRequest {
        source_index: "src".into(),
        target_spec: Some(spec("dst", budget)),
        swap_alias: alias.into(),
    };
    let first = client.reindex(req(32, "live")).await.unwrap().into_inner();

    let again = client.reindex(req(32, "live")).await.unwrap().into_inner();
    assert_eq!(again.summary, first.summary, "the retry answers the target the first call published");
    assert_eq!(again.swapped_alias, "live");
    assert_eq!(srv.search_registry.resolve_index("live").unwrap().0, "dst");
    assert_eq!(counts(&srv, "dst").0, ["d1"]);
    let other_alias = client.reindex(req(32, "other")).await.unwrap_err();
    assert_eq!(other_alias.code(), Code::AlreadyExists, "a different swap_alias is another reindex");

    let other_spec = client.reindex(req(64, "live")).await.unwrap_err();
    assert_eq!(other_spec.code(), Code::AlreadyExists, "a different spec is another reindex");

    let created = CreateIndexRequest { spec: Some(spec("made", 32)), load_from_path: String::new() };
    client.create_index(created).await.unwrap();
    let onto_created =
        ReindexRequest { source_index: "src".into(), target_spec: Some(spec("made", 32)), ..req(32, "") };
    let err = client.reindex(onto_created).await.unwrap_err();
    assert_eq!(err.code(), Code::AlreadyExists, "an index Reindex did not build stays taken");
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_retried_reindex_from_an_alias_it_moved_onto_its_target_answers_again() {
    let (srv, mut client) = server_with_index("src").await;
    send(&mut client, vec![doc("src", "d1", TEXT)]).await.unwrap();
    client.set_alias(SetAliasRequest { alias: "live".into(), index_name: "src".into() }).await.unwrap();
    let req = || ReindexRequest {
        source_index: "live".into(),
        target_spec: Some(spec("next", 32)),
        swap_alias: "live".into(),
    };
    let first = client.reindex(req()).await.unwrap().into_inner();
    assert_eq!(srv.search_registry.resolve_index("live").unwrap().0, "next");

    // `live` now names the target; the retry is still the same request.
    let again = client.reindex(req()).await.unwrap().into_inner();
    assert_eq!(again.summary, first.summary);
    assert_eq!(srv.search_registry.resolve_index("live").unwrap().0, "next");
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reindex_from_an_input_alias_moved_to_another_source_is_not_a_retry() {
    let (srv, mut client) = server_with_index("src").await;
    send(&mut client, vec![doc("src", "d1", TEXT)]).await.unwrap();
    let other = CreateIndexRequest { spec: Some(spec("other", 64)), load_from_path: String::new() };
    client.create_index(other).await.unwrap();
    send(&mut client, vec![doc("other", "o1", "Other content entirely.")]).await.unwrap();
    client.set_alias(SetAliasRequest { alias: "input".into(), index_name: "src".into() }).await.unwrap();
    let req = || ReindexRequest {
        source_index: "input".into(),
        target_spec: Some(spec("dst", 32)),
        swap_alias: "output".into(),
    };
    let first = client.reindex(req()).await.unwrap().into_inner();
    let again = client.reindex(req()).await.unwrap().into_inner();
    assert_eq!(again.summary, first.summary, "an unchanged retry answers again");

    client.set_alias(SetAliasRequest { alias: "input".into(), index_name: "other".into() }).await.unwrap();
    let err = client.reindex(req()).await.unwrap_err();
    assert_eq!(err.code(), Code::AlreadyExists, "`input` now names another source");
    assert_eq!(counts(&srv, "dst").0, ["d1"]);
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reindex_from_a_source_created_again_under_its_name_is_not_a_retry() {
    let (srv, mut client) = server_with_index("src").await;
    send(&mut client, vec![doc("src", "d1", TEXT)]).await.unwrap();
    let req =
        || ReindexRequest { source_index: "src".into(), target_spec: Some(spec("dst", 32)), swap_alias: String::new() };
    client.reindex(req()).await.unwrap();

    client.delete_index(DeleteIndexRequest { index_name: "src".into() }).await.unwrap();
    client
        .create_index(CreateIndexRequest { spec: Some(spec("src", 64)), load_from_path: String::new() })
        .await
        .unwrap();
    send(&mut client, vec![doc("src", "d9", "Other content entirely.")]).await.unwrap();
    let err = client.reindex(req()).await.unwrap_err();
    assert_eq!(err.code(), Code::AlreadyExists, "the target was built from another index of that name");
    assert_eq!(counts(&srv, "dst").0, ["d1"], "the target keeps what it was built from");
    srv.stop().await;
}

/// A Reindex that sends `dst` from `src` with `live` swapped, then the
/// change `between` makes, then the same request again.
async fn repeat_after(between: impl AsyncFnOnce(&mut Client)) -> (Server, Result<ReindexResponse, tonic::Status>) {
    let (srv, mut client) = server_with_index("src").await;
    send(&mut client, vec![doc("src", "d1", TEXT)]).await.unwrap();
    let req =
        || ReindexRequest { source_index: "src".into(), target_spec: Some(spec("dst", 32)), swap_alias: "live".into() };
    client.reindex(req()).await.unwrap();
    between(&mut client).await;
    let again = client.reindex(req()).await.map(tonic::Response::into_inner);
    (srv, again)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_same_reindex_after_later_changes_is_not_a_retry() {
    let (srv, again) = repeat_after(async |c: &mut Client| {
        send(c, vec![doc("src", "d2", "Eta theta.")]).await.unwrap();
    })
    .await;
    assert_eq!(again.unwrap_err().code(), Code::AlreadyExists, "the source took a write since");
    srv.stop().await;

    let (srv, again) = repeat_after(async |c: &mut Client| {
        send(c, vec![doc("dst", "own", "Iota kappa.")]).await.unwrap();
    })
    .await;
    assert_eq!(again.unwrap_err().code(), Code::AlreadyExists, "the target took a write since");
    srv.stop().await;

    let (srv, again) = repeat_after(async |c: &mut Client| {
        c.set_alias(SetAliasRequest { alias: "live".into(), index_name: "src".into() }).await.unwrap();
    })
    .await;
    assert_eq!(again.unwrap_err().code(), Code::AlreadyExists, "the alias was moved since");
    assert_eq!(srv.search_registry.resolve_index("live").unwrap().0, "src", "and stays where it was moved");
    srv.stop().await;
}

/// `TEXT` as a DocumentGraph, with one token span when `token` is set.
fn graph(token: bool) -> Vec<u8> {
    let mut d = Document::new(TEXT);
    if token {
        let mut spans = Spans::new(ViewId::SOURCE);
        spans.push(Span::new(0, 5));
        d.add(&Key::DEFAULT, Tokens { spans, sentence: None }, Provenance::by("test")).unwrap();
    }
    turbo_analysis::export::export(&d, crate::results::document::codecs()).unwrap().to_bytes().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn other_chunks_or_another_graph_under_a_written_doc_id_are_refused() {
    let (srv, mut client) = server_with_index("parts").await;
    let with_chunk = |end: u32| IndexDocumentRequest {
        chunks: vec![ChunkInput { span_end: end, ..Default::default() }],
        ..doc("parts", "c1", TEXT)
    };
    send(&mut client, vec![with_chunk(5)]).await.unwrap();
    assert_eq!(send(&mut client, vec![with_chunk(5)]).await.unwrap().indexed_documents, 0, "same chunks");
    let err = send(&mut client, vec![with_chunk(10)]).await.unwrap_err();
    assert_eq!(err.code(), Code::AlreadyExists, "other chunks: {err:?}");

    let with_graph = |token: bool| IndexDocumentRequest { graph: graph(token), ..doc("parts", "g1", TEXT) };
    send(&mut client, vec![with_graph(false)]).await.unwrap();
    assert_eq!(send(&mut client, vec![with_graph(false)]).await.unwrap().indexed_documents, 0, "same graph");
    let err = send(&mut client, vec![with_graph(true)]).await.unwrap_err();
    assert_eq!(err.code(), Code::AlreadyExists, "another graph: {err:?}");
    assert_eq!(counts(&srv, "parts").0, ["c1", "g1"]);
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_replay_with_sparse_weights_is_skipped_and_a_non_finite_weight_is_never_written() {
    let (srv, mut client) = server_with_index("sparse").await;
    let with_weight = |id: &str, weight: f32| {
        let term = SparseEntryProto { term_text: "alpha".into(), weight, ..Default::default() };
        let chunk = ChunkInput { span_end: 5, sparse_terms: vec![term], ..Default::default() };
        IndexDocumentRequest { chunks: vec![chunk], ..doc("sparse", id, TEXT) }
    };
    let finite = [("w1", 0.5), ("w2", -0.0), ("w3", f32::MIN), ("w4", f32::MAX)];
    for (id, w) in finite {
        assert_eq!(send(&mut client, vec![with_weight(id, w)]).await.unwrap().indexed_documents, 1, "{w}");
        assert_eq!(send(&mut client, vec![with_weight(id, w)]).await.unwrap().indexed_documents, 0, "replay {w}");
    }
    for w in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for _ in 0..2 {
            let err = send(&mut client, vec![with_weight("bad", w)]).await.unwrap_err();
            assert_eq!(err.code(), Code::InvalidArgument, "weight {w}, first call and replay: {err:?}");
        }
    }
    assert_eq!(counts(&srv, "sparse").0, ["w1", "w2", "w3", "w4"]);
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reindex_source_holding_a_doc_id_twice_carries_it_once_or_names_the_source() {
    let (srv, mut client) = server_with_index("old").await;
    send(&mut client, vec![doc("old", "d1", TEXT)]).await.unwrap();
    // An index written before doc_id was unique holds the same doc_id twice.
    let (_, ix) = srv.search_registry.resolve_index("old").unwrap();
    let copy = ix.read().unwrap().docs[0].clone();
    ix.write().unwrap().docs.push(copy.clone());
    let req =
        |to: &str| ReindexRequest { source_index: "old".into(), target_spec: Some(spec(to, 32)), ..Default::default() };
    client.reindex(req("same")).await.unwrap();
    assert_eq!(counts(&srv, "same").0, ["d1"], "identical copies are carried once");

    ix.write().unwrap().docs.push(RetainedDocument { text: "Other text.".into(), ..copy });
    let err = client.reindex(req("differ")).await.unwrap_err();
    assert_eq!(err.code(), Code::FailedPrecondition, "{err:?}");
    assert!(err.message().contains("source index `old`"), "{}", err.message());
    // The target's name is checked before the source's documents are read.
    client.reindex(req("same")).await.expect("a retry answers without reading the source again");
    assert_eq!(client.reindex(req("old")).await.unwrap_err().code(), Code::AlreadyExists);
    srv.stop().await;
}

fn with_box(index: &str, id: &str, page: u32) -> IndexDocumentRequest {
    let b = LayoutBoxInput { span: Some(SpanProto { start: 0, end: 5 }), page, x0: 0.0, y0: 0.0, x1: 1.0, y1: 1.0 };
    IndexDocumentRequest { layout_boxes: vec![b], ..doc(index, id, TEXT) }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn layout_boxes_count_as_content_and_survive_a_reindex() {
    let (srv, mut client) = server_with_index("pages").await;
    send(&mut client, vec![with_box("pages", "p1", 1)]).await.unwrap();
    assert_eq!(send(&mut client, vec![with_box("pages", "p1", 1)]).await.unwrap().indexed_documents, 0);
    let err = send(&mut client, vec![with_box("pages", "p1", 3)]).await.unwrap_err();
    assert_eq!(err.code(), Code::AlreadyExists, "other layout boxes: {err:?}");
    let err = send(&mut client, vec![with_box("pages", "p2", 1), with_box("pages", "p2", 3)]).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument, "other layout boxes in one stream: {err:?}");

    // A new budget segments the text again; the pages come from the boxes the document was sent with.
    let req =
        ReindexRequest { source_index: "pages".into(), target_spec: Some(spec("paged", 32)), ..Default::default() };
    client.reindex(req).await.unwrap();
    let (_, ix) = srv.search_registry.resolve_index("paged").unwrap();
    let (page_span, boxes) = {
        let ix = ix.read().unwrap();
        (ix.chunks[0].page_span, ix.docs[0].layout_boxes.clone())
    };
    assert_eq!(page_span, Some((1, 1)));
    assert_eq!(boxes, with_box("paged", "p1", 1).layout_boxes);
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reindexed_target_keeps_what_each_document_was_sent_with() {
    let (srv, mut client) = server_with_index("src").await;
    send(&mut client, vec![doc("src", "d1", TEXT)]).await.unwrap();
    let req =
        ReindexRequest { source_index: "src".into(), target_spec: Some(spec("dst", 64)), swap_alias: "live".into() };
    client.reindex(req).await.unwrap();
    let (_, ix) = srv.search_registry.resolve_index("dst").unwrap();
    assert!(ix.read().unwrap().docs[0].raw_chunks.is_empty(), "d1 was sent without chunks");

    let retry = send(&mut client, vec![doc("live", "d1", TEXT)]).await.unwrap();
    assert_eq!((retry.indexed_documents, retry.indexed_chunks), (0, 0), "the original write, retried through live");
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reindex_from_a_deleted_input_alias_is_not_found() {
    let (srv, mut client) = server_with_index("src").await;
    send(&mut client, vec![doc("src", "d1", TEXT)]).await.unwrap();
    client.set_alias(SetAliasRequest { alias: "feed".into(), index_name: "src".into() }).await.unwrap();
    let req =
        || ReindexRequest { source_index: "feed".into(), target_spec: Some(spec("dst", 32)), ..Default::default() };
    client.reindex(req()).await.unwrap();
    client.delete_alias(DeleteAliasRequest { alias: "feed".into() }).await.unwrap();
    assert_eq!(client.reindex(req()).await.unwrap_err().code(), Code::NotFound);
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reindex_retry_past_its_deadline_is_not_answered_ok() {
    let (srv, mut client) = server_with_index("src").await;
    send(&mut client, vec![doc("src", "d1", TEXT)]).await.unwrap();
    let req =
        || ReindexRequest { source_index: "src".into(), target_spec: Some(spec("dst", 32)), ..Default::default() };
    client.reindex(req()).await.unwrap();
    let expired = Deadline::with_timeout(Duration::from_millis(1));
    tokio::time::sleep(Duration::from_millis(5)).await;
    let (reg, state) = (srv.search_registry.clone(), srv.state.clone());
    let out = run_reindex(reg, state, req(), Priority::Bulk, expired).await;
    assert!(out.is_err(), "a retry writes nothing, so it cannot answer OK after its deadline: {out:?}");
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reindex_naming_the_source_or_alias_otherwise_is_not_a_retry() {
    let (srv, mut client) = server_with_index("src").await;
    send(&mut client, vec![doc("src", "d1", TEXT)]).await.unwrap();
    client.set_alias(SetAliasRequest { alias: "feed".into(), index_name: "src".into() }).await.unwrap();
    let req = |source: &str, alias: &str| ReindexRequest {
        source_index: source.into(),
        target_spec: Some(spec("dst", 32)),
        swap_alias: alias.into(),
    };
    client.reindex(req("src", "live")).await.unwrap();
    let no_alias = client.reindex(req("src", "")).await.unwrap_err();
    assert_eq!(no_alias.code(), Code::AlreadyExists, "the first call swapped `live`; this one swaps nothing");
    let by_alias = client.reindex(req("feed", "live")).await.unwrap_err();
    assert_eq!(by_alias.code(), Code::AlreadyExists, "`feed` names the same index, but the request named `src`");
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_snapshot_keeps_the_layout_boxes_and_names_a_version_it_does_not_read() {
    let (srv, mut client) = server_with_index("pages").await;
    send(&mut client, vec![with_box("pages", "p1", 2)]).await.unwrap();
    let (_, ix) = srv.search_registry.resolve_index("pages").unwrap();
    let bytes = encode_snapshot(&ix.read().unwrap());
    let loaded = decode_snapshot(&bytes).unwrap();
    assert_eq!(loaded.docs[0].layout_boxes, with_box("pages", "p1", 2).layout_boxes);

    let not_ours = decode_snapshot(b"NOTASNAP\x02").err().expect("another file is refused");
    assert!(not_ours.message.contains("not a valid TurboSearchService snapshot"), "{}", not_ours.message);
    let mut old = bytes;
    old[7] = 1;
    let err = decode_snapshot(&old).err().expect("a version 1 snapshot is refused");
    assert!(err.message.contains("version 1 is not supported"), "{}", err.message);
    assert!(err.message.contains("version 2"), "{}", err.message);
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_snapshot_holding_a_non_finite_sparse_weight_is_refused() {
    let (srv, mut client) = server_with_index("sparse").await;
    let term = SparseEntryProto { term_text: "alpha".into(), weight: 0.5, ..Default::default() };
    let chunk = ChunkInput { span_end: 5, sparse_terms: vec![term], ..Default::default() };
    send(&mut client, vec![IndexDocumentRequest { chunks: vec![chunk], ..doc("sparse", "w1", TEXT) }]).await.unwrap();
    let (_, ix) = srv.search_registry.resolve_index("sparse").unwrap();
    decode_snapshot(&encode_snapshot(&ix.read().unwrap())).expect("finite weights load");
    // An index written before weights had to be finite can hold one in any
    // of the three chunk lists a snapshot encodes: the stored chunks, the
    // chunks a document was sent with, and the chunks prepared from them.
    // Each list is corrupted on its own, so each check must refuse it.
    fn weight(ix: &mut HybridIndex, place: usize) -> &mut f32 {
        match place {
            0 => &mut ix.chunks[0].sparse_terms[0].weight,
            1 => &mut ix.docs[0].raw_chunks[0].sparse_terms[0].weight,
            _ => &mut ix.docs[0].chunks[0].sparse_terms[0].weight,
        }
    }
    for place in 0..3 {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bytes = {
                let mut ix = ix.write().unwrap();
                let kept = std::mem::replace(weight(&mut ix, place), bad);
                let bytes = encode_snapshot(&ix);
                *weight(&mut ix, place) = kept;
                bytes
            };
            let err = decode_snapshot(&bytes).err().unwrap_or_else(|| panic!("{bad} in place {place} is refused"));
            assert_eq!(err.code, TURBO_E_BUNDLE_INTEGRITY, "DATA_LOSS for {bad} in place {place}");
            assert!(err.message.contains("non-finite weight"), "{}", err.message);
        }
    }
    srv.stop().await;
}
