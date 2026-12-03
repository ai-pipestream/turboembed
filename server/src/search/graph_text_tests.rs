//! A request that sends `text` beside a `graph` must send the graph's own
//! source text: the graph's spans are offsets into it, and chunks cut from
//! another text would hold the wrong slices and leave text unindexed.

use tonic::Code;
use turbo_analysis::Document;

use crate::proto::search::*;
use crate::search::retry_tests::{doc, send, server_with_index};

const SOURCE: &str = "Alpha one. Beta two.";

fn graph_of(text: &str) -> Vec<u8> {
    turbo_analysis::export::export(&Document::new(text), crate::results::document::codecs())
        .unwrap()
        .to_bytes()
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn text_beside_a_graph_must_be_the_graphs_source() {
    let (srv, mut client) = server_with_index("z").await;
    let with = |id: &str, text: &str| IndexDocumentRequest { graph: graph_of(SOURCE), ..doc("z", id, text) };
    for (id, text) in [
        ("other", "The quick brown fox jumps over the lazy dog today."),
        ("short", "tiny"),
        ("case", "alpha one. beta two."),
        ("longer", "Alpha one. Beta two. Gamma three."),
    ] {
        let err = send(&mut client, vec![with(id, text)]).await.unwrap_err();
        assert_eq!(err.code(), Code::InvalidArgument, "{id}: {err:?}");
        assert!(err.message().contains(&format!("document 1 (doc_id `{id}`): text")), "{id}: {}", err.message());
        assert!(err.message().contains("not the source text of graph"), "{id}: {}", err.message());
    }
    // An id longer than a response header may hold is cut in the message,
    // at a character boundary, so the refusal still reaches the client.
    let long = "\u{e9}".repeat(10 * 1024);
    let err = send(&mut client, vec![with(&long, "tiny")]).await.unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument, "{err:?}");
    let cut = &long[..crate::search::graph_text::SHOWN_ID_BYTES];
    assert!(
        err.message().contains(&format!("document 1 (doc_id `{cut}... (20480 bytes)`): text")),
        "{}",
        err.message()
    );
    assert!(err.message().len() < 1024, "{}", err.message().len());

    // Explicit chunks do not lift the rule: the graph's layers still name
    // spans of its own text.
    let chunked = IndexDocumentRequest {
        chunks: vec![ChunkInput { span_end: 4, ..Default::default() }],
        ..with("chunked", "tiny")
    };
    assert_eq!(send(&mut client, vec![chunked]).await.unwrap_err().code(), Code::InvalidArgument);

    // The same text in both, or the graph alone, is indexed whole.
    send(&mut client, vec![with("same", SOURCE)]).await.unwrap();
    send(&mut client, vec![IndexDocumentRequest { graph: graph_of(SOURCE), ..doc("z", "alone", "") }]).await.unwrap();
    let (ids, covered) = {
        let (_, ix) = srv.search_registry.resolve_index("z").unwrap();
        let ix = ix.read().unwrap();
        let mut ids: Vec<String> = ix.docs.iter().map(|d| d.doc_id.clone()).collect();
        ids.sort();
        let covered = |d: &str| ix.chunks.iter().filter(|c| c.doc_id == d).map(|c| c.text.clone()).collect::<String>();
        (ids, [covered("alone"), covered("same")])
    };
    assert_eq!(ids, ["alone", "same"]);
    for text in covered {
        assert_eq!(text.split_whitespace().collect::<Vec<_>>(), SOURCE.split_whitespace().collect::<Vec<_>>());
    }
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graph_mismatch_with_a_long_id_names_its_stream_position_and_writes_nothing() {
    let (srv, mut client) = server_with_index("z").await;
    let long_id = "long-id-".repeat(2_560);
    let mismatch = IndexDocumentRequest { graph: graph_of(SOURCE), ..doc("z", &long_id, "tiny") };
    let err = send(&mut client, vec![doc("z", "valid", SOURCE), mismatch]).await.unwrap_err();

    assert_eq!(err.code(), Code::InvalidArgument, "{err:?}");
    assert!(err.message().contains("document 2 (doc_id `long-id-"), "{err:?}");
    assert!(err.message().contains("not the source text of graph"), "{err:?}");
    assert!(err.message().len() < 1024, "{err:?}");
    {
        let (_, ix) = srv.search_registry.resolve_index("z").unwrap();
        let ix = ix.read().unwrap();
        assert!(ix.docs.is_empty());
        assert!(ix.chunks.is_empty());
    }
    srv.stop().await;
}
