//! The per-graph check on snapshot restore is on by default and can be turned
//! off. Turned off, a restore still enforces the graph size cap but neither
//! parses, compares nor imports the stored graphs.

use tonic::Code;
use turbo_analysis::Document;
use turbo_scratch::Scratch;

use crate::api::TURBO_E_BUNDLE_INTEGRITY;
use crate::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use crate::proto::search::turbo_search_service_client::TurboSearchServiceClient;
use crate::proto::search::*;
use crate::results::MAX_GRAPH_BYTES;
use crate::search::exec_tests::tiny_embed;
use crate::search::retry_tests::{doc, send, server_with_index, spec};
use crate::search::snapshot::{decode_snapshot, decode_snapshot_with, encode_snapshot, load_index_from_dir};
use crate::{Serve, Server};

const SOURCE: &str = "Alpha one. Beta two.";

fn graph_of(text: &str) -> Vec<u8> {
    turbo_analysis::export::export(&Document::new(text), crate::results::document::codecs())
        .unwrap()
        .to_bytes()
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_valid_snapshot_restores_the_same_with_the_check_on_or_off() {
    let (srv, mut client) = server_with_index("z").await;
    send(
        &mut client,
        vec![
            IndexDocumentRequest { graph: graph_of(SOURCE), ..doc("z", "both", SOURCE) },
            IndexDocumentRequest { graph: graph_of(SOURCE), ..doc("z", "graph-only", "") },
            doc("z", "text-only", "Plain text without graph."),
        ],
    )
    .await
    .unwrap();
    let (_, ix) = srv.search_registry.resolve_index("z").unwrap();
    let bytes = encode_snapshot(&ix.read().unwrap());

    let checked = decode_snapshot_with(&bytes, true).unwrap();
    let unchecked = decode_snapshot_with(&bytes, false).unwrap();
    assert_eq!(encode_snapshot(&checked), bytes);
    assert_eq!(encode_snapshot(&unchecked), bytes);
    assert_eq!(encode_snapshot(&decode_snapshot(&bytes).unwrap()), bytes, "decode_snapshot checks by default");

    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn with_the_check_off_a_mismatched_or_unreadable_graph_restores_as_stored() {
    let (srv, mut client) = server_with_index("z").await;
    send(&mut client, vec![IndexDocumentRequest { graph: graph_of(SOURCE), ..doc("z", "doc-1", SOURCE) }])
        .await
        .unwrap();
    let (_, ix) = srv.search_registry.resolve_index("z").unwrap();
    let original = encode_snapshot(&ix.read().unwrap());

    let mut other_text = decode_snapshot(&original).unwrap();
    other_text.docs[0].text = "Different body.".to_owned();
    let mut unreadable = decode_snapshot(&original).unwrap();
    unreadable.docs[0].graph = b"not-a-graph".to_vec();

    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-graph-check-off-{}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();
    for (label, tampered) in [("other text", other_text), ("unreadable graph", unreadable)] {
        let bytes = encode_snapshot(&tampered);
        let err = decode_snapshot(&bytes).err().unwrap_or_else(|| panic!("{label}: refused when checked"));
        assert_eq!(err.code, TURBO_E_BUNDLE_INTEGRITY, "{label}: {err:?}");

        let restored = decode_snapshot_with(&bytes, false).unwrap_or_else(|e| panic!("{label}: {e:?}"));
        assert_eq!(restored.docs[0].text, tampered.docs[0].text, "{label}");
        assert_eq!(restored.docs[0].graph, tampered.docs[0].graph, "{label}");

        std::fs::write(dir.join("tampered.snap"), &bytes).unwrap();
        let err = load_index_from_dir(&dir, "tampered.snap", None, true).err().expect("refused from disk when checked");
        assert_eq!(err.code, TURBO_E_BUNDLE_INTEGRITY, "{label}: {err:?}");
        let loaded = load_index_from_dir(&dir, "tampered.snap", None, false).unwrap();
        assert_eq!(loaded.docs[0].text, tampered.docs[0].text, "{label}");
    }
    drop(dir);

    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn with_the_check_off_an_oversized_graph_is_still_refused() {
    let (srv, mut client) = server_with_index("z").await;
    send(&mut client, vec![IndexDocumentRequest { graph: graph_of(SOURCE), ..doc("z", "doc-1", SOURCE) }])
        .await
        .unwrap();
    let (_, ix) = srv.search_registry.resolve_index("z").unwrap();
    let mut oversized = decode_snapshot(&encode_snapshot(&ix.read().unwrap())).unwrap();
    oversized.docs[0].graph = vec![0; MAX_GRAPH_BYTES as usize + 1];
    let bytes = encode_snapshot(&oversized);

    for check in [true, false] {
        let err = decode_snapshot_with(&bytes, check).err().expect("an oversized graph is refused");
        assert_eq!(err.code, TURBO_E_BUNDLE_INTEGRITY, "check {check}: {err:?}");
        assert!(err.message.contains("exceeds max_graph_bytes"), "check {check}: {}", err.message);
    }

    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_server_checks_graphs_on_load_until_told_not_to() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-graph-check-server-{}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();
    let serve = Serve { admin: true, ..Serve::default() };
    let srv = Server::start("127.0.0.1:0".parse().unwrap(), vec![tiny_embed()], MAX, serve).await.unwrap();
    srv.set_search_snapshot_dir(&dir);
    let mut client = TurboSearchServiceClient::connect(format!("http://{}", srv.local_addr())).await.unwrap();
    client.create_index(CreateIndexRequest { spec: Some(spec("z", 64)), load_from_path: String::new() }).await.unwrap();
    send(&mut client, vec![IndexDocumentRequest { graph: graph_of(SOURCE), ..doc("z", "doc-1", SOURCE) }])
        .await
        .unwrap();
    client.persist_index(PersistIndexRequest { index_name: "z".into(), path: "z.snap".into() }).await.unwrap();

    let mut tampered = decode_snapshot(&std::fs::read(dir.join("z.snap")).unwrap()).unwrap();
    tampered.docs[0].text = "Different body.".to_owned();
    std::fs::write(dir.join("tampered.snap"), encode_snapshot(&tampered)).unwrap();
    let load = |name: &str| CreateIndexRequest { spec: Some(spec(name, 64)), load_from_path: "tampered.snap".into() };

    let err = client.create_index(load("checked")).await.unwrap_err();
    assert_eq!(err.code(), Code::DataLoss, "{err:?}");
    assert!(err.message().contains("not the source text of graph"), "{}", err.message());
    assert!(srv.search_registry.resolve_index("checked").is_err());

    srv.set_search_snapshot_graph_check(false);
    client.create_index(load("unchecked")).await.unwrap();
    let (_, ix) = srv.search_registry.resolve_index("unchecked").unwrap();
    assert_eq!(ix.read().unwrap().docs[0].text, "Different body.");

    srv.set_search_snapshot_graph_check(true);
    let err = client.create_index(load("checked-again")).await.unwrap_err();
    assert_eq!(err.code(), Code::DataLoss, "{err:?}");

    srv.stop().await;
}
