//! Snapshot restore must apply the same retained text vs graph source check
//! that ingest enforces, so a tampered snapshot cannot pair a different text
//! body with an intact `DocumentGraph`.

use tonic::Code;
use turbo_analysis::Document;
use turbo_analysis::export::{DocumentGraph, LayerRecord, StatusRecord};

use crate::api::TURBO_E_BUNDLE_INTEGRITY;
use crate::proto::search::IndexDocumentRequest;
use crate::search::graph_text::SHOWN_ID_BYTES;
use crate::search::retry_tests::{doc, send, server_with_index};
use crate::search::snapshot::{decode_snapshot, encode_snapshot, load_index_from_dir, persist_index_to_dir};

const SOURCE: &str = "Alpha one. Beta two.";

fn graph_of(text: &str) -> Vec<u8> {
    turbo_analysis::export::export(&Document::new(text), crate::results::document::codecs())
        .unwrap()
        .to_bytes()
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn snapshot_retains_valid_graph_and_text_pairings() {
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
    let encoded = encode_snapshot(&ix.read().unwrap());
    let decoded = decode_snapshot(&encoded).unwrap();
    assert_eq!(decoded.docs.len(), 3);
    assert_eq!(decoded.docs[0].text, SOURCE);
    assert_eq!(decoded.docs[1].text, SOURCE);
    assert_eq!(decoded.docs[2].text, "Plain text without graph.");
    assert!(decoded.docs[2].graph.is_empty());

    let dir = std::env::temp_dir().join(format!("turboembed-graph-text-valid-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let outcome = persist_index_to_dir(&ix.read().unwrap(), &dir, "valid.snap")
        .and_then(|_| load_index_from_dir(&dir, "valid.snap", None, true));
    std::fs::remove_dir_all(&dir).unwrap();
    let reloaded = outcome.unwrap();
    assert_eq!(reloaded.docs.len(), 3);
    assert_eq!(reloaded.docs[1].text, SOURCE);

    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn snapshot_refuses_mismatched_retained_text_and_graph() {
    let (srv, mut client) = server_with_index("z").await;
    send(&mut client, vec![IndexDocumentRequest { graph: graph_of(SOURCE), ..doc("z", "doc-1", SOURCE) }])
        .await
        .unwrap();

    let (_, ix) = srv.search_registry.resolve_index("z").unwrap();
    let original = encode_snapshot(&ix.read().unwrap());

    for (label, replacement) in [
        ("other", "The quick brown fox jumps over the lazy dog today."),
        ("short", "tiny"),
        ("longer", "Alpha one. Beta two. Gamma three."),
        ("case", "alpha one. beta two."),
        ("empty", ""),
    ] {
        let mut tampered = decode_snapshot(&original).unwrap();
        tampered.docs[0].text = replacement.to_owned();
        let bytes = encode_snapshot(&tampered);

        let err = decode_snapshot(&bytes).err().unwrap_or_else(|| panic!("{label}: tampered snapshot must be refused"));
        assert_eq!(err.code, TURBO_E_BUNDLE_INTEGRITY, "{label}: {err:?}");
        assert!(err.message.contains("snapshot document 1 (doc_id `doc-1`): text"), "{label}: {}", err.message);
        assert!(err.message.contains("not the source text of graph"), "{label}: {}", err.message);

        let dir = std::env::temp_dir().join(format!("turboembed-graph-text-{label}-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("tampered.snap"), &bytes).unwrap();
        let disk_err = load_index_from_dir(&dir, "tampered.snap", None, true)
            .err()
            .unwrap_or_else(|| panic!("{label}: disk load of tampered snapshot must be refused"));
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(disk_err.code, TURBO_E_BUNDLE_INTEGRITY, "{label}: {disk_err:?}");
    }

    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn snapshot_refuses_mismatched_or_corrupt_graph_bytes() {
    let (srv, mut client) = server_with_index("z").await;
    send(&mut client, vec![IndexDocumentRequest { graph: graph_of(SOURCE), ..doc("z", "doc-1", SOURCE) }])
        .await
        .unwrap();

    let (_, ix) = srv.search_registry.resolve_index("z").unwrap();
    let original = encode_snapshot(&ix.read().unwrap());

    let mut wrong_graph = decode_snapshot(&original).unwrap();
    wrong_graph.docs[0].graph = graph_of("Completely unrelated document source text.");
    let err = decode_snapshot(&encode_snapshot(&wrong_graph)).err().expect("mismatched graph bytes must be refused");
    assert_eq!(err.code, TURBO_E_BUNDLE_INTEGRITY, "{err:?}");
    assert!(err.message.contains("not the source text of graph"), "{}", err.message);

    let mut corrupt_graph = decode_snapshot(&original).unwrap();
    corrupt_graph.docs[0].graph = b"not-a-graph".to_vec();
    let err = decode_snapshot(&encode_snapshot(&corrupt_graph)).err().expect("corrupt graph bytes must be refused");
    assert_eq!(err.code, TURBO_E_BUNDLE_INTEGRITY, "{err:?}");
    assert!(err.message.contains("invalid DocumentGraph"), "{}", err.message);

    // Sanity check tonic mapping keeps InvalidArgument on ingest intact.
    let err = send(&mut client, vec![IndexDocumentRequest { graph: graph_of(SOURCE), ..doc("z", "bad", "tiny") }])
        .await
        .unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);

    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn snapshot_graph_mismatch_bounds_long_doc_id_and_reports_position() {
    let (srv, mut client) = server_with_index("z").await;
    let long_id = "\u{e9}".repeat(10 * 1024);
    send(
        &mut client,
        vec![
            IndexDocumentRequest { graph: graph_of(SOURCE), ..doc("z", "valid", SOURCE) },
            IndexDocumentRequest { graph: graph_of(SOURCE), ..doc("z", &long_id, SOURCE) },
        ],
    )
    .await
    .unwrap();

    let (_, ix) = srv.search_registry.resolve_index("z").unwrap();
    let mut tampered = decode_snapshot(&encode_snapshot(&ix.read().unwrap())).unwrap();
    tampered.docs[1].text = "Different body.".to_owned();

    let err = decode_snapshot(&encode_snapshot(&tampered)).err().expect("tampered second document must be refused");
    assert_eq!(err.code, TURBO_E_BUNDLE_INTEGRITY, "{err:?}");
    let cut = &long_id[..SHOWN_ID_BYTES];
    assert!(
        err.message.contains(&format!("snapshot document 2 (doc_id `{cut}... (20480 bytes)`): text")),
        "{}",
        err.message
    );
    assert!(err.message.len() < 1024, "{}", err.message.len());

    srv.stop().await;
}

#[test]
fn snapshot_checks_source_text_before_importing_graph() {
    use crate::search::graph_text::validate_snapshot_graph;

    let mut graph = DocumentGraph::from_bytes(&graph_of(SOURCE)).unwrap();
    graph.layers.push(LayerRecord {
        layer: "unknown-test-layer".into(),
        instance: String::new(),
        schema: 0,
        len: 0,
        status: StatusRecord::Complete,
        provenance: graph.views[0].provenance.clone(),
        body: Some(Vec::new()),
    });
    let bytes = graph.to_bytes().unwrap();

    let mismatch = validate_snapshot_graph("doc-1", 1, "Different body.", &bytes, true).unwrap_err();
    assert_eq!(mismatch.code, TURBO_E_BUNDLE_INTEGRITY);
    assert!(mismatch.message.contains("not the source text of graph"), "{}", mismatch.message);

    let invalid = validate_snapshot_graph("doc-1", 1, SOURCE, &bytes, true).unwrap_err();
    assert_eq!(invalid.code, TURBO_E_BUNDLE_INTEGRITY);
    assert!(invalid.message.contains("DocumentGraph import failed"), "{}", invalid.message);
    assert!(invalid.message.contains("unknown-test-layer"), "{}", invalid.message);
}
