//! A snapshot whose dense, quantized or token index names a chunk row
//! past its chunk table is refused on load, not left to panic a later
//! search (#3001).

use crate::api::TURBO_E_BUNDLE_INTEGRITY;
use crate::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use crate::proto::search::turbo_search_service_client::TurboSearchServiceClient;
use crate::proto::search::*;
use crate::search::exec_tests::tiny_embed;
use crate::search::retry_tests::spec;
use crate::search::snapshot::{decode_snapshot, encode_snapshot};
use crate::{Serve, Server};

/// Unit vector `i` of the test space's 8 dimensions.
fn unit(i: usize) -> Vec<f32> {
    let mut v = vec![0.0; 8];
    v[i] = 1.0;
    v
}

fn chunk_doc(index: &str, id: &str, text: &str, i: usize) -> IndexDocumentRequest {
    IndexDocumentRequest {
        index_name: index.into(),
        doc_id: id.into(),
        text: text.into(),
        chunks: vec![ChunkInput {
            span_end: text.len() as u32,
            dense_vector: unit(i),
            token_vectors: vec![TokenVectorInput { values: unit(i), ..Default::default() }],
            ..Default::default()
        }],
        ..Default::default()
    }
}

/// Every offset of `pat` in `bytes`.
fn offsets(bytes: &[u8], pat: &[u8]) -> Vec<usize> {
    (0..=bytes.len() - pat.len()).filter(|&i| bytes[i..i + pat.len()] == *pat).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_chunk_row_past_the_chunk_table_is_refused() {
    let srv = Server::start("127.0.0.1:0".parse().unwrap(), vec![tiny_embed()], MAX, Serve::default()).await.unwrap();
    let mut client = TurboSearchServiceClient::connect(format!("http://{}", srv.local_addr())).await.unwrap();
    let kinds = [(VectorStorageKind::FlatF32, 0), (VectorStorageKind::TurboQuant, 4)];
    for (storage, quant_bits) in kinds {
        let name = format!("rows-{}", storage as i32);
        let spec = IndexSpec { storage: storage as i32, quant_bits, ..spec(&name, 64) };
        client.create_index(CreateIndexRequest { spec: Some(spec), load_from_path: String::new() }).await.unwrap();
        let docs = [("a", "amber"), ("b", "basalt"), ("c", "cobalt")];
        let batch: Vec<_> = docs.iter().enumerate().map(|(i, (id, text))| chunk_doc(&name, id, text, i)).collect();
        client.index_documents(tokio_stream::iter(batch)).await.unwrap();
        let bytes = {
            let (_, lock) = srv.search_registry.resolve_index(&name).unwrap();
            encode_snapshot(&lock.read().unwrap())
        };
        assert!(decode_snapshot(&bytes).is_ok(), "{storage:?}");

        // The row lists: a count of 3, then rows 0, 1 and 2. One is the
        // dense (or quantized) meta and one the token candidates.
        let pat: Vec<u8> = [3u32, 0, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        let at = offsets(&bytes, &pat);
        assert_eq!(at.len(), 2, "{storage:?}: {at:?}");
        for (list, &start) in at.iter().enumerate() {
            for (slot, row) in [(1, 3u32), (3, 7), (2, u32::MAX)] {
                let mut bad = bytes.clone();
                bad[start + 4 * slot..start + 4 * slot + 4].copy_from_slice(&row.to_le_bytes());
                let e = decode_snapshot(&bad).err().unwrap_or_else(|| panic!("{storage:?} list {list} row {row}"));
                assert_eq!(e.code, TURBO_E_BUNDLE_INTEGRITY, "{storage:?} list {list}: {e:?}");
                assert!(e.message.contains("past the snapshot's 3 chunks"), "{storage:?} list {list}: {e:?}");
            }
        }
    }
    srv.stop().await;
}
