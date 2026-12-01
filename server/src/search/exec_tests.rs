//! Search writes check deadlines before committing and keep the previous
//! index on a compile error. Corpus training does not wait on a held
//! embed session (#2614).

use std::sync::mpsc;
use std::time::Duration;

use prost::Message;

use crate::api::{Failure, TURBO_E_BUSY};
use crate::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use crate::deadline::Deadline;
use crate::proto::result::CapabilitiesRequest;
use crate::proto::result::analysis_service_client::AnalysisServiceClient;
use crate::proto::search::turbo_search_service_client::TurboSearchServiceClient;
use crate::proto::search::*;
use crate::search::ingest::stage_document;
use crate::search::registry::{CompiledDense, HybridIndex};
use crate::search::service::write_reply;
use crate::{Serve, Server};

/// Long past the deadline: the lock holder lets go only after it.
const HELD: Duration = Duration::from_millis(900);
const TIMEOUT: &str = "200m";

/// One gRPC call over raw h2 with `grpc-timeout`, answering its `grpc-status`.
async fn call_status<M: Message>(server: &Server, path: &str, msg: M, timeout_hdr: &str) -> String {
    let socket = tokio::net::TcpStream::connect(server.local_addr()).await.unwrap();
    let (mut sender, conn) = h2::client::handshake(socket).await.unwrap();
    let conn = tokio::spawn(conn);
    let request = tonic::codegen::http::Request::builder()
        .method("POST")
        .uri(format!("http://{}{path}", server.local_addr()))
        .header("content-type", "application/grpc")
        .header("te", "trailers")
        .header("grpc-timeout", timeout_hdr)
        .body(())
        .unwrap();
    let encoded = msg.encode_to_vec();
    let mut frame = vec![0];
    frame.extend_from_slice(&u32::try_from(encoded.len()).unwrap().to_be_bytes());
    frame.extend_from_slice(&encoded);
    let (response, mut body) = sender.send_request(request, false).unwrap();
    body.send_data(frame.into(), true).unwrap();
    let resp = tokio::time::timeout(Duration::from_secs(10), response).await.unwrap().unwrap();
    let mut status = resp.headers().get("grpc-status").map(|v| v.to_str().unwrap().to_owned());
    let mut resp_body = resp.into_body();
    if status.is_none() {
        while let Some(Ok(_)) = resp_body.data().await {}
    }
    if status.is_none()
        && let Ok(Some(trailers)) = resp_body.trailers().await
    {
        status = trailers.get("grpc-status").map(|v| v.to_str().unwrap().to_owned());
    }
    conn.abort();
    status.expect("server returned grpc-status")
}

/// Runs `hold` on another thread and returns once it reports, through the
/// sender it is given, that it holds its lock; it keeps the lock until
/// [`HELD`] has passed.
fn hold_for<F: FnOnce(mpsc::Sender<()>) + Send + 'static>(hold: F) -> std::thread::JoinHandle<()> {
    let (taken, wait) = mpsc::channel();
    let t = std::thread::spawn(move || hold(taken));
    wait.recv().expect("the holder takes its lock");
    t
}

fn space() -> SpaceSpec {
    SpaceSpec {
        model: Some(ModelIdentity {
            id: "turbo/test-commit-space".into(),
            revision: "v1".into(),
            sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
        }),
        dim: 8,
        normalization: NormalizationMode::Unit as i32,
    }
}

async fn server_with_index(name: &str) -> Server {
    let srv = Server::start("127.0.0.1:0".parse().unwrap(), vec![tiny_embed()], MAX, Serve::default()).await.unwrap();
    let mut client = TurboSearchServiceClient::connect(format!("http://{}", srv.local_addr())).await.unwrap();
    let spec = IndexSpec {
        index_name: name.into(),
        space: Some(space()),
        metric: DistanceMetric::Cosine as i32,
        storage: VectorStorageKind::FlatF32 as i32,
        chunk_budget_tokens: 64,
        ..Default::default()
    };
    client.create_index(CreateIndexRequest { spec: Some(spec), load_from_path: String::new() }).await.unwrap();
    srv
}

fn doc(index: &str, id: &str) -> IndexDocumentRequest {
    IndexDocumentRequest {
        index_name: index.into(),
        doc_id: id.into(),
        text: "alpha beta gamma delta committed text".into(),
        ..Default::default()
    }
}

fn doc_count(srv: &Server, index: &str) -> usize {
    let (_, ix) = srv.search_registry.resolve_index(index).unwrap();
    ix.read().unwrap().docs.len()
}

fn chunk_doc(index: &str, id: &str, text: &str, dense: Vec<f32>, token: Vec<f32>) -> IndexDocumentRequest {
    IndexDocumentRequest {
        index_name: index.into(),
        doc_id: id.into(),
        text: text.into(),
        chunks: vec![ChunkInput {
            span_end: text.len() as u32,
            dense_vector: dense,
            token_vectors: vec![TokenVectorInput { values: token, ..Default::default() }],
            ..Default::default()
        }],
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn index_documents_compile_error_leaves_the_previous_index_intact() {
    const INDEX: &str = "atomic-append";
    let srv = server_with_index(INDEX).await;
    let mut client = TurboSearchServiceClient::connect(format!("http://{}", srv.local_addr())).await.unwrap();
    let mut seed = vec![0.0; 8];
    seed[0] = 1.0;
    let mut next = vec![0.0; 8];
    next[1] = 1.0;
    client
        .index_documents(tokio_stream::iter([chunk_doc(INDEX, "seed", "quartz quartz", seed.clone(), seed.clone())]))
        .await
        .unwrap();
    let (_, lock) = srv.search_registry.resolve_index(INDEX).unwrap();
    let (bm25, seen_terms, term_df) = {
        let ix = lock.read().unwrap();
        (ix.bm25.clone(), ix.seen_terms.clone(), ix.term_df.clone())
    };

    // Right dimension and all values finite, but not a unit vector. A
    // late-interaction validation error occurs after dense compilation;
    // also verify a dense validation error leaves previously compiled state.
    let mut not_unit = next.clone();
    not_unit[1] = 2.0;
    for (dense, token) in [(next.clone(), not_unit.clone()), (not_unit, next.clone())] {
        let batch = [
            chunk_doc(INDEX, "not-written", "topaz", next.clone(), next.clone()),
            chunk_doc(INDEX, "invalid", "beryl", dense, token),
        ];
        let err = client.index_documents(tokio_stream::iter(batch)).await.unwrap_err();
        assert_eq!(err.code(), tonic::Code::InvalidArgument, "{err}");
        assert!(err.message().contains("unit"), "{err}");
        let ix = lock.read().unwrap();
        assert_eq!(ix.bm25, bm25, "the compiled lexical index must not change");
        let CompiledDense::Flat(dense) = &ix.dense else { panic!("expected the original flat dense index") };
        assert_eq!(dense.len(), 1);
        assert_eq!(dense.meta(0), &0);
        assert_eq!(dense.row(0), seed);
        let tokens = ix.token_index.as_ref().unwrap();
        assert_eq!(tokens.len(), 1);
        assert_eq!(tokens.meta(0), &0);
        assert_eq!(tokens.token(0, 0), Some(seed.as_slice()));
        assert_eq!(ix.token_candidates, [0]);
        assert_eq!(ix.seen_terms, seen_terms);
        assert_eq!(ix.term_df, term_df);
        assert_eq!(ix.docs.iter().map(|d| d.doc_id.as_str()).collect::<Vec<_>>(), ["seed"]);
        assert_eq!(ix.chunks.iter().map(|c| c.chunk_id.as_str()).collect::<Vec<_>>(), ["seed#0"]);
    }

    let added = client
        .index_documents(tokio_stream::iter([chunk_doc(INDEX, "next", "topaz", next.clone(), next.clone())]))
        .await
        .unwrap()
        .into_inner();
    assert_eq!((added.indexed_documents, added.indexed_chunks), (1, 1));
    {
        let ix = lock.read().unwrap();
        assert_eq!(ix.docs.iter().map(|d| d.doc_id.as_str()).collect::<Vec<_>>(), ["seed", "next"]);
        assert_eq!(ix.chunks.iter().map(|c| c.chunk_id.as_str()).collect::<Vec<_>>(), ["seed#0", "next#0"]);
        assert_eq!(ix.bm25.rows(), 2);
        assert_eq!(ix.bm25.postings("quartz"), &[(0, 2)]);
        assert_eq!(ix.bm25.postings("topaz"), &[(1, 1)]);
        assert!(ix.bm25.postings("beryl").is_empty());
        assert_eq!(ix.term_df.get("topaz"), Some(&1));
        let CompiledDense::Flat(dense) = &ix.dense else { panic!("expected the flat dense index") };
        assert_eq!(dense.len(), 2);
        assert_eq!(dense.meta(1), &1);
        assert_eq!(dense.row(1), next);
        let tokens = ix.token_index.as_ref().unwrap();
        assert_eq!(tokens.len(), 2);
        assert_eq!(tokens.meta(1), &1);
        assert_eq!(tokens.token(1, 0), Some(next.as_slice()));
        assert_eq!(ix.token_candidates, [0, 1]);
    }
    srv.stop().await;
}

const INDEX_DOCUMENTS: &str = "/turbo.search.v1.TurboSearchService/IndexDocuments";
const REINDEX: &str = "/turbo.search.v1.TurboSearchService/Reindex";

#[test]
fn a_write_that_committed_is_not_answered_deadline_exceeded() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let expired = rt.block_on(async {
        let d = Deadline::with_timeout(Duration::from_millis(1));
        tokio::time::sleep(Duration::from_millis(5)).await;
        d
    });
    assert!(expired.is_expired());
    let ok = write_reply(Ok(7u32), &expired).expect("a committed write answers with its result");
    assert_eq!(ok.into_inner(), 7);
    let failed = write_reply::<u32>(Err(Failure::new(TURBO_E_BUSY, 0, "held")), &expired).unwrap_err();
    assert_eq!(failed.code(), tonic::Code::DeadlineExceeded);
    let live = write_reply::<u32>(Err(Failure::new(TURBO_E_BUSY, 0, "held")), &Deadline::none()).unwrap_err();
    assert_eq!(live.code(), tonic::Code::Unavailable);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn index_documents_past_its_deadline_before_commit_writes_nothing() {
    let srv = server_with_index("commit-late").await;
    // The commit waits for the index's write lock until the deadline passed.
    let (_, ix) = srv.search_registry.resolve_index("commit-late").unwrap();
    let holder = hold_for(move |taken| {
        let _ix = ix.read().unwrap();
        taken.send(()).unwrap();
        std::thread::sleep(HELD);
    });
    let status = call_status(&srv, INDEX_DOCUMENTS, doc("commit-late", "d1"), TIMEOUT).await;
    holder.join().unwrap();
    assert_eq!(status, "4", "DEADLINE_EXCEEDED");
    // Let a commit that was not stopped finish before looking.
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(doc_count(&srv, "commit-late"), 0, "a call answered DEADLINE_EXCEEDED must not have written");
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reindex_past_its_deadline_before_publish_creates_nothing() {
    let srv = server_with_index("src").await;
    let mut client = TurboSearchServiceClient::connect(format!("http://{}", srv.local_addr())).await.unwrap();
    client.index_documents(tokio_stream::iter(vec![doc("src", "d1")])).await.unwrap();
    // The publish waits for the registry's index writer until the deadline
    // passed.
    let reg = srv.search_registry.clone();
    let holder = hold_for(move |taken| {
        let _indexes = reg.indexes.read().unwrap();
        taken.send(()).unwrap();
        std::thread::sleep(HELD);
    });
    let req = ReindexRequest {
        source_index: "src".into(),
        target_spec: Some(IndexSpec {
            index_name: "dst".into(),
            space: Some(space()),
            metric: DistanceMetric::Cosine as i32,
            storage: VectorStorageKind::FlatF32 as i32,
            chunk_budget_tokens: 64,
            ..Default::default()
        }),
        swap_alias: "live".into(),
    };
    let status = call_status(&srv, REINDEX, req, TIMEOUT).await;
    holder.join().unwrap();
    assert_eq!(status, "4", "DEADLINE_EXCEEDED");
    tokio::time::sleep(Duration::from_millis(300)).await;
    let reg = &srv.search_registry;
    assert!(reg.resolve_index("dst").is_err(), "a reindex answered DEADLINE_EXCEEDED must not publish its target");
    assert!(reg.resolve_index("live").is_err(), "nor swap its alias");
    srv.stop().await;
}

fn cpu() -> u32 {
    let rt = crate::api::Runtime::create().unwrap();
    (0..16).find(|&i| rt.device_info(i).map(|d| d.kind == turbo::TURBO_DEVICE_CPU).unwrap_or(false)).expect("a CPU")
}

/// The tiny embed bundle on the CPU with one session.
pub(super) fn tiny_embed() -> ModelConfig {
    let tiny = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/tiny-bert-bundle");
    ModelConfig {
        bundle: tiny.to_str().unwrap().into(),
        name: Some("tiny-embed".into()),
        device: Device::Index(cpu()),
        precision: 0,
        max_batch: 2,
        max_seq: 0,
        sessions: 1,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn training_staging_fails_busy_instead_of_parking_on_a_held_session() {
    let srv = Server::start("127.0.0.1:0".parse().unwrap(), vec![tiny_embed()], MAX, Serve::default()).await.unwrap();
    srv.load().await.unwrap();
    let mut analysis = AnalysisServiceClient::connect(format!("http://{}", srv.local_addr())).await.unwrap();
    let caps = analysis.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    let cap = caps.bundles.iter().find(|b| b.name == "tiny-embed").unwrap();
    let m = cap.model.as_ref().unwrap();
    let spec = IndexSpec {
        index_name: "trained".into(),
        space: Some(SpaceSpec {
            model: Some(ModelIdentity { id: m.id.clone(), revision: m.revision.clone(), sha256: m.sha256.clone() }),
            dim: cap.widths[0],
            normalization: NormalizationMode::Unit as i32,
        }),
        metric: DistanceMetric::Cosine as i32,
        storage: VectorStorageKind::FlatF32 as i32,
        embed_bundle: "tiny-embed".into(),
        chunk_budget_tokens: 64,
        ..Default::default()
    };
    let index = HybridIndex::empty(&srv.state, spec).unwrap();
    let held = srv.hold("tiny-embed").unwrap();
    let state = srv.state.clone();
    let staging = tokio::task::spawn_blocking(move || {
        let req = IndexDocumentRequest { doc_id: "d1".into(), text: "alpha beta gamma".into(), ..Default::default() };
        stage_document(&index, &state, req).map(|_| ())
    });
    let out = tokio::time::timeout(Duration::from_secs(10), staging).await;
    drop(held);
    let out = out.expect("staging must not park on a held session").unwrap();
    assert_eq!(out.unwrap_err().code, TURBO_E_BUSY);
    srv.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 3)]
async fn search_resolves_an_alias_while_its_target_is_repointed() {
    let (srv, mut client) = crate::search::retry_tests::server_with_index("src").await;
    client
        .create_index(CreateIndexRequest {
            spec: Some(crate::search::retry_tests::spec("dst", 64)),
            load_from_path: String::new(),
        })
        .await
        .unwrap();
    client.set_alias(SetAliasRequest { alias: "live".into(), index_name: "src".into() }).await.unwrap();

    let registry = &srv.search_registry;
    let (search, index_guard_held) = {
        let mut aliases = registry.aliases.write().unwrap();
        let mut reader = client.clone();
        let search = tokio::spawn(async move {
            reader.search(SearchRequest { index_name: "live".into(), ..Default::default() }).await
        });
        // The alias writer parks Search before it can read the binding.
        // Each probe lets go of the index writer before it waits: held
        // through the wait, it keeps Search out of the very lock the
        // probe waits to see it in.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let held = loop {
            match registry.indexes.try_write().map(drop) {
                Err(std::sync::TryLockError::WouldBlock) => break true,
                Err(e) => panic!("index registry lock failed: {e}"),
                Ok(()) if std::time::Instant::now() >= deadline => break false,
                Ok(()) => std::thread::sleep(Duration::from_millis(1)),
            }
        };
        aliases.insert("live".into(), "dst".into());
        (search, held)
    };
    client.delete_index(DeleteIndexRequest { index_name: "src".into() }).await.unwrap();
    let resolved = search.await.unwrap().unwrap().into_inner().resolved_index;
    srv.stop().await;

    assert_eq!(resolved, "dst");
    assert!(index_guard_held, "Search must hold the index registry read guard when it reads the alias");
}
