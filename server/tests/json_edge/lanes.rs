//! Omitted `x-turbo-priority` on `POST /v1/rerank` and `POST /v1/chunks`
//! (docs/http-json.md). A call that takes a session queues as
//! `interactive`. A call that takes none does not wait: an empty rerank
//! answers before the session ask, and chunks with `return_embeddings`
//! false never run the step that asks.

use std::net::SocketAddr;
use std::time::Duration;

use serde_json::json;
use tokio::task::JoinHandle;

use crate::json_edge::common::{BundleDir, make_rerank_bundle};
use crate::json_edge::http::{Reply, post};
use crate::json_edge::kserve::*;
use crate::json_edge::{CHUNKS, RERANK, serve_edge};

const RERANK_MODEL: &str = "rerank";

/// A server with one rerank session and one embedding session, the edge on.
async fn edge() -> (Server, SocketAddr, BundleDir) {
    let bundle = make_rerank_bundle("PAIR_BERT");
    let rerank = ModelConfig { name: Some(RERANK_MODEL.into()), ..model(&bundle.0, 1) };
    let (s, _c, addr) = serve_edge(vec![rerank, model(&tiny(), 1)], MAX, Serve::default()).await;
    (s, addr, bundle)
}

/// Polls until `model`'s lanes are `want`, or fails. `(interactive, bulk)`.
async fn lanes(s: &Server, model: &str, want: (usize, usize)) {
    for _ in 0..2000 {
        if s.priority_queue_depths(model).unwrap() == want {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("{model} lanes are {:?}, not {want:?}", s.priority_queue_depths(model).unwrap());
}

/// `call` answers while `model`'s only session stays held, and neither lane gains a waiter.
async fn answers_without_waiting(addr: SocketAddr, path: &str, body: serde_json::Value, s: &Server, model: &str) {
    let held = s.hold(model).unwrap();
    let reply = tokio::time::timeout(Duration::from_secs(20), post(addr, path, &body))
        .await
        .unwrap_or_else(|_| panic!("{path} waited for a session of {model}"));
    assert_eq!(reply.status, 200, "{path}: {}", String::from_utf8_lossy(&reply.body));
    assert_eq!(s.priority_queue_depths(model).unwrap(), (0, 0), "{path} queued while it should not wait");
    drop(held);
}

/// `call` sits in the interactive lane, not the bulk lane, until the session is freed.
async fn queues_interactive(addr: SocketAddr, path: &'static str, body: serde_json::Value, s: &Server, model: &str) {
    let held = s.hold(model).unwrap();
    let waiting: JoinHandle<Reply> = tokio::spawn(async move { post(addr, path, &body).await });
    lanes(s, model, (1, 0)).await;
    assert!(!waiting.is_finished(), "{path} finished without waiting in the interactive lane");
    drop(held);
    let reply = waiting.await.unwrap();
    assert_eq!(reply.status, 200, "{path}: {}", String::from_utf8_lossy(&reply.body));
    assert_eq!(s.priority_queue_depths(model).unwrap(), (0, 0));
}

/// With the header absent, a call that takes a session queues as interactive.
/// An empty rerank and chunks with `return_embeddings` false take no session,
/// so a held session does not make them wait.
#[tokio::test]
async fn an_omitted_priority_queues_interactive_only_when_the_call_waits() {
    let (s, addr, _bundle) = edge().await;

    let empty = json!({ "model": RERANK_MODEL, "query": "q", "documents": [] });
    answers_without_waiting(addr, RERANK, empty, &s, RERANK_MODEL).await;
    let documents = json!({ "model": RERANK_MODEL, "query": "q", "documents": ["a document about passwords"] });
    queues_interactive(addr, RERANK, documents, &s, RERANK_MODEL).await;

    let plain = json!({ "model": NAME, "text": "A short note.", "return_embeddings": false });
    answers_without_waiting(addr, CHUNKS, plain, &s, NAME).await;
    let embedded = json!({ "model": NAME, "text": "A short note.", "return_embeddings": true });
    queues_interactive(addr, CHUNKS, embedded, &s, NAME).await;

    s.stop().await;
}
