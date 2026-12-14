//! The external HTTP/JSON edge (`--http-listen`, docs/http-json.md)
//! against the server in-process: each route answers what the gRPC call
//! it adapts answers, bit for bit, and is held to that call's tokens,
//! limits, lanes and deadlines. The listener is off unless asked for.

// The fixtures' fingerprint helpers are for the release tests.
#[cfg(feature = "full")]
#[path = "json_edge/bounds.rs"]
mod bounds;
#[allow(dead_code)]
#[path = "pii_release/certs.rs"]
mod certs;
// The chunks and rerank routes answer only in the full build, so their
// tests (bounds, chunks, lanes, rerank) are full-only; the light build's
// answer for them is held in json_edge/light.rs.
#[cfg(feature = "full")]
#[path = "json_edge/chunks.rs"]
mod chunks;
#[path = "json_edge/cohere_embed.rs"]
mod cohere_embed;
#[path = "json_edge/cohere_one_run.rs"]
mod cohere_one_run;
#[path = "common/mod.rs"]
mod common;
#[path = "json_edge/guards.rs"]
mod guards;
#[path = "json_edge/http.rs"]
mod http;
#[path = "kserve/mod.rs"]
mod kserve;
#[cfg(feature = "full")]
#[path = "json_edge/lanes.rs"]
mod lanes;
#[cfg(not(feature = "full"))]
#[path = "json_edge/light.rs"]
mod light;
#[path = "json_edge/parity.rs"]
mod parity;
#[cfg(feature = "full")]
#[path = "json_edge/rerank.rs"]
mod rerank;
#[path = "json_edge/secure.rs"]
mod secure;
#[path = "json_edge/timeouts.rs"]
mod timeouts;

use std::net::SocketAddr;

use kserve::*;

pub const EMBEDDINGS: &str = turbo_kserve::edge::EMBEDDINGS;
pub const COHERE_EMBED: &str = turbo_kserve::edge::COHERE_EMBED;
pub const MODELS: &str = turbo_kserve::edge::MODELS;
pub const RERANK: &str = turbo_kserve::edge::RERANK;
pub const CHUNKS: &str = turbo_kserve::edge::CHUNKS;

/// The analysis service's client, connected where `s` answers gRPC.
pub async fn analysis(s: &Server) -> common::Analysis {
    let c = common::Analysis::connect(format!("http://{}", s.local_addr())).await.unwrap();
    c.max_decoding_message_size(MAX)
}

/// `serve` with the edge listening on a free loopback port.
pub fn edge(serve: Serve) -> Serve {
    Serve { http_listen: Some("127.0.0.1:0".parse().unwrap()), ..serve }
}

/// A server over `models` with the edge on, loaded, its gRPC client and
/// the edge's address.
pub async fn serve_edge(models: Vec<ModelConfig>, max: usize, serve: Serve) -> (Server, Client, SocketAddr) {
    let s = Server::start("127.0.0.1:0".parse().unwrap(), models, max, edge(serve)).await.unwrap();
    s.load().await.unwrap();
    let c = client(&s).await;
    let addr = s.http_addr().expect("the edge listens");
    (s, c, addr)
}

/// The tiny bundle with `sessions` sessions and the edge on.
pub async fn tiny_edge(sessions: u32) -> (Server, Client, SocketAddr) {
    serve_edge(vec![model(&tiny(), sessions)], MAX, Serve::default()).await
}

pub fn int_param(r: &ModelInferResponse, name: &str) -> i64 {
    match r.parameters.get(name).and_then(|p| p.parameter_choice.clone()) {
        Some(ParameterChoice::Int64Param(n)) => n,
        other => panic!("{name} is {other:?}"),
    }
}

/// The listener is off by default: a server not asked for it binds no
/// HTTP port and says so.
#[tokio::test]
async fn the_edge_is_off_unless_asked_for() {
    let (s, _c) = serve(1).await;
    assert_eq!(s.http_addr(), None);
    s.stop().await;
    assert_eq!(Serve::default().http_listen, None);
    let (s, _c, addr) = tiny_edge(1).await;
    assert_eq!(s.http_addr(), Some(addr));
    assert_ne!(addr, s.local_addr(), "the routes are not on the gRPC port");
    s.stop().await;
    // The listener stopped with the server.
    assert!(tokio::net::TcpStream::connect(addr).await.is_err());
}
