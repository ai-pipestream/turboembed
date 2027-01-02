//! Bounds of the edge listener's timers: a request head has 10 seconds,
//! on a new connection and between keep-alive requests, and that timer
//! does not cover a body whose head already arrived. A slow body, a body
//! over the limit, and a missing token stay on their own connection.
//! Stopping closes the listening socket before requests in flight drain.

use std::io::ErrorKind;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use turbo_kserve::AuthConfig;

use crate::json_edge::guards::counted;
use crate::json_edge::http::{JSON, Reply, call, get};
use crate::json_edge::kserve::*;
use crate::json_edge::{EMBEDDINGS, MODELS, serve_edge, tiny_edge};

const MODEL_INFER: &str = "inference.GRPCInferenceService/ModelInfer";
const CAPABILITIES: &str = "turbo.result.v1.AnalysisService/Capabilities";

fn hello() -> Value {
    json!({ "model": NAME, "input": "hello world" })
}

async fn settle() {
    for _ in 0..50 {
        tokio::task::yield_now().await;
    }
}

/// Reads one HTTP/1.1 response that carries `Content-Length`, leaving any
/// later bytes on the connection.
pub(crate) async fn read_one<S: AsyncRead + Unpin>(stream: &mut S) -> Reply {
    let mut raw = Vec::new();
    let mut tmp = [0u8; 2048];
    let header_end = loop {
        let n = stream.read(&mut tmp).await.unwrap_or_else(|e| panic!("reading a response: {e}"));
        assert!(n > 0, "connection closed before a response");
        raw.extend_from_slice(&tmp[..n]);
        if let Some(split) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break split + 4;
        }
    };
    let head = std::str::from_utf8(&raw[..header_end - 4]).expect("response head is utf-8");
    let mut lines = head.split("\r\n");
    let status: u16 = lines
        .next()
        .and_then(|l| l.strip_prefix("HTTP/1.1 "))
        .and_then(|l| l.get(..3))
        .and_then(|l| l.parse().ok())
        .unwrap_or_else(|| panic!("not an HTTP status line: {head}"));
    let headers: Vec<(String, String)> =
        lines.filter_map(|l| l.split_once(':')).map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned())).collect();
    let len: usize = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, v)| v.parse().ok())
        .unwrap_or_else(|| panic!("response has no content-length: {head}"));
    while raw.len() < header_end + len {
        let n = stream.read(&mut tmp).await.unwrap_or_else(|e| panic!("reading a body: {e}"));
        assert!(n > 0, "connection closed mid-body");
        raw.extend_from_slice(&tmp[..n]);
    }
    assert_eq!(raw.len(), header_end + len, "bytes past content-length");
    Reply { status, headers, body: raw[header_end..].to_vec() }
}

fn expect_open(stream: &TcpStream) {
    let mut buf = [0u8; 8];
    match stream.try_read(&mut buf) {
        Err(e) if e.kind() == ErrorKind::WouldBlock => {}
        other => panic!("expected the connection to still be open, got {other:?}"),
    }
}

async fn expect_closed(stream: &mut TcpStream) {
    settle().await;
    let mut buf = [0u8; 128];
    match stream.try_read(&mut buf) {
        Ok(0) => {}
        Err(e) if e.kind() == ErrorKind::ConnectionReset => {}
        Err(e) if e.kind() == ErrorKind::WouldBlock => {
            let n = stream.read(&mut buf).await.expect("read after the head timer");
            assert_eq!(n, 0, "expected the listener to close, got {n} bytes");
        }
        Ok(n) => panic!("expected the listener to close, got {n} bytes: {}", String::from_utf8_lossy(&buf[..n])),
        Err(e) => panic!("{e}"),
    }
}

fn models_head(rest: &str) -> String {
    format!("GET {MODELS} HTTP/1.1\r\nHost: 127.0.0.1\r\n{rest}")
}

/// A head that finishes inside 10 seconds is served. One that is still
/// unfinished after 10 seconds is closed, and it is still open at 9 seconds.
#[tokio::test]
async fn a_request_head_inside_the_window_is_served_and_past_it_is_closed() {
    let (s, _c, addr) = tiny_edge(1).await;
    assert_eq!(get(addr, MODELS).await.status, 200, "a head that arrives at once is served");

    tokio::time::pause();
    let mut inside = TcpStream::connect(addr).await.unwrap();
    inside.write_all(b"GET /v1/models HTTP/1.1\r\nHost: ").await.unwrap();
    inside.flush().await.unwrap();
    settle().await;
    tokio::time::advance(Duration::from_secs(9)).await;
    settle().await;
    expect_open(&inside);
    inside.write_all(b"127.0.0.1\r\n\r\n").await.unwrap();
    inside.flush().await.unwrap();
    let reply = read_one(&mut inside).await;
    assert_eq!(reply.status, 200, "a head completed inside 10 seconds is served");

    let mut late = TcpStream::connect(addr).await.unwrap();
    late.write_all(b"GET /v1/models HTTP/1.1\r\nHost: loc").await.unwrap();
    late.flush().await.unwrap();
    settle().await;
    expect_open(&late);
    tokio::time::advance(Duration::from_secs(9)).await;
    settle().await;
    expect_open(&late);
    tokio::time::advance(Duration::from_secs(2)).await;
    expect_closed(&mut late).await;

    tokio::time::resume();
    assert_eq!(get(addr, MODELS).await.status, 200, "the listener still accepts after a head timeout");
    s.stop().await;
}

/// Idle keep-alive uses the same head timer. A second request inside the
/// window is served, and silence after the window closes the connection.
#[tokio::test]
async fn a_second_kept_alive_request_works_until_the_idle_timer() {
    let (s, _c, addr) = tiny_edge(1).await;
    tokio::time::pause();
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let head = models_head("\r\n");
    stream.write_all(head.as_bytes()).await.unwrap();
    stream.flush().await.unwrap();
    let first = read_one(&mut stream).await;
    assert_eq!(first.status, 200);
    assert_ne!(first.header("connection").unwrap_or("").to_ascii_lowercase(), "close");

    settle().await;
    tokio::time::advance(Duration::from_secs(9)).await;
    settle().await;
    expect_open(&stream);
    stream.write_all(head.as_bytes()).await.unwrap();
    stream.flush().await.unwrap();
    let second = read_one(&mut stream).await;
    assert_eq!(second.status, 200, "a second request inside the idle window is served");

    settle().await;
    tokio::time::advance(Duration::from_secs(11)).await;
    expect_closed(&mut stream).await;
    s.stop().await;
}

/// Once the head has arrived the 10 second timer is done. A body that
/// pauses for longer than that, and less than the 30 second body idle
/// timer, is still answered.
#[tokio::test]
async fn a_slow_body_is_not_cut_by_the_head_timer() {
    let (s, _c, addr) = tiny_edge(1).await;
    let body = hello().to_string();
    let head = format!(
        "POST {EMBEDDINGS} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    tokio::time::pause();
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(head.as_bytes()).await.unwrap();
    let cut = body.len() / 2;
    stream.write_all(&body.as_bytes()[..cut]).await.unwrap();
    stream.flush().await.unwrap();
    settle().await;
    tokio::time::advance(Duration::from_secs(11)).await;
    settle().await;
    expect_open(&stream);
    stream.write_all(&body.as_bytes()[cut..]).await.unwrap();
    stream.flush().await.unwrap();
    let reply = read_one(&mut stream).await;
    assert_eq!(reply.status, 200, "a body slower than the head timer is served");
    assert_eq!(counted(&s, MODEL_INFER, "OK"), 1);
    s.stop().await;
}

/// The accept loop only accepts. A half-sent body, a body over the limit,
/// and a missing token each leave the next client able to get an answer.
#[tokio::test]
async fn a_slow_body_an_oversize_body_and_a_missing_token_do_not_stall_accept() {
    let (s, _c, addr) = serve_edge(vec![model(&tiny(), 1)], 4096, Serve::default()).await;
    let body = hello().to_string();
    let mut slow = TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST {EMBEDDINGS} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    slow.write_all(head.as_bytes()).await.unwrap();
    slow.write_all(&body.as_bytes()[..body.len() / 2]).await.unwrap();
    slow.flush().await.unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    let listed = tokio::time::timeout(Duration::from_secs(3), get(addr, MODELS))
        .await
        .expect("accept loop stalled behind a slow body");
    assert_eq!(listed.status, 200);

    let mut big = TcpStream::connect(addr).await.unwrap();
    big.write_all(
        b"POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n",
    )
    .await
    .unwrap();
    big.write_all(b"5\r\nhello\r\n").await.unwrap();
    big.flush().await.unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    let listed = tokio::time::timeout(Duration::from_secs(3), get(addr, MODELS))
        .await
        .expect("accept loop stalled behind a chunked body");
    assert_eq!(listed.status, 200);
    let chunk = vec![b'y'; 5000];
    let _ = big.write_all(format!("{:x}\r\n", chunk.len()).as_bytes()).await;
    let _ = big.write_all(&chunk).await;
    let _ = big.write_all(b"\r\n").await;
    let _ = big.flush().await;
    let refused = tokio::time::timeout(Duration::from_secs(3), read_one(&mut big))
        .await
        .expect("oversize body was not answered")
        .status;
    assert_eq!(refused, 413);
    assert_eq!(get(addr, MODELS).await.status, 200, "accept continues after an oversize body");
    s.stop().await;

    let auth = AuthConfig::from_tokens(["read-token"], ["admin-token"]).unwrap();
    let (s, _c, addr) = serve_edge(vec![model(&tiny(), 1)], MAX, Serve { auth: Some(auth), ..Serve::default() }).await;
    let mut bare = TcpStream::connect(addr).await.unwrap();
    bare.write_all(b"GET /v1/nowhere HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").await.unwrap();
    bare.flush().await.unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    let authed = [("authorization", "Bearer read-token")];
    let listed = tokio::time::timeout(Duration::from_secs(3), call(addr, "GET", MODELS, &authed, None))
        .await
        .expect("accept loop stalled behind a missing token");
    assert_eq!(listed.status, 200);
    assert_eq!(read_one(&mut bare).await.status, 401);
    s.stop().await;
}

/// A missing token on a path that matches no route, a 404, and a 405 are
/// `_OTHER` and are not attributed to a real method. A missing token on
/// embeddings stays that call's UNAUTHENTICATED, as it does over gRPC, and
/// a successful embeddings or models call stays its own method.
#[tokio::test]
async fn unrouted_missing_tokens_are_other_and_routed_calls_keep_their_method() {
    let auth = AuthConfig::from_tokens(["read-token"], ["admin-token"]).unwrap();
    let (s, _c, addr) = serve_edge(vec![model(&tiny(), 1)], MAX, Serve { auth: Some(auth), ..Serve::default() }).await;
    let token = [("authorization", "Bearer read-token")];

    for i in 0..5 {
        let reply = call(addr, "GET", &format!("/v1/scan-{i}"), &[], None).await;
        assert_eq!(reply.status, 401);
    }
    assert_eq!(call(addr, "GET", EMBEDDINGS, &[], None).await.status, 401);
    assert_eq!(call(addr, "POST", MODELS, &[JSON], Some(b"{}")).await.status, 401);
    assert_eq!(call(addr, "GET", "/v1/no-such", &token, None).await.status, 404);
    assert_eq!(call(addr, "GET", EMBEDDINGS, &token, None).await.status, 405);

    let body = hello().to_string();
    let missing = call(addr, "POST", EMBEDDINGS, &[JSON], Some(body.as_bytes())).await;
    assert_eq!(missing.status, 401);
    let ok = call(addr, "POST", EMBEDDINGS, &[JSON, token[0]], Some(body.as_bytes())).await;
    assert_eq!(ok.status, 200);
    assert_eq!(call(addr, "GET", MODELS, &token, None).await.status, 200);

    assert_eq!(counted(&s, "_OTHER", "UNAUTHENTICATED"), 7);
    assert_eq!(counted(&s, "_OTHER", "NOT_FOUND"), 1);
    assert_eq!(counted(&s, "_OTHER", "UNIMPLEMENTED"), 1);
    assert_eq!(counted(&s, MODEL_INFER, "UNAUTHENTICATED"), 1);
    assert_eq!(counted(&s, MODEL_INFER, "OK"), 1);
    assert_eq!(counted(&s, CAPABILITIES, "OK"), 1);
    assert!(!s.metrics().contains("scan-"), "invented paths leaked into metrics");
    s.stop().await;
}

/// Stopping closes the listening socket at once, as `axum::serve` did: a
/// new client is refused rather than left in the accept backlog while a
/// request already in flight finishes.
#[tokio::test]
async fn a_stopping_listener_refuses_new_connections_while_it_drains() {
    let (s, _c, addr) = tiny_edge(1).await;
    let body = hello().to_string();
    let head = format!(
        "POST {EMBEDDINGS} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    let (first, rest) = body.as_bytes().split_at(body.len() / 2);
    let mut in_flight = TcpStream::connect(addr).await.unwrap();
    in_flight.write_all(head.as_bytes()).await.unwrap();
    in_flight.write_all(first).await.unwrap();
    in_flight.flush().await.unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;

    let stopping = tokio::spawn(s.stop());
    tokio::time::sleep(Duration::from_millis(200)).await;
    let late = TcpStream::connect(addr).await.map(drop).map_err(|e| e.kind());
    assert_eq!(late, Err(ErrorKind::ConnectionRefused), "a stopping listener still took a connection");

    in_flight.write_all(rest).await.unwrap();
    in_flight.flush().await.unwrap();
    let reply = read_one(&mut in_flight).await;
    assert_eq!(reply.status, 200, "the request in flight is answered");
    stopping.await.unwrap();
}

/// Stopping does not wait out an idle keep-alive connection. The listener
/// closes it at once, not when its head timer would fire.
#[tokio::test]
async fn a_stopping_listener_closes_an_idle_kept_alive_connection_at_once() {
    let (s, _c, addr) = tiny_edge(1).await;
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(models_head("\r\n").as_bytes()).await.unwrap();
    stream.flush().await.unwrap();
    assert_eq!(read_one(&mut stream).await.status, 200);

    let started = std::time::Instant::now();
    s.stop().await;
    assert!(started.elapsed() < Duration::from_secs(3), "stop waited {:?} on an idle connection", started.elapsed());
    let mut rest = Vec::new();
    let closed = tokio::time::timeout(Duration::from_secs(3), stream.read_to_end(&mut rest)).await;
    assert!(matches!(closed, Ok(Ok(0))), "the idle connection stayed open: {closed:?}");
}
