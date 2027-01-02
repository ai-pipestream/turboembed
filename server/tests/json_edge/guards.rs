//! A JSON request is held to what its gRPC call is held to: the same
//! bearer tokens, the same message limit, the same lanes and deadlines,
//! each refusal the call's own status under the HTTP status the page
//! gives it (docs/http-json.md, Errors).

use std::net::SocketAddr;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;
use turbo_kserve::AuthConfig;

use crate::json_edge::http::{self, JSON, Reply, call, get, post, post_with};
use crate::json_edge::kserve::*;
use crate::json_edge::{EMBEDDINGS, MODELS, edge, serve_edge, tiny_edge};

fn hello() -> Value {
    json!({ "model": NAME, "input": "hello world" })
}

/// `(status, type, code)` of a refusal.
pub fn refused_as(reply: &Reply) -> (u16, String, String) {
    let (kind, code, _) = reply.error();
    (reply.status, kind, code)
}

pub fn says(status: u16, kind: &str, code: &str) -> (u16, String, String) {
    (status, kind.into(), code.into())
}

/// How many `call`s the metrics counted under `code`.
pub fn counted(s: &Server, call: &str, code: &str) -> u64 {
    let line = format!(
        "turbo_kserve_rpc_requests_total{{rpc_system_name=\"grpc\",rpc_method=\"{call}\",rpc_status_code=\"{code}\"}} "
    );
    s.metrics().lines().find_map(|l| l.strip_prefix(&line)).map_or(0, |n| n.parse().unwrap())
}

const MODEL_INFER: &str = "inference.GRPCInferenceService/ModelInfer";
const CAPABILITIES: &str = "turbo.result.v1.AnalysisService/Capabilities";

/// The tokens that open ModelInfer over gRPC open the routes, and no
/// others: a missing or wrong token is the call's UNAUTHENTICATED as a
/// 401, on every path of the listener.
#[tokio::test]
async fn bearer_tokens_gate_the_routes_as_they_gate_grpc() {
    let auth = AuthConfig::from_tokens(["read-token"], ["admin-token"]).unwrap();
    let serve = Serve { auth: Some(auth), ..Serve::default() };
    let (s, mut c, addr) = serve_edge(vec![model(&tiny(), 1)], MAX, serve).await;
    for (token, opens) in
        [(None, false), (Some("wrong-token"), false), (Some("read-token"), true), (Some("admin-token"), true)]
    {
        let bearer = token.map(|t| format!("Bearer {t}"));
        let mut grpc = tonic::Request::new(texts(&["hello world"]));
        if let Some(b) = &bearer {
            grpc.metadata_mut().insert("authorization", b.parse().unwrap());
        }
        let grpc = c.model_infer(grpc).await;
        assert_eq!(grpc.is_ok(), opens, "gRPC with {token:?}");
        let headers: Vec<(&str, &str)> = bearer.iter().map(|b| ("authorization", b.as_str())).collect();
        let embed = post_with(addr, EMBEDDINGS, &headers, &hello()).await;
        let list = call(addr, "GET", MODELS, &headers, None).await;
        let unknown = call(addr, "GET", "/v1/nothing", &headers, None).await;
        let unsupported = post_with(addr, "/v1/chat/completions", &headers, &hello()).await;
        let audio = post_with(addr, "/v1/audio/transcriptions", &headers, &hello()).await;
        let wrong_method = call(addr, "GET", EMBEDDINGS, &headers, None).await;
        if opens {
            assert_eq!(
                (embed.status, list.status, unknown.status, unsupported.status, audio.status, wrong_method.status),
                (200, 200, 404, 501, 501, 405)
            );
            continue;
        }
        let status = grpc.unwrap_err();
        assert_eq!(status.code(), Code::Unauthenticated);
        for reply in [&embed, &list, &unknown, &unsupported, &audio, &wrong_method] {
            assert_eq!(refused_as(reply), says(401, "authentication_error", "UNAUTHENTICATED"), "{token:?}");
            assert_eq!(reply.header("www-authenticate"), Some("Bearer"));
            assert_eq!(reply.error().2, status.message());
        }
    }
    assert_eq!(counted(&s, MODEL_INFER, "UNAUTHENTICATED"), 4, "two over gRPC, two over JSON");
    // A request that makes no gRPC call is counted under the fixed label:
    // the unknown path, the two refused OpenAI routes and the wrong method.
    assert_eq!(counted(&s, "_OTHER", "UNAUTHENTICATED"), 8, "four requests per closed token");
    assert_eq!(counted(&s, "_OTHER", "NOT_FOUND"), 2, "the unknown path, per open token");
    assert_eq!(counted(&s, "_OTHER", "UNIMPLEMENTED"), 6, "two 501 routes and the 405, per open token");
    s.stop().await;
}

/// The body limit is gRPC's message limit: a request over it is that
/// call's RESOURCE_EXHAUSTED as a 413, whether its length is declared or
/// it arrives in chunks, and one under it is served.
#[tokio::test]
async fn a_body_over_the_message_limit_is_refused_as_grpc_refuses_it() {
    let (s, mut c, addr) = serve_edge(vec![model(&tiny(), 1)], 4096, Serve::default()).await;
    let big = "a ".repeat(4096);
    let grpc = refused(&mut c, texts(&[&big])).await;
    assert_eq!(grpc.code(), Code::ResourceExhausted);
    let body = json!({ "model": NAME, "input": big }).to_string();
    let reply = call(addr, "POST", EMBEDDINGS, &[JSON], Some(body.as_bytes())).await;
    assert_eq!(refused_as(&reply), says(413, "invalid_request_error", "RESOURCE_EXHAUSTED"));
    assert!(reply.error().2.contains("4096 bytes"), "{:?}", reply.error());

    // The same body in chunks, with no length to refuse it by up front.
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let head = http::head("POST", EMBEDDINGS, &[JSON, ("transfer-encoding", "chunked")], None);
    stream.write_all(head.as_bytes()).await.unwrap();
    for chunk in body.as_bytes().chunks(1000) {
        // The server may answer and close before the last chunk is written.
        let _ = stream.write_all(format!("{:x}\r\n", chunk.len()).as_bytes()).await;
        let _ = stream.write_all(chunk).await;
        let _ = stream.write_all(b"\r\n").await;
    }
    let _ = stream.write_all(b"0\r\n\r\n").await;
    let mut raw = Vec::new();
    let _ = tokio::io::AsyncReadExt::read_to_end(&mut stream, &mut raw).await;
    assert!(raw.starts_with(b"HTTP/1.1 413 "), "{}", String::from_utf8_lossy(&raw));

    let small = json!({ "model": NAME, "input": &big[..1000] });
    assert_eq!(post(addr, EMBEDDINGS, &small).await.status, 200);
    assert_eq!(counted(&s, MODEL_INFER, "RESOURCE_EXHAUSTED"), 3, "one over gRPC, two over JSON");
    s.stop().await;
}

/// What the edge or the call refuses is a 4xx with the OpenAI error
/// object, naming what was wrong; nothing is guessed or dropped.
#[tokio::test]
async fn refusals_are_the_calls_own_under_the_http_status_of_the_page() {
    let (s, mut c, addr) = tiny_edge(1).await;
    // Over the session's 64 rows: the call's TURBO_E_CAPACITY.
    let many = vec!["a"; 65];
    let grpc = refused(&mut c, texts(&many)).await;
    assert_eq!(refusal(&grpc), (Code::OutOfRange, 771, 0));
    let reply = post(addr, EMBEDDINGS, &json!({ "model": NAME, "input": many })).await;
    assert_eq!(refused_as(&reply), says(400, "invalid_request_error", "TURBO_E_CAPACITY"));
    assert_eq!(reply.error().2, grpc.message());

    let mut absent = texts(&["a"]);
    absent.model_name = "nope".into();
    let grpc = refused(&mut c, absent).await;
    assert_eq!(grpc.code(), Code::NotFound);
    let reply = post(addr, EMBEDDINGS, &json!({ "model": "nope", "input": "a" })).await;
    assert_eq!(refused_as(&reply), says(404, "invalid_request_error", "TURBO_E_BUNDLE_NOT_FOUND"));
    assert_eq!(reply.error().2, grpc.message());

    for (body, names) in [
        (r#"{"model":"tiny-bert-bundle","input":"a","input_type":"query"}"#, "field `input_type`"),
        (r#"{"model":"tiny-bert-bundle"}"#, "`input` is required"),
        (r#"{"model":"tiny-bert-bundle","input":[]}"#, "empty array"),
        (r#"{"model":"tiny-bert-bundle","input":"a""#, "expected `,` or `}`"),
        (r#"{"model":"tiny-bert-bundle","input":"a","encoding_format":"hex"}"#, "`hex`"),
        ("not json", "expected an object"),
    ] {
        let reply = call(addr, "POST", EMBEDDINGS, &[JSON], Some(body.as_bytes())).await;
        assert_eq!(refused_as(&reply), says(400, "invalid_request_error", "INVALID_ARGUMENT"), "{body}");
        assert!(reply.error().2.contains(names), "{body}: {:?}", reply.error());
    }
    // A body that is not sent as JSON is not read: a page in a browser
    // cannot post one across origins without a preflight.
    for headers in [&[][..], &[("content-type", "text/plain")][..], &[("content-type", "application/jsonx")][..]] {
        let reply = call(addr, "POST", EMBEDDINGS, headers, Some(hello().to_string().as_bytes())).await;
        assert_eq!(reply.status, 415, "{headers:?}");
    }
    let typed = [("content-type", "Application/JSON; charset=utf-8")];
    assert_eq!(call(addr, "POST", EMBEDDINGS, &typed, Some(hello().to_string().as_bytes())).await.status, 200);

    let reply = get(addr, EMBEDDINGS).await;
    assert_eq!((reply.status, reply.header("allow")), (405, Some("POST")));
    let reply = get(addr, crate::json_edge::COHERE_EMBED).await;
    assert_eq!((reply.status, reply.header("allow")), (405, Some("POST")));
    let reply = post(addr, MODELS, &hello()).await;
    assert_eq!((reply.status, reply.header("allow")), (405, Some("GET")));
    for path in
        ["/", "/v1", "/v1/models/", "/v1/embeddings/", "/v1/modelsx", "/v2/unknown", "/metrics", "/v1/models/%zz"]
    {
        let reply = get(addr, path).await;
        assert_eq!(refused_as(&reply), says(404, "invalid_request_error", "NOT_FOUND"), "{path}");
    }
    s.stop().await;
}

async fn wait_for_lanes(s: &Server, want: (usize, usize)) {
    for _ in 0..500 {
        if s.priority_queue_depths(NAME).unwrap() == want {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the lanes are {:?}, not {want:?}", s.priority_queue_depths(NAME).unwrap());
}

/// With every session held, a request with no lane is the call's
/// TURBO_E_BUSY at once, a 429 to back off from; one with an
/// `x-turbo-priority` waits in that lane as its gRPC call does, and is
/// served when a session frees.
#[tokio::test]
async fn a_busy_model_is_429_and_a_lane_is_waited_in() {
    let (s, mut c, addr) = tiny_edge(1).await;
    let held = s.hold(NAME).unwrap();
    assert_eq!(refusal(&refused(&mut c, texts(&["a"])).await), (Code::Unavailable, 769, 0));
    let reply = post(addr, EMBEDDINGS, &hello()).await;
    assert_eq!(refused_as(&reply), says(429, "rate_limit_error", "TURBO_E_BUSY"));
    assert_eq!(reply.header("retry-after"), Some("1"));

    let interactive = tokio::spawn(post_with_owned(addr, ("x-turbo-priority", "interactive")));
    wait_for_lanes(&s, (1, 0)).await;
    let bulk = tokio::spawn(post_with_owned(addr, ("x-turbo-priority", "bulk")));
    wait_for_lanes(&s, (1, 1)).await;
    drop(held);
    assert_eq!(interactive.await.unwrap().status, 200);
    assert_eq!(bulk.await.unwrap().status, 200);
    assert_eq!(s.priority_queue_depths(NAME).unwrap(), (0, 0));

    let reply = post_with(addr, EMBEDDINGS, &[("x-turbo-priority", "urgent")], &hello()).await;
    assert_eq!(refused_as(&reply), says(400, "invalid_request_error", "INVALID_ARGUMENT"));
    assert!(reply.error().2.contains("x-turbo-priority"), "{:?}", reply.error());
    s.stop().await;
}

async fn post_with_owned(addr: SocketAddr, header: (&'static str, &'static str)) -> Reply {
    post_with(addr, EMBEDDINGS, &[header], &hello()).await
}

/// A `grpc-timeout` is the call's deadline: a waiter still in its lane
/// when it passes is DEADLINE_EXCEEDED as a 504 and leaves the lane, and
/// a client that goes away leaves it too.
#[tokio::test]
async fn a_deadline_or_a_gone_client_frees_the_lane() {
    let (s, _c, addr) = tiny_edge(1).await;
    let held = s.hold(NAME).unwrap();
    let waiting = [("x-turbo-priority", "interactive"), ("grpc-timeout", "200m")];
    let started = std::time::Instant::now();
    let reply = post_with(addr, EMBEDDINGS, &waiting, &hello()).await;
    assert_eq!(refused_as(&reply), says(504, "server_error", "DEADLINE_EXCEEDED"));
    assert!(started.elapsed() >= Duration::from_millis(150), "{:?}", started.elapsed());
    wait_for_lanes(&s, (0, 0)).await;
    assert_eq!(counted(&s, MODEL_INFER, "DEADLINE_EXCEEDED"), 1);

    let reply = post_with(addr, EMBEDDINGS, &[("grpc-timeout", "soon")], &hello()).await;
    assert_eq!(refused_as(&reply), says(400, "invalid_request_error", "INVALID_ARGUMENT"));

    // A client that hangs up while it waits.
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let body = hello().to_string();
    let head = http::head("POST", EMBEDDINGS, &[JSON, ("x-turbo-priority", "bulk")], Some(body.len()));
    stream.write_all(format!("{head}{body}").as_bytes()).await.unwrap();
    wait_for_lanes(&s, (0, 1)).await;
    drop(stream);
    wait_for_lanes(&s, (0, 0)).await;
    assert_eq!(counted(&s, MODEL_INFER, "CANCELLED"), 1);

    drop(held);
    assert_eq!(post_with(addr, EMBEDDINGS, &waiting, &hello()).await.status, 200);
    s.stop().await;
}

/// Before its models are loaded the server lists none and answers 503,
/// the status a client retries; requests are counted as the calls they made.
#[tokio::test]
async fn an_unloaded_model_is_503_and_requests_are_counted_as_their_calls() {
    let listen = "127.0.0.1:0".parse().unwrap();
    let s = Server::start(listen, vec![model(&tiny(), 1)], MAX, edge(Serve::default())).await.unwrap();
    let addr = s.http_addr().unwrap();
    assert_eq!(get(addr, MODELS).await.json(), json!({ "object": "list", "data": [] }));
    let reply = post(addr, EMBEDDINGS, &hello()).await;
    assert_eq!(refused_as(&reply), says(503, "server_error", "TURBO_E_INVALID_STATE"));
    s.load().await.unwrap();
    assert_eq!(post(addr, EMBEDDINGS, &hello()).await.status, 200);
    assert_eq!(get(addr, MODELS).await.json()["data"][0]["id"], NAME);
    assert_eq!(post(addr, EMBEDDINGS, &json!({ "model": NAME })).await.status, 400);
    assert_eq!(get(addr, "/v1/nothing").await.status, 404);
    for (call, code, count) in [
        (MODEL_INFER, "OK", 1),
        (MODEL_INFER, "FAILED_PRECONDITION", 1),
        (MODEL_INFER, "INVALID_ARGUMENT", 1),
        (CAPABILITIES, "OK", 2),
        ("_OTHER", "NOT_FOUND", 1),
    ] {
        assert_eq!(counted(&s, call, code), count, "{call} {code}");
    }
    s.stop().await;
}

/// Unknown paths (404) and wrong methods (405) are counted under one
/// fixed `_OTHER` label so invented paths cannot multiply metric series.
#[tokio::test]
async fn unrouted_requests_are_counted_under_one_other_series() {
    let (s, _c, addr) = tiny_edge(1).await;
    for i in 0..10 {
        let reply = get(addr, &format!("/v1/scan-{i}")).await;
        assert_eq!(reply.status, 404);
    }
    assert_eq!(get(addr, EMBEDDINGS).await.status, 405);
    assert_eq!(post(addr, MODELS, &hello()).await.status, 405);

    assert_eq!(counted(&s, "_OTHER", "NOT_FOUND"), 10);
    assert_eq!(counted(&s, "_OTHER", "UNIMPLEMENTED"), 2);

    let metrics = s.metrics();
    assert!(!metrics.contains("scan-"), "invented paths leaked into metrics");
    let other_series = metrics
        .lines()
        .filter(|l| l.starts_with("turbo_kserve_rpc_requests_total{") && l.contains("rpc_method=\"_OTHER\""))
        .count();
    assert_eq!(other_series, 2, "only NOT_FOUND and UNIMPLEMENTED series under _OTHER");
    s.stop().await;
}

/// A client that opens a connection and sends only half a request head
/// is closed by the listener once the head-read timer fires.
#[tokio::test(start_paused = true)]
async fn a_slow_request_head_is_closed_within_the_timer() {
    let (s, _c, addr) = tiny_edge(1).await;
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(b"GET /v1/models HTTP/1.1\r\nHost: loc").await.unwrap();
    stream.flush().await.unwrap();

    // Let the server accept the connection and enter its head read before
    // advancing the paused clock past the 10 s head-read timeout.
    for _ in 0..10 {
        tokio::task::yield_now().await;
    }
    tokio::time::advance(Duration::from_secs(11)).await;

    let mut buf = Vec::new();
    let closed =
        tokio::time::timeout(Duration::from_secs(5), tokio::io::AsyncReadExt::read_to_end(&mut stream, &mut buf))
            .await
            .expect("server did not close stalled head connection");
    assert!(closed.is_ok(), "unexpected read error: {closed:?}");
    assert!(buf.is_empty(), "expected clean close without a response body, got {} bytes", buf.len());

    // The listener remains healthy for subsequent requests.
    assert_eq!(get(addr, MODELS).await.status, 200);
    s.stop().await;
}

/// Unsupported OpenAI generation and media routes return 501 Not Implemented
/// with an OpenAI-shaped error body pointing to the scope docs, while
/// unknown paths stay 404 and generation-only fields on `/v1/embeddings`
/// keep the named-field 400 refusal.
#[tokio::test]
async fn unsupported_openai_routes_return_501_and_unknown_paths_stay_404() {
    let (s, _c, addr) = tiny_edge(1).await;
    let payload = json!({ "model": NAME, "messages": [{ "role": "user", "content": "hi" }] });
    let assert_501 = |reply: &Reply, path: &str| {
        assert_eq!(refused_as(reply), says(501, "server_error", "UNIMPLEMENTED"), "{path}");
        let msg = reply.error().2;
        assert!(msg.contains("not served"), "{path}: {msg}");
        assert!(msg.contains("README.md"), "{path}: {msg}");
        assert!(msg.contains("Scope and non-goals"), "{path}: {msg}");
        assert!(msg.contains("docs/http-json.md"), "{path}: {msg}");
        for route in ["/v1/embeddings", "/v1/rerank", "/v1/chunks", "/v1/models"] {
            assert!(msg.contains(route), "{path}: {msg}");
        }
    };
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/audio/transcriptions",
        "/v1/audio/speech",
        "/v1/audio/translations",
        "/v1/images/generations",
        "/v1/images/edits",
        "/v1/images/variations",
    ] {
        assert_501(&post(addr, path, &payload).await, path);
        assert_501(&get(addr, path).await, path);
    }
    // A query string is not part of the path, so the route still refuses.
    assert_501(&get(addr, "/v1/chat/completions?stream=true").await, "query");
    assert_501(&post(addr, "/v1/images/generations?n=1", &payload).await, "query post");
    // The refusal is the route, not the media type, and the body is not parsed.
    let plain = call(addr, "POST", "/v1/completions", &[("content-type", "text/plain")], Some(b"not json")).await;
    assert_501(&plain, "text/plain");
    // Larger than the socket will buffer if the server never reads it: a
    // write-then-read client must still receive the 501, and no model runs.
    let big = vec![b'x'; 8 * 1024 * 1024];
    let big_reply =
        tokio::time::timeout(Duration::from_secs(5), call(addr, "POST", "/v1/chat/completions", &[JSON], Some(&big)))
            .await
            .expect("POST with a body on a refused route hung");
    assert_501(&big_reply, "8MiB body");
    assert_eq!(counted(&s, MODEL_INFER, "OK"), 0);
    assert_eq!(counted(&s, MODEL_INFER, "INVALID_ARGUMENT"), 0);
    for path in [
        "/v1/unknown",
        "/v1/audio/",
        "/v1/images/",
        "/v1/audiox",
        "/v1/imagesx",
        "/v1/chat/completion",
        "/v1/completion",
        "/v1/response",
        "/v1/completions/extra",
        "/v1/responses/extra",
        "/v1/chat/completions/extra",
    ] {
        let reply = post(addr, path, &payload).await;
        assert_eq!(refused_as(&reply), says(404, "invalid_request_error", "NOT_FOUND"), "{path}");
    }
    assert_eq!(post(addr, EMBEDDINGS, &hello()).await.status, 200);
    let embed_get = get(addr, EMBEDDINGS).await;
    assert_eq!((embed_get.status, embed_get.header("allow")), (405, Some("POST")));
    for (body, field) in [
        (r#"{"model":"tiny-bert-bundle","input":"a","temperature":0.7}"#, "field `temperature`"),
        (r#"{"model":"tiny-bert-bundle","input":"a","max_tokens":16}"#, "field `max_tokens`"),
        (r#"{"model":"tiny-bert-bundle","input":"a","stream":true}"#, "field `stream`"),
    ] {
        let reply = call(addr, "POST", EMBEDDINGS, &[JSON], Some(body.as_bytes())).await;
        assert_eq!(refused_as(&reply), says(400, "invalid_request_error", "INVALID_ARGUMENT"), "{body}");
        assert!(reply.error().2.contains(field), "{body}: {:?}", reply.error());
    }
    s.stop().await;
}
