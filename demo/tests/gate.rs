//! The gate in front of the allowlist: nothing off the list reaches the
//! server, a bearer token when one is set, the origin check and CORS, and
//! the rule that a write off loopback needs a token.

mod common;

use common::*;
use turbo_kserve::Serve;
use turbo_kserve::proto::ServerLiveRequest;
use turbo_kserve_demo::allow::METHODS;
use turbo_kserve_demo::{Allow, Demo, Options};

const LIVE: &str = "/inference.GRPCInferenceService/ServerLive";

/// The code a call is refused with: the unary error body's, or the end
/// envelope's for a streaming method.
async fn code(d: &Demo, path: &str, streaming: bool, headers: &[(&str, &str)]) -> String {
    let (kind, body) = if streaming { (STREAM, envelope(0, b"")) } else { (UNARY, Vec::new()) };
    let mut h = vec![("Content-Type", kind)];
    h.extend_from_slice(headers);
    let mut r = http(d, "POST", path, &h, &body).await;
    let text = if streaming {
        r.frames::<ServerLiveRequest>().await.1
    } else {
        while r.more().await {}
        String::from_utf8(r.body).unwrap()
    };
    let start = text.find("\"code\":\"").map(|i| i + 8).unwrap_or_else(|| panic!("{path}: {text}"));
    text[start..].split('"').next().unwrap().to_string()
}

#[tokio::test]
async fn by_default_no_write_and_no_unknown_method_reaches_the_server() {
    let upstream = unavailable_upstream();
    let addr = upstream.local_addr().unwrap();
    assert!(std::net::TcpListener::bind(addr).is_err(), "another server could bind the gate test upstream");
    let d = demo_with(addr, Options::default()).await;
    assert!(!Allow::default().writes());
    for m in METHODS {
        // An upload is a PUT; as a Connect POST it is unimplemented.
        let want = if m.upload {
            "unimplemented"
        } else if m.is_write() {
            "permission_denied"
        } else {
            "unavailable"
        };
        assert_eq!(code(&d, m.path, m.streaming, &[]).await, want, "{}", m.path);
    }
    for path in [
        "/turbo.sink.v1.TurboSinkService/StreamDocuments",
        "/turbo.search.v1.TurboSearchService/IndexDocuments",
        "/turbo.vocabulary.v1.TurboVocabularyService/ImportDictionary",
        "/grpc.health.v1.Health/Check",
        "/grpc.reflection.v1.ServerReflection/ServerReflectionInfo",
    ] {
        assert_eq!(code(&d, path, false, &[]).await, "unimplemented", "{path}");
        assert_eq!(code(&d, path, true, &[]).await, "unimplemented", "{path}");
    }
}

#[tokio::test]
async fn with_a_token_set_a_call_without_it_is_unauthenticated() {
    let s = server(&["tiny-bert-bundle"], Serve::default()).await;
    let options = Options { token: Some("s3cret".into()), ..Options::default() };
    let d = demo_with(s.local_addr(), options).await;
    let r = http(&d, "POST", LIVE, &[("Content-Type", UNARY)], b"").await;
    assert_eq!(r.status, 401);
    assert_eq!(code(&d, LIVE, false, &[("Authorization", "Bearer wrong")]).await, "unauthenticated");
    assert_eq!(code(&d, "/turbo.search.v1.TurboSearchService/WatchCollection", true, &[]).await, "unauthenticated");
    let r = http(&d, "POST", LIVE, &[("Content-Type", UNARY), ("Authorization", "Bearer s3cret")], b"").await;
    assert_eq!(r.status, 200);
    // The page itself needs no token.
    assert_eq!(http(&d, "GET", "/", &[], b"").await.status, 200);
}

#[tokio::test]
async fn a_write_off_loopback_needs_a_token() {
    let upstream = unavailable_upstream();
    let to = format!("http://{}", upstream.local_addr().unwrap());
    let any = "0.0.0.0:0".parse().unwrap();
    let allow = Allow::with(&["/turbo.search.v1.TurboSearchService/DeleteIndex".to_string()]).unwrap();
    let writes = Options { allow: allow.clone(), ..Options::default() };
    let e = Demo::start_with(any, &to, writes).await.err().unwrap();
    assert!(e.contains("a token is required off loopback"), "{e}");
    let with_token = Options { allow: allow.clone(), token: Some("t".into()), ..Options::default() };
    Demo::start_with(any, &to, with_token).await.unwrap().stop().await;
    Demo::start_with(any, &to, Options::default()).await.unwrap().stop().await;
    let local = Options { allow, ..Options::default() };
    Demo::start_with("127.0.0.1:0".parse().unwrap(), &to, local).await.unwrap().stop().await;
}

#[tokio::test]
async fn another_origin_gets_no_cors_grant_unless_listed() {
    let s = server(&["tiny-bert-bundle"], Serve::default()).await;
    let d = demo_with(s.local_addr(), Options::default()).await;
    let evil = [("Origin", "https://evil.example")];
    assert_eq!(code(&d, LIVE, false, &evil).await, "permission_denied");
    let r = http(&d, "POST", LIVE, &[("Content-Type", UNARY), evil[0]], b"").await;
    assert_eq!(r.header("access-control-allow-origin"), None);
    let pre = [evil[0], ("Access-Control-Request-Method", "POST")];
    let r = http(&d, "OPTIONS", LIVE, &pre, b"").await;
    assert_eq!(r.status, 403);
    assert_eq!(r.header("access-control-allow-origin"), None);
    // The page's own origin: the request's Host.
    let r = http(&d, "POST", LIVE, &[("Content-Type", UNARY), ("Origin", "http://localhost")], b"").await;
    assert_eq!(r.status, 200);
    assert_eq!(r.header("access-control-allow-origin"), None);

    let listed = Options { origins: vec!["https://app.example".into()], ..Options::default() };
    let d = demo_with(s.local_addr(), listed).await;
    let app = ("Origin", "https://app.example");
    let r = http(&d, "OPTIONS", LIVE, &[app, ("Access-Control-Request-Method", "POST")], b"").await;
    assert_eq!(r.status, 204);
    assert_eq!(r.header("access-control-allow-origin"), Some("https://app.example"));
    assert_eq!(r.header("access-control-allow-methods"), Some("POST, PUT"));
    let r = http(&d, "OPTIONS", LIVE, &[app, ("Access-Control-Request-Method", "GET")], b"").await;
    assert_eq!(r.status, 403);
    assert_eq!(r.header("access-control-allow-origin"), None);
    let r = http(&d, "POST", LIVE, &[("Content-Type", UNARY), app], b"").await;
    assert_eq!(r.status, 200);
    assert_eq!(r.header("access-control-allow-origin"), Some("https://app.example"));
    // A page on another origin reads the error metadata, the licences a
    // refused load names among it (the Load form's accept box, #4527).
    let exposed = "turbo-code, turbo-field, turbo-licence, grpc-status, grpc-message";
    assert_eq!(r.header("access-control-expose-headers"), Some(exposed));
    let r = http(&d, "POST", LIVE, &[("Content-Type", UNARY), evil[0]], b"").await;
    assert_eq!(r.status, 403);
    assert_eq!(r.header("access-control-allow-origin"), None);

    for bad in ["*", "https://app.example/"] {
        let o = Options { origins: vec![bad.into()], ..Options::default() };
        assert!(Demo::start_with("127.0.0.1:0".parse().unwrap(), "http://127.0.0.1:1", o).await.is_err(), "{bad}");
    }
}

#[tokio::test]
async fn origin_identity_includes_scheme_and_canonical_default_port() {
    let s = server(&["tiny-bert-bundle"], Serve::default()).await;
    let d = demo_with(s.local_addr(), Options::default()).await;
    let mut got = Vec::new();
    for origin in ["http://localhost", "https://localhost", "file://localhost", "http://localhost:80"] {
        let r = http(&d, "POST", LIVE, &[("Content-Type", UNARY), ("Origin", origin)], b"").await;
        got.push((origin, r.status));
    }
    assert_eq!(
        got,
        vec![
            ("http://localhost", 200),
            ("https://localhost", 403),
            ("file://localhost", 403),
            ("http://localhost:80", 200)
        ]
    );
}

#[tokio::test]
async fn configured_origin_default_ports_are_canonical_and_invalid_authorities_fail_startup() {
    let s = server(&["tiny-bert-bundle"], Serve::default()).await;
    let options = Options { origins: vec!["https://app.example:443".into()], ..Options::default() };
    let d = demo_with(s.local_addr(), options).await;
    let r = http(&d, "POST", LIVE, &[("Content-Type", UNARY), ("Origin", "https://app.example")], b"").await;
    assert_eq!(r.status, 200);
    assert_eq!(r.header("access-control-allow-origin"), Some("https://app.example"));
    for bad in ["https://app.example:abc", "https://app.example:65536", "http://[not-ip]", "http://:"] {
        let options = Options { origins: vec![bad.into()], ..Options::default() };
        assert!(
            Demo::start_with("127.0.0.1:0".parse().unwrap(), "http://127.0.0.1:1", options).await.is_err(),
            "{bad}"
        );
    }
}

#[tokio::test]
async fn enabled_write_requires_auth_before_mutating_real_server() {
    use prost::Message;
    use turbo_kserve::proto::ModelReadyRequest;
    use turbo_kserve::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
    use turbo_kserve::proto::result::UnloadBundleRequest;
    let s = server(&["tiny-bert-bundle"], Serve { admin: true, ..Serve::default() }).await;
    let path = "/turbo.result.v1.AnalysisService/UnloadBundle";
    let options =
        Options { allow: Allow::with(&[path.into()]).unwrap(), token: Some("s3cret".into()), ..Options::default() };
    let d = demo_with(s.local_addr(), options).await;
    let body = UnloadBundleRequest { name: "tiny-bert-bundle".into() }.encode_to_vec();
    let mut c = GrpcInferenceServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap();
    for auth in [None, Some("Bearer wrong"), Some("Basic s3cret")] {
        let mut headers = vec![("Content-Type", UNARY)];
        if let Some(value) = auth {
            headers.push(("Authorization", value));
        }
        assert_eq!(http(&d, "POST", path, &headers, &body).await.status, 401);
        let r =
            c.model_ready(ModelReadyRequest { name: "tiny-bert-bundle".into(), version: String::new() }).await.unwrap();
        assert!(r.into_inner().ready);
    }
    let r = http(&d, "POST", path, &[("Content-Type", UNARY), ("Authorization", "Bearer s3cret")], &body).await;
    assert_eq!(r.status, 200);
    let r = c.model_ready(ModelReadyRequest { name: "tiny-bert-bundle".into(), version: String::new() }).await;
    assert!(r.is_err() || !r.unwrap().into_inner().ready);
}

/// A page whose own name was re-pointed at 127.0.0.1 after it loaded
/// (DNS rebinding) sends that name as Host and as Origin. A listener on
/// loopback answers only under a loopback name, whatever the Origin.
#[tokio::test]
async fn a_loopback_listener_answers_only_under_a_loopback_name() {
    let s = server(&["tiny-bert-bundle"], Serve::default()).await;
    let d = demo_with(s.local_addr(), Options::default()).await;
    let port = d.local_addr().port();
    let other = format!("other.example:{port}");
    let origin = format!("http://other.example:{port}");
    for extra in [&[][..], &[("Origin", origin.as_str())][..]] {
        let mut h = vec![("Host", other.as_str()), ("Content-Type", UNARY)];
        h.extend_from_slice(extra);
        let asked: [(&str, &str); 5] =
            [("POST", LIVE), ("GET", "/"), ("GET", "/app.js"), ("PUT", "/upload/x/y"), ("GET", "/no/such/page/here")];
        for (method, path) in asked {
            let mut r = http(&d, method, path, &h, b"").await;
            while r.more().await {}
            let said = String::from_utf8_lossy(&r.body).into_owned();
            assert_eq!(r.status, 403, "{method} {path} {extra:?}: {said}");
            assert!(said.contains("Host header"), "{method} {path}: {said}");
            assert!(!said.contains("other.example"), "the refusal repeats nothing the caller sent: {said}");
            assert_eq!(r.header("access-control-allow-origin"), None);
        }
        let pre = [("Host", other.as_str()), ("Origin", origin.as_str()), ("Access-Control-Request-Method", "POST")];
        assert_eq!(http(&d, "OPTIONS", LIVE, &pre, b"").await.status, 403);
    }
    // Every loopback name passes, with the listener's port, with a
    // tunnel's other port, and with none.
    let names = ["localhost", "LocalHost", "localhost.", "127.0.0.1", "127.8.9.10", "[::1]"];
    for name in names {
        for host in [format!("{name}:{port}"), format!("{name}:9"), name.to_owned()] {
            let r = http(&d, "POST", LIVE, &[("Host", host.as_str()), ("Content-Type", UNARY)], b"").await;
            assert_eq!(r.status, 200, "{host}");
            let same = format!("http://{host}");
            let h = [("Host", host.as_str()), ("Content-Type", UNARY), ("Origin", same.as_str())];
            assert_eq!(http(&d, "POST", LIVE, &h, b"").await.status, 200, "{host} with its own origin");
            assert_eq!(http(&d, "GET", "/", &[("Host", host.as_str())], b"").await.status, 200, "{host}");
        }
    }
    // Names that only look like loopback, and no name at all.
    for host in ["localhost.other.example", "127.0.0.1.other.example", "[::2]", "10.0.0.1", "", "local host"] {
        let r = http(&d, "POST", LIVE, &[("Host", host), ("Content-Type", UNARY)], b"").await;
        assert!(r.status == 403 || r.status == 400, "{host:?}: {}", r.status);
    }
}

/// Off loopback the listener cannot know the names it is reached by, so
/// the Host is not checked there: the token and the allowlist are the
/// gate, as before.
#[tokio::test]
async fn a_listener_off_loopback_is_not_held_to_a_name() {
    let s = server(&["tiny-bert-bundle"], Serve::default()).await;
    let upstream = format!("http://{}", s.local_addr());
    let d = Demo::start_with("0.0.0.0:0".parse().unwrap(), &upstream, Options::default()).await.unwrap();
    let at: std::net::SocketAddr = ([127, 0, 0, 1], d.local_addr().port()).into();
    let mut conn = tokio::net::TcpStream::connect(at).await.unwrap();
    let request = format!(
        "POST {LIVE} HTTP/1.1\r\nHost: workbench.example\r\nContent-Type: {UNARY}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    tokio::io::AsyncWriteExt::write_all(&mut conn, request.as_bytes()).await.unwrap();
    let mut reply = Vec::new();
    tokio::io::AsyncReadExt::read_to_end(&mut conn, &mut reply).await.unwrap();
    assert!(reply.starts_with(b"HTTP/1.1 200"), "{}", String::from_utf8_lossy(&reply));
}
