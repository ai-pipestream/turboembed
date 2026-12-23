//! The workbench listener (`--workbench-listen`, docs/demo.md, In the
//! server) against the server in-process: the page and the Connect bridge
//! answer on a port of their own, forward what `turbo-kserve-demo`
//! forwards and refuse what it refuses, and every answer is the bytes
//! the gRPC listener gives a direct client. The listener is off unless
//! asked for and closes with the server.
#![cfg(feature = "workbench")]

#[allow(dead_code)]
#[path = "pii_release/certs.rs"]
mod certs;
#[path = "workbench/http.rs"]
mod http;
#[path = "kserve/mod.rs"]
mod kserve;
#[path = "workbench/limits.rs"]
mod limits;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use bytes::{Buf, BufMut, Bytes};
use http::{Reply, STREAM, UNARY, call, envelope, open, unary};
use kserve::*;
use prost::Message;
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use turbo_kserve::workbench::{Allow, ClientIdentity, Token, UpstreamTls, Workbench};
use turbo_kserve::{AuthConfig, TlsConfig};

const INFER: &str = "/inference.GRPCInferenceService/ModelInfer";
const METADATA: &str = "/inference.GRPCInferenceService/ModelMetadata";
const CREATE_INDEX: &str = "/turbo.search.v1.TurboSearchService/CreateIndex";
const WATCH: &str = "/turbo.search.v1.TurboSearchService/WatchCollection";
const ANALYZE_STREAM: &str = "/turbo.result.v1.AnalysisService/AnalyzeStream";
const HEALTH: &str = "/grpc.health.v1.Health/Check";

fn loopback() -> SocketAddr {
    "127.0.0.1:0".parse().unwrap()
}

fn allow(methods: &[&str]) -> Allow {
    Allow::with(&methods.iter().map(|m| m.to_string()).collect::<Vec<_>>()).unwrap()
}

/// A server with the tiny bundle and `serve`, not yet loaded.
async fn start(serve: Serve) -> Result<Server, String> {
    Server::start(loopback(), vec![model(&tiny(), 1)], MAX, serve).await
}

/// The same, loaded, with `workbench` in front of it.
async fn served(workbench: Workbench, serve: Serve) -> (Server, SocketAddr) {
    let s = start(Serve { workbench: Some(workbench), ..serve }).await.unwrap();
    s.load().await.unwrap();
    let at = s.workbench_addr().expect("the workbench listens");
    (s, at)
}

/// A gRPC codec that leaves each message as its bytes, so a test reads
/// what the gRPC listener itself sent.
#[derive(Clone, Copy, Default)]
struct Raw;

impl Codec for Raw {
    type Encode = Bytes;
    type Decode = Bytes;
    type Encoder = Raw;
    type Decoder = Raw;

    fn encoder(&mut self) -> Raw {
        Raw
    }

    fn decoder(&mut self) -> Raw {
        Raw
    }
}

impl Encoder for Raw {
    type Item = Bytes;
    type Error = Status;

    fn encode(&mut self, item: Bytes, dst: &mut EncodeBuf<'_>) -> Result<(), Status> {
        dst.put(item);
        Ok(())
    }
}

impl Decoder for Raw {
    type Item = Bytes;
    type Error = Status;

    fn decode(&mut self, src: &mut DecodeBuf<'_>) -> Result<Option<Bytes>, Status> {
        Ok(Some(src.copy_to_bytes(src.remaining())))
    }
}

/// The reply bytes of one unary gRPC call made straight to `s`.
async fn grpc_bytes(s: &Server, path: &'static str, request: &impl Message) -> Bytes {
    let channel = tonic::transport::Endpoint::from_shared(format!("http://{}", s.local_addr())).unwrap();
    let mut grpc = tonic::client::Grpc::new(channel.connect().await.unwrap()).max_decoding_message_size(MAX);
    grpc.ready().await.unwrap();
    let path = tonic::codegen::http::uri::PathAndQuery::from_static(path);
    grpc.unary(tonic::Request::new(Bytes::from(request.encode_to_vec())), path, Raw).await.unwrap().into_inner()
}

#[tokio::test]
async fn the_workbench_is_off_until_asked_for_and_closes_with_the_server() {
    let off = start(Serve::default()).await.unwrap();
    assert_eq!(off.workbench_addr(), None);
    off.stop().await;

    let (s, at) = served(Workbench::new(loopback()), Serve::default()).await;
    assert_ne!(at.port(), s.local_addr().port(), "the workbench has a port of its own");
    for (path, kind, has) in [
        ("/", "text/html; charset=utf-8", "<script type=\"module\" src=\"app.js\"></script>"),
        ("/app.js", "text/javascript; charset=utf-8", "function"),
        ("/style.css", "text/css; charset=utf-8", "prefers-color-scheme"),
    ] {
        let r = call(at, "GET", path, &[], b"").await;
        assert_eq!((r.status, r.header("content-type")), (200, Some(kind)), "{path}");
        assert!(String::from_utf8(r.body).unwrap().contains(has), "{path}");
    }
    // The gRPC listener answers no page, and the workbench no gRPC.
    assert!(http::try_call(s.local_addr(), "GET", "/", &[], b"").await.is_none_or(|r| r.status != 200));

    assert!(s.stop_within(turbo_kserve::STOP_GRACE).await);
    assert!(tokio::net::TcpStream::connect(at).await.is_err(), "the workbench still listens after the stop");
}

#[tokio::test]
async fn an_answer_through_the_workbench_is_the_grpc_listeners_own_bytes() {
    use turbo_kserve::proto::result::CapabilitiesRequest;
    let (s, at) = served(Workbench::new(loopback()), Serve::default()).await;
    // Byte for byte, on replies whose encoding has one form.
    let capabilities = "/turbo.result.v1.AnalysisService/Capabilities";
    let r = unary(at, capabilities, &CapabilitiesRequest::default()).await;
    assert_eq!((r.status, r.header("content-type")), (200, Some(UNARY)));
    assert!(r.body.len() > 1000, "a whole Capabilities reply, not {} bytes", r.body.len());
    assert_eq!(r.body, grpc_bytes(&s, capabilities, &CapabilitiesRequest::default()).await, "Capabilities");
    let server = "/inference.GRPCInferenceService/ServerMetadata";
    let r = unary(at, server, &ServerMetadataRequest::default()).await;
    assert_eq!(r.body, grpc_bytes(&s, server, &ServerMetadataRequest::default()).await, "ServerMetadata");

    // ModelInfer's reply holds a map, which the server writes in a new
    // order on each call: the same message, the same length, and the
    // vectors as the very bytes the server sent.
    let infer = texts(&["a cat", "a dog"]);
    let r = unary(at, INFER, &infer).await;
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    let direct = grpc_bytes(&s, INFER, &infer).await;
    let (got, want) =
        (ModelInferResponse::decode(r.body.as_slice()).unwrap(), ModelInferResponse::decode(direct.as_ref()).unwrap());
    assert_eq!(got, want);
    assert_eq!(r.body.len(), direct.len());
    // Two rows of the tiny bundle's 32 dimensions, as f32.
    assert_eq!(got.raw_output_contents[0].len(), 2 * 32 * 4);
    assert_eq!(got.raw_output_contents, want.raw_output_contents);

    // A refusal is the server's too: its code, and its turbo-code header.
    let missing = ModelMetadataRequest { name: "no-such-model".into(), version: String::new() };
    let r = unary(at, METADATA, &missing).await;
    assert_eq!(r.status, 404, "{}", String::from_utf8_lossy(&r.body));
    let direct = client(&s).await.model_metadata(missing).await.unwrap_err();
    assert_eq!(r.header("turbo-code"), direct.metadata().get("turbo-code").map(|v| v.to_str().unwrap()));
    assert!(r.header("turbo-code").is_some());
    s.stop().await;
}

/// A call no bridge forwards, and how it is refused.
struct Refused {
    path: &'static str,
    kind: &'static str,
    body: Vec<u8>,
    status: u16,
    code: &'static str,
}

/// What a caller sees of a refusal: the status, the content type and the body.
fn seen(r: &Reply) -> (u16, Option<String>, String) {
    (r.status, r.header("content-type").map(String::from), String::from_utf8_lossy(&r.body).into_owned())
}

#[tokio::test]
async fn a_method_that_is_not_allowed_is_refused_as_the_demo_refuses_it() {
    let (s, at) = served(Workbench::new(loopback()), Serve { admin: true, ..Serve::default() }).await;
    // turbo-kserve-demo's own bridge, in front of the same server.
    let demo =
        turbo_web::Demo::start(loopback(), &format!("http://{}", s.local_addr()), Allow::default()).await.unwrap();
    let train = "/turbo.training.v1.TurboTrainingService/TrainStaticModel";
    let cases = [
        // A write that was not named.
        Refused { path: CREATE_INDEX, kind: UNARY, body: Vec::new(), status: 403, code: "permission_denied" },
        // A bidi method, which no bridge forwards.
        Refused { path: ANALYZE_STREAM, kind: UNARY, body: Vec::new(), status: 501, code: "unimplemented" },
        // The health service is not in the table.
        Refused { path: HEALTH, kind: UNARY, body: Vec::new(), status: 501, code: "unimplemented" },
        // A streaming write, refused in the end-of-stream envelope.
        Refused { path: train, kind: STREAM, body: envelope(b""), status: 200, code: "permission_denied" },
        // JSON is no content type of the bridge.
        Refused { path: METADATA, kind: "application/json", body: b"{}".to_vec(), status: 415, code: "" },
    ];
    for Refused { path, kind, body, status, code } in cases {
        let ours = call(at, "POST", path, &[("Content-Type", kind)], &body).await;
        let theirs = call(demo.local_addr(), "POST", path, &[("Content-Type", kind)], &body).await;
        assert_eq!(ours.status, status, "{path}: {}", String::from_utf8_lossy(&ours.body));
        assert!(String::from_utf8_lossy(&ours.body).contains(code), "{path}: {:?}", seen(&ours));
        assert_eq!(seen(&ours), seen(&theirs), "{path}");
    }
    // An upload is a write too.
    let upload = "/upload/turbo.search.v1.TurboSearchService/IndexDocuments";
    let headers = [("Content-Type", "application/octet-stream")];
    let ours = call(at, "PUT", upload, &headers, b"").await;
    let theirs = call(demo.local_addr(), "PUT", upload, &headers, b"").await;
    assert_eq!((ours.status, ours.header("grpc-status")), (403, Some("7")));
    assert_eq!((ours.status, ours.header("grpc-status")), (theirs.status, theirs.header("grpc-status")));
    demo.stop().await;
    s.stop().await;
}

#[tokio::test]
async fn a_write_named_with_allow_reaches_the_server() {
    use turbo_kserve::proto::search::*;
    let workbench = Workbench { allow: allow(&[CREATE_INDEX]), ..Workbench::new(loopback()) };
    let (s, at) = served(workbench, Serve { admin: true, ..Serve::default() }).await;
    let model = ModelIdentity { id: "turbo/test-axis-16".into(), revision: "v1".into(), sha256: "0".repeat(64) };
    let spec = IndexSpec {
        index_name: "lessons".into(),
        space: Some(SpaceSpec { model: Some(model), dim: 16, normalization: NormalizationMode::None as i32 }),
        metric: DistanceMetric::Cosine as i32,
        storage: VectorStorageKind::FlatF32 as i32,
        ..Default::default()
    };
    let create = CreateIndexRequest { spec: Some(spec), load_from_path: String::new() };
    let r = unary(at, CREATE_INDEX, &create).await;
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    let r = unary(at, "/turbo.search.v1.TurboSearchService/ListIndexes", &ListIndexesRequest::default()).await;
    let listed = ListIndexesResponse::decode(r.body.as_slice()).unwrap();
    assert!(listed.indexes.iter().any(|i| i.index_name == "lessons"), "{listed:?}");
    // Every other write stays refused.
    let r = call(at, "POST", "/turbo.search.v1.TurboSearchService/DeleteIndex", &[("Content-Type", UNARY)], b"").await;
    assert_eq!(r.status, 403);
    s.stop().await;
}

#[tokio::test]
async fn off_loopback_a_write_needs_a_token() {
    let everywhere: SocketAddr = "0.0.0.0:0".parse().unwrap();
    let workbench = Workbench { allow: allow(&[CREATE_INDEX]), ..Workbench::new(everywhere) };
    let e = start(Serve { workbench: Some(workbench.clone()), ..Serve::default() }).await.err().expect("refused");
    assert!(e.starts_with("--workbench-listen 0.0.0.0:0: --workbench-allow forwards a method that changes"), "{e}");
    assert!(e.ends_with("--workbench-token-file is required"), "{e}");
    // The reads alone need none, and neither does a write with a token.
    let reads = start(Serve { workbench: Some(Workbench::new(everywhere)), ..Serve::default() }).await.unwrap();
    reads.stop().await;
    let token = Workbench { token: Some(Token("s3cret".into())), ..workbench };
    let (s, at) = served(token, Serve::default()).await;
    let at = SocketAddr::new(loopback().ip(), at.port());
    let metadata = ModelMetadataRequest { name: NAME.into(), version: String::new() }.encode_to_vec();
    let r = call(at, "POST", METADATA, &[("Content-Type", UNARY)], &metadata).await;
    assert_eq!(r.status, 401, "a call without the token");
    let r = call(at, "POST", METADATA, &[("Content-Type", UNARY), ("Authorization", "Bearer s3cret")], &metadata).await;
    assert_eq!(r.status, 200);
    // The page's own files need no token.
    assert_eq!(call(at, "GET", "/", &[], b"").await.status, 200);
    s.stop().await;
}

/// A page whose host name was re-pointed at 127.0.0.1 after it loaded
/// sends that name as its Host and its Origin (docs/demo.md, The gate).
#[tokio::test]
async fn on_loopback_the_workbench_answers_only_under_a_loopback_name() {
    let (s, at) = served(Workbench::new(loopback()), Serve::default()).await;
    let metadata = ModelMetadataRequest { name: NAME.into(), version: String::new() }.encode_to_vec();
    let other = format!("other.example:{}", at.port());
    let origin = format!("http://{other}");
    for headers in [vec![("Host", other.as_str())], vec![("Host", other.as_str()), ("Origin", origin.as_str())]] {
        let mut call_headers = headers.clone();
        call_headers.push(("Content-Type", UNARY));
        let r = call(at, "POST", METADATA, &call_headers, &metadata).await;
        assert_eq!(r.status, 403, "{:?}", seen(&r));
        assert!(seen(&r).2.contains("Host header"), "{:?}", seen(&r));
        assert_eq!(call(at, "GET", "/", &headers, b"").await.status, 403, "the page");
    }
    // Under localhost, with the page's own origin, the same call answers.
    let local = format!("localhost:{}", at.port());
    let origin = format!("http://{local}");
    let headers = [("Host", local.as_str()), ("Origin", origin.as_str()), ("Content-Type", UNARY)];
    assert_eq!(call(at, "POST", METADATA, &headers, &metadata).await.status, 200);
    assert_eq!(call(at, "GET", "/", &[("Host", local.as_str())], b"").await.status, 200);
    s.stop().await;
}

/// The Learn area (docs/demo.md): the lessons built in, or a folder's.
#[tokio::test]
async fn the_workbench_serves_the_lessons_under_learn() {
    let (s, at) = served(Workbench::new(loopback()), Serve::default()).await;
    let text = |r: Reply| (r.status, String::from_utf8(r.body).unwrap());
    let (status, index) = text(call(at, "GET", "/learn/", &[], b"").await);
    assert!(status == 200 && index.contains("<a href=\"/learn/start/first-call\">Your first call</a>"), "{index}");
    let (status, lesson) = text(call(at, "GET", "/learn/start/first-call", &[], b"").await);
    assert!(
        status == 200
            && lesson.contains("<figure class=\"turbo-block\"")
            && lesson.contains("<script type=\"module\" src=\"/app.js\"></script>"),
        "{lesson}"
    );
    assert!(text(call(at, "GET", "/", &[], b"").await).1.contains("href=\"/learn/\""), "the page links the lessons");
    s.stop().await;
    // An author's folder in place of the lessons built in.
    let dir =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("workbench-manual-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("SUMMARY.md"), "# Summary\n\n# Start\n\n- [Mine](mine.md)\n").unwrap();
    std::fs::write(dir.join("blocks.md"), std::fs::read(tiny().join("../../manual/blocks.md")).unwrap()).unwrap();
    std::fs::write(dir.join("mine.md"), "---\ntitle: Mine\n---\n\n# Mine\n\nA draft.\n").unwrap();
    let workbench = Workbench { manual_dir: Some(dir.clone()), ..Workbench::new(loopback()) };
    let (s, at) = served(workbench, Serve::default()).await;
    let (status, lesson) = text(call(at, "GET", "/learn/mine", &[], b"").await);
    assert!(status == 200 && lesson.contains("A draft."), "{lesson}");
    assert_eq!(call(at, "GET", "/learn/start/first-call", &[], b"").await.status, 404);
    s.stop().await;
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn a_port_that_does_not_bind_names_the_flag() {
    let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let at = taken.local_addr().unwrap();
    let e = start(Serve { workbench: Some(Workbench::new(at)), ..Serve::default() }).await.err().expect("refused");
    assert!(e.starts_with(&format!("--workbench-listen: listen on {at}: ")), "{e}");
}

/// The test certificates as files, removed when dropped.
struct Certs(PathBuf);

impl Certs {
    fn write(name: &str) -> Certs {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("workbench-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (file, pem) in [
            ("server-ca.pem", certs::SERVER_CA_PEM),
            ("server.pem", certs::SERVER_CERT_PEM),
            ("server.key", certs::SERVER_KEY_PEM),
            ("client-ca.pem", certs::CLIENT_CA_PEM),
            ("client.pem", certs::CLIENT_CERT_PEM),
            ("client.key", certs::CLIENT_KEY_PEM),
        ] {
            std::fs::write(dir.join(file), pem).unwrap();
        }
        Certs(dir)
    }

    fn tls(&self, mutual: bool) -> TlsConfig {
        TlsConfig {
            cert: self.0.join("server.pem"),
            key: self.0.join("server.key"),
            client_ca: mutual.then(|| self.0.join("client-ca.pem")),
        }
    }

    fn workbench(&self, ca: &str, identity: bool) -> Workbench {
        let identity =
            identity.then(|| ClientIdentity { cert: self.0.join("client.pem"), key: self.0.join("client.key") });
        let server_tls = UpstreamTls { ca: self.0.join(ca), identity, server_name: None };
        Workbench { server_tls: Some(server_tls), ..Workbench::new(loopback()) }
    }
}

impl Drop for Certs {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test]
async fn with_tls_on_the_grpc_listener_the_workbench_calls_it_as_a_tls_client() {
    let certs = Certs::write("tls");
    let metadata = ModelMetadataRequest { name: NAME.into(), version: String::new() };
    // TLS: the CA that signed the server's certificate, which names 127.0.0.1.
    let (s, at) =
        served(certs.workbench("server-ca.pem", false), Serve { tls: Some(certs.tls(false)), ..Serve::default() })
            .await;
    assert_eq!(unary(at, METADATA, &metadata).await.status, 200);
    s.stop().await;
    // Mutual TLS: the workbench presents its own identity.
    let (s, at) =
        served(certs.workbench("server-ca.pem", true), Serve { tls: Some(certs.tls(true)), ..Serve::default() }).await;
    assert_eq!(unary(at, METADATA, &metadata).await.status, 200);
    s.stop().await;
    // A CA that did not sign the server's certificate: no call goes through.
    let (s, at) =
        served(certs.workbench("client-ca.pem", false), Serve { tls: Some(certs.tls(false)), ..Serve::default() })
            .await;
    let r = unary(at, METADATA, &metadata).await;
    assert_eq!(r.status, 503, "{}", String::from_utf8_lossy(&r.body));
    s.stop().await;

    // What cannot work is refused at start, by the flag to add.
    let refused = |workbench: Workbench, tls: Option<TlsConfig>| async move {
        start(Serve { workbench: Some(workbench), tls, ..Serve::default() }).await.err().expect("refused")
    };
    let e = refused(Workbench::new(loopback()), Some(certs.tls(false))).await;
    assert!(e.ends_with("so it needs --workbench-server-tls-ca"), "{e}");
    let e = refused(certs.workbench("server-ca.pem", false), Some(certs.tls(true))).await;
    assert!(e.ends_with("--workbench-server-tls-cert and --workbench-server-tls-key"), "{e}");
    let e = refused(certs.workbench("server-ca.pem", false), None).await;
    assert!(e.starts_with("--workbench-server-tls-ca needs --tls-cert and --tls-key"), "{e}");
    let e = refused(certs.workbench("no-such-ca.pem", false), Some(certs.tls(false))).await;
    assert!(e.starts_with("--workbench-listen: upstream TLS ") && e.contains("no-such-ca.pem"), "{e}");
}

/// The bridge sends the server no token, as `turbo-kserve-demo` sends
/// none: a server that wants one refuses the workbench's calls.
#[tokio::test]
async fn a_server_that_wants_a_bearer_token_refuses_the_workbenchs_calls() {
    let auth = AuthConfig::from_tokens(["server-token"], Vec::<String>::new()).unwrap();
    let (s, at) = served(Workbench::new(loopback()), Serve { auth: Some(auth), ..Serve::default() }).await;
    let metadata = ModelMetadataRequest { name: NAME.into(), version: String::new() }.encode_to_vec();
    for headers in
        [vec![("Content-Type", UNARY)], vec![("Content-Type", UNARY), ("Authorization", "Bearer server-token")]]
    {
        let r = call(at, "POST", METADATA, &headers, &metadata).await;
        assert_eq!(r.status, 401, "{}", String::from_utf8_lossy(&r.body));
        assert!(String::from_utf8_lossy(&r.body).contains("unauthenticated"));
    }
    s.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_open_watch_through_the_workbench_ends_when_the_server_stops() {
    use turbo_kserve::proto::search::WatchCollectionRequest;
    let (s, at) = served(Workbench::new(loopback()), Serve::default()).await;
    // A watch on a collection nothing writes to: no message ever comes.
    let watch = WatchCollectionRequest { collection_name: "quiet".into(), min_oov_ratio: 0.0 };
    let open = open(at, "POST", WATCH, &[("Content-Type", STREAM)], &envelope(&watch.encode_to_vec())).await;
    tokio::time::sleep(Duration::from_millis(200)).await;

    let began = Instant::now();
    assert!(s.stop_within(turbo_kserve::STOP_GRACE).await, "every call ended by itself");
    assert!(began.elapsed() < turbo_kserve::STOP_GRACE, "the stop waited out the grace: {:?}", began.elapsed());
    let r = tokio::time::timeout(Duration::from_secs(10), open.finish()).await.expect("the watch ends");
    assert_eq!(r.status, 200);
    // One envelope, the end of the stream: the bridge's stop or the server's.
    assert_eq!(r.body[0], 2, "{:?}", r.body);
    let end = String::from_utf8_lossy(&r.body[5..]).into_owned();
    assert_eq!(end, r#"{"error":{"code":"unavailable","message":"the page's listener is stopping"}}"#);
}

/// The binary's stderr, read line by line until one is `last`.
#[cfg(unix)]
fn lines_until(err: &mut impl std::io::BufRead, last: &str) -> Vec<String> {
    let mut lines = Vec::new();
    loop {
        let mut line = String::new();
        assert!(err.read_line(&mut line).unwrap() > 0, "the server exited before {last:?}: {lines:#?}");
        lines.push(line.trim().to_owned());
        if line.trim() == last {
            return lines;
        }
    }
}

/// The binary: the flag opens the page on its own port, the start says
/// where, and SIGTERM closes it with the server.
#[cfg(unix)]
#[tokio::test]
async fn the_binary_serves_the_workbench_where_its_flag_says() {
    use turbo_kserve::proto::result::{CapabilitiesRequest, CapabilitiesResponse};
    let model = format!("bundle={},device=cpu,sessions=1", tiny().display());
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_turbo-kserve"))
        .args(["--listen", "127.0.0.1:0", "--workbench-listen", "127.0.0.1:0", "--model", &model])
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut err = std::io::BufReader::new(child.stderr.take().unwrap());
    let lines = lines_until(&mut err, "turbo-kserve: ready");
    let open = "turbo-kserve: workbench: open http://";
    let at = lines.iter().find_map(|l| l.strip_prefix(open)).unwrap_or_else(|| panic!("no {open:?} in {lines:#?}"));
    let at: SocketAddr = at.parse().unwrap();
    assert!(at.ip().is_loopback() && at.port() != 0, "{at}");
    assert!(!lines.iter().any(|l| l.contains("in the clear")), "{lines:#?}");

    assert_eq!(call(at, "GET", "/", &[], b"").await.status, 200);
    let r = unary(at, "/turbo.result.v1.AnalysisService/Capabilities", &CapabilitiesRequest::default()).await;
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    let served = CapabilitiesResponse::decode(r.body.as_slice()).unwrap();
    assert!(served.bundles.iter().any(|b| b.name == NAME), "{served:?}");

    // SAFETY: the child is this test's own process, still running.
    assert_eq!(unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGTERM) }, 0);
    let rest = lines_until(&mut err, "turbo-kserve: stopped");
    assert!(!rest.iter().any(|l| l.contains("were cut")), "{rest:#?}");
    assert!(child.wait().unwrap().success());
    assert!(tokio::net::TcpStream::connect(at).await.is_err(), "the workbench still listens after the stop");
}

/// Without the flag the binary opens no workbench, and a setting that
/// cannot work stops it before anything loads.
#[cfg(unix)]
#[test]
fn the_binary_opens_no_workbench_unless_asked_and_refuses_what_cannot_work() {
    let model = format!("bundle={},device=cpu,sessions=1", tiny().display());
    let bin = env!("CARGO_BIN_EXE_turbo-kserve");
    let mut child = std::process::Command::new(bin)
        .args(["--listen", "127.0.0.1:0", "--model", &model])
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut err = std::io::BufReader::new(child.stderr.take().unwrap());
    let lines = lines_until(&mut err, "turbo-kserve: ready");
    child.kill().unwrap();
    child.wait().unwrap();
    assert!(!lines.iter().any(|l| l.contains("workbench")), "{lines:#?}");

    let refused = |more: &[&str]| {
        let out = std::process::Command::new(bin)
            .args(["--listen", "127.0.0.1:0", "--model", &model])
            .args(more)
            .output()
            .unwrap();
        (out.status.code(), String::from_utf8(out.stderr).unwrap())
    };
    let (code, said) = refused(&["--workbench-listen", "127.0.0.1:0", "--workbench-allow", "/no.Such/Method"]);
    assert_eq!(code, Some(2), "{said}");
    assert!(said.starts_with("turbo-kserve: --workbench-allow /no.Such/Method: not a unary"), "{said}");
    let (code, said) = refused(&["--workbench-listen", "0.0.0.0:0", "--workbench-allow", CREATE_INDEX]);
    assert_eq!(code, Some(2), "{said}");
    assert!(said.starts_with("turbo-kserve: --workbench-listen 0.0.0.0:0: --workbench-allow forwards"), "{said}");
    let (code, said) = refused(&["--workbench-listen", "127.0.0.1:0", "--workbench-manual-dir", "/no/such/lessons"]);
    assert_eq!(code, Some(2), "{said}");
    assert!(said.starts_with("turbo-kserve: --workbench-manual-dir /no/such/lessons: no SUMMARY.md there"), "{said}");
    let (code, said) = refused(&["--workbench-user", "alice"]);
    assert_eq!(code, Some(2), "{said}");
    assert!(said.starts_with("turbo-kserve: --workbench-user needs --workbench-listen"), "{said}");
}
