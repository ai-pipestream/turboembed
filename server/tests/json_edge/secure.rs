//! The edge's listener under the server's TLS: the gRPC listener's
//! certificate serves it, and where gRPC callers must present a client
//! certificate, JSON callers must too.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use serde_json::json;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;
use tokio_rustls::rustls::crypto::aws_lc_rs;
use tokio_rustls::rustls::pki_types::pem::PemObject;
use tokio_rustls::rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};
use tokio_rustls::rustls::{ClientConfig, RootCertStore};
use turbo_kserve::tls::TlsConfig;

use crate::json_edge::certs::*;
use crate::json_edge::http::{JSON, Reply, send};
use crate::json_edge::kserve::*;
use crate::json_edge::{EMBEDDINGS, MODELS, edge};

struct Pems(PathBuf);

impl Pems {
    fn write(tag: &str) -> Pems {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("../target/json-edge-tests/tls-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, pem) in [("server.pem", SERVER_CERT_PEM), ("server.key", SERVER_KEY_PEM), ("ca.pem", CLIENT_CA_PEM)]
        {
            std::fs::write(dir.join(name), pem).unwrap();
        }
        Pems(dir)
    }

    fn config(&self, client_ca: bool) -> TlsConfig {
        TlsConfig {
            cert: self.0.join("server.pem"),
            key: self.0.join("server.key"),
            client_ca: client_ca.then(|| self.0.join("ca.pem")),
        }
    }
}

impl Drop for Pems {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Connects a TLS stream to `addr`, trusting the test server CA and
/// presenting the test client certificate when `identity` says so.
async fn connect_tls(addr: SocketAddr, identity: bool) -> std::io::Result<tokio_rustls::client::TlsStream<TcpStream>> {
    let mut roots = RootCertStore::empty();
    roots.add(CertificateDer::from_pem_slice(SERVER_CA_PEM.as_bytes()).unwrap()).unwrap();
    let builder = ClientConfig::builder_with_provider(Arc::new(aws_lc_rs::default_provider()))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(roots);
    let config = if identity {
        let cert = CertificateDer::from_pem_slice(CLIENT_CERT_PEM.as_bytes()).unwrap();
        let key = PrivateKeyDer::from_pem_slice(CLIENT_KEY_PEM.as_bytes()).unwrap();
        builder.with_client_auth_cert(vec![cert], key).unwrap()
    } else {
        builder.with_no_client_auth()
    };
    let tcp = TcpStream::connect(addr).await?;
    let name = ServerName::try_from("localhost").unwrap();
    TlsConnector::from(Arc::new(config)).connect(name, tcp).await
}

/// One request over TLS to `addr`, trusting the test server CA and
/// presenting the test client certificate when `identity` says so.
async fn https(
    addr: SocketAddr,
    identity: bool,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
) -> std::io::Result<Reply> {
    let stream = connect_tls(addr, identity).await?;
    send(stream, method, path, &[JSON], body).await
}

async fn serve_tls(tls: TlsConfig) -> (Server, SocketAddr) {
    let serve = edge(Serve { tls: Some(tls), ..Serve::default() });
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![model(&tiny(), 1)], MAX, serve).await.unwrap();
    s.load().await.unwrap();
    let addr = s.http_addr().unwrap();
    (s, addr)
}

#[tokio::test]
async fn the_edge_serves_tls_with_the_servers_certificate() {
    let pems = Pems::write("server");
    let (s, addr) = serve_tls(pems.config(false)).await;
    let body = json!({ "model": NAME, "input": ["hello world", "again"] }).to_string();
    let reply = https(addr, false, "POST", EMBEDDINGS, Some(body.as_bytes())).await.unwrap();
    assert_eq!((reply.status, reply.json()["data"].as_array().map(Vec::len)), (200, Some(2)));
    assert_eq!(https(addr, false, "GET", MODELS, None).await.unwrap().json()["data"][0]["id"], NAME);
    // Plain HTTP is not spoken on a TLS listener.
    let plain = send(TcpStream::connect(addr).await.unwrap(), "GET", MODELS, &[], None).await;
    assert!(plain.is_err(), "{plain:?}");
    s.stop().await;
}

#[tokio::test]
async fn a_client_ca_asks_json_callers_for_a_certificate_too() {
    let pems = Pems::write("mtls");
    let (s, addr) = serve_tls(pems.config(true)).await;
    let reply = https(addr, true, "GET", MODELS, None).await.unwrap();
    assert_eq!((reply.status, reply.json()["data"][0]["id"].as_str()), (200, Some(NAME)));
    let body = json!({ "model": NAME, "input": "hello world" }).to_string();
    assert_eq!(https(addr, true, "POST", EMBEDDINGS, Some(body.as_bytes())).await.unwrap().status, 200);
    // No certificate, no answer: the handshake or the first read fails.
    for (method, path, body) in [("GET", MODELS, None), ("POST", EMBEDDINGS, Some(body.as_bytes()))] {
        let anonymous = https(addr, false, method, path, body).await;
        assert!(anonymous.is_err(), "{anonymous:?}");
    }
    s.stop().await;
}

/// A TLS client that completes the handshake and sends only half a
/// request head is closed by the listener once the head-read timer fires.
#[tokio::test(start_paused = true)]
async fn a_slow_request_head_over_tls_is_closed_within_the_timer() {
    let pems = Pems::write("slow-head");
    let (s, addr) = serve_tls(pems.config(false)).await;
    let mut stream = connect_tls(addr, false).await.unwrap();
    stream.write_all(b"GET /v1/models HTTP/1.1\r\nHost: loc").await.unwrap();
    stream.flush().await.unwrap();

    for _ in 0..50 {
        tokio::task::yield_now().await;
    }
    assert!(tls_still_open(&mut stream), "TLS head closed before the 10 second timer");
    tokio::time::advance(Duration::from_secs(11)).await;

    let mut buf = Vec::new();
    let closed = tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut buf))
        .await
        .expect("TLS listener did not close stalled head connection");
    // Dropping the server's TlsStream closes the socket (EOF or UnexpectedEof).
    if let Err(e) = &closed {
        assert_eq!(e.kind(), std::io::ErrorKind::UnexpectedEof, "unexpected TLS close error: {e:?}");
    }
    assert!(buf.is_empty(), "expected no HTTP response body, got {} bytes", buf.len());

    assert_eq!(https(addr, false, "GET", MODELS, None).await.unwrap().status, 200);
    s.stop().await;
}

/// Pending means the listener has neither answered nor closed. One poll
/// with a noop waker, so a paused runtime is not parked on the head timer.
fn tls_still_open(stream: &mut tokio_rustls::client::TlsStream<TcpStream>) -> bool {
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    let mut buf = [0u8; 64];
    let mut read = tokio::io::ReadBuf::new(&mut buf);
    std::pin::Pin::new(stream).poll_read(&mut cx, &mut read).is_pending()
}

/// A TLS head that is still unfinished at 9 seconds is open, and one
/// that then finishes is served. Real time resumes for the rest of the
/// head so the IO driver can deliver it before the paused clock jumps
/// the remaining second onto the timer. The plain listener covers the
/// close after 10 seconds with the same builder.
#[tokio::test]
async fn a_request_head_inside_the_window_is_served_over_tls() {
    let pems = Pems::write("inside-head");
    let (s, addr) = serve_tls(pems.config(false)).await;
    tokio::time::pause();
    let mut stream = connect_tls(addr, false).await.unwrap();
    stream.write_all(b"GET /v1/models HTTP/1.1\r\nHost: ").await.unwrap();
    stream.flush().await.unwrap();
    for _ in 0..50 {
        tokio::task::yield_now().await;
    }
    tokio::time::advance(Duration::from_secs(9)).await;
    assert!(tls_still_open(&mut stream), "TLS head closed before 10 seconds");
    tokio::time::resume();
    stream.write_all(b"127.0.0.1\r\n\r\n").await.unwrap();
    stream.flush().await.unwrap();
    let reply = crate::json_edge::timeouts::read_one(&mut stream).await;
    assert_eq!(reply.status, 200, "a TLS head completed inside 10 seconds is served");
    s.stop().await;
}

/// Idle keep-alive on TLS is the same 10 second head timer as plain TCP.
#[tokio::test]
async fn a_second_kept_alive_request_works_over_tls_until_the_idle_timer() {
    let pems = Pems::write("keep-alive");
    let (s, addr) = serve_tls(pems.config(false)).await;
    tokio::time::pause();
    let mut stream = connect_tls(addr, false).await.unwrap();
    let head = b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    stream.write_all(head).await.unwrap();
    stream.flush().await.unwrap();
    let first = crate::json_edge::timeouts::read_one(&mut stream).await;
    assert_eq!(first.status, 200);
    for _ in 0..50 {
        tokio::task::yield_now().await;
    }
    tokio::time::advance(Duration::from_secs(9)).await;
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
    stream.write_all(head).await.unwrap();
    stream.flush().await.unwrap();
    let second = crate::json_edge::timeouts::read_one(&mut stream).await;
    assert_eq!(second.status, 200, "a second TLS request inside the idle window is served");
    for _ in 0..50 {
        tokio::task::yield_now().await;
    }
    tokio::time::advance(Duration::from_secs(11)).await;
    for _ in 0..20 {
        tokio::task::yield_now().await;
    }
    let mut buf = [0u8; 32];
    match stream.read(&mut buf).await {
        Ok(0) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {}
        other => panic!("expected the TLS listener to close the idle connection, got {other:?}"),
    }
    s.stop().await;
}
