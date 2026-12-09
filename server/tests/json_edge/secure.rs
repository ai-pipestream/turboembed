//! The edge's listener under the server's TLS: the gRPC listener's
//! certificate serves it, and where gRPC callers must present a client
//! certificate, JSON callers must too.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;
use tokio_rustls::rustls::crypto::ring;
use tokio_rustls::rustls::pki_types::pem::PemObject;
use tokio_rustls::rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};
use tokio_rustls::rustls::{ClientConfig, RootCertStore};
use turbo_kserve::tls::TlsConfig;

use crate::certs::*;
use crate::http::{JSON, Reply, send};
use crate::kserve::*;
use crate::{EMBEDDINGS, MODELS, edge};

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
    let builder = ClientConfig::builder_with_provider(Arc::new(ring::default_provider()))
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

    for _ in 0..10 {
        tokio::task::yield_now().await;
    }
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
