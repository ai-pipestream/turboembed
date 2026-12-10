//! The edge's listener: plain TCP, or TLS with the gRPC listener's own
//! certificate, key and client CA (`--tls-cert`, `--tls-key`,
//! `--tls-client-ca`), so a server that asks its gRPC callers for a
//! client certificate asks its JSON callers for one too. It speaks
//! HTTP/1.1. A TLS handshake runs off the accept loop, so a client that
//! never finishes one holds only its own connection, and only for
//! `HANDSHAKE`.

use std::future::Future;

use axum::Router;
use axum::serve::ListenerExt;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

use crate::tls::TlsConfig;

/// Serves `router` on `tcp` until `stopped` resolves, then lets the
/// requests in flight finish.
pub(crate) fn spawn(
    tcp: TcpListener,
    tls: Option<&TlsConfig>,
    router: Router,
    stopped: impl Future<Output = ()> + Send + 'static,
) -> Result<JoinHandle<()>, String> {
    let Some(tls) = tls else {
        // Without TCP_NODELAY an answer written in two segments waits for
        // the client's delayed ACK, as on the gRPC listener.
        let listener = tcp.tap_io(|conn| {
            let _ = conn.set_nodelay(true);
        });
        return Ok(tokio::spawn(async move {
            let _ = axum::serve(listener, router).with_graceful_shutdown(stopped).await;
        }));
    };
    let listener = secure::Listener::new(tcp, secure::config(tls)?).map_err(|e| format!("HTTP listener: {e}"))?;
    Ok(tokio::spawn(async move {
        let _ = axum::serve(listener, router).with_graceful_shutdown(stopped).await;
    }))
}

#[cfg(not(feature = "tls"))]
mod secure {
    use tokio::net::{TcpListener, TcpStream};

    /// Never made: a build without the `tls` feature refuses `--tls-cert`.
    pub(super) enum Listener {}

    pub(super) fn config(_: &crate::tls::TlsConfig) -> Result<(), String> {
        Err("this turbo-kserve was built without the tls feature, so it cannot serve TLS".into())
    }

    impl Listener {
        pub(super) fn new(_: TcpListener, _: ()) -> std::io::Result<Listener> {
            Err(std::io::ErrorKind::Unsupported.into())
        }
    }

    impl axum::serve::Listener for Listener {
        type Io = TcpStream;
        type Addr = std::net::SocketAddr;

        async fn accept(&mut self) -> (Self::Io, Self::Addr) {
            match *self {}
        }

        fn local_addr(&self) -> std::io::Result<Self::Addr> {
            match *self {}
        }
    }
}

#[cfg(feature = "tls")]
mod secure {
    use std::net::SocketAddr;
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Duration;

    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::mpsc;
    use tokio::task::JoinHandle;
    use tokio_rustls::TlsAcceptor;
    use tokio_rustls::rustls::crypto::ring;
    use tokio_rustls::rustls::pki_types::pem::PemObject;
    use tokio_rustls::rustls::pki_types::{CertificateDer, PrivateKeyDer};
    use tokio_rustls::rustls::server::WebPkiClientVerifier;
    use tokio_rustls::rustls::{RootCertStore, ServerConfig};
    use tokio_rustls::server::TlsStream;

    use crate::tls::TlsConfig;

    const HANDSHAKE: Duration = Duration::from_secs(10);

    fn certificates(flag: &str, path: &Path) -> Result<Vec<CertificateDer<'static>>, String> {
        let certs = CertificateDer::pem_file_iter(path)
            .and_then(|i| i.collect::<Result<Vec<_>, _>>())
            .map_err(|e| format!("{flag} {}: {e}", path.display()))?;
        if certs.is_empty() {
            return Err(format!("{flag} {}: no certificate", path.display()));
        }
        Ok(certs)
    }

    /// The server side of TLS 1.2 and 1.3 with `tls`'s certificate. With a
    /// client CA, a client must present a certificate that CA signed.
    pub(super) fn config(tls: &TlsConfig) -> Result<Arc<ServerConfig>, String> {
        let provider = Arc::new(ring::default_provider());
        let certs = certificates("--tls-cert", &tls.cert)?;
        let key =
            PrivateKeyDer::from_pem_file(&tls.key).map_err(|e| format!("--tls-key {}: {e}", tls.key.display()))?;
        let builder = ServerConfig::builder_with_provider(provider.clone())
            .with_safe_default_protocol_versions()
            .map_err(|e| format!("TLS configuration: {e}"))?;
        let builder = match &tls.client_ca {
            None => builder.with_no_client_auth(),
            Some(ca) => {
                let mut roots = RootCertStore::empty();
                for cert in certificates("--tls-client-ca", ca)? {
                    roots.add(cert).map_err(|e| format!("--tls-client-ca {}: {e}", ca.display()))?;
                }
                let verifier = WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider)
                    .build()
                    .map_err(|e| format!("--tls-client-ca {}: {e}", ca.display()))?;
                builder.with_client_cert_verifier(verifier)
            }
        };
        let mut config = builder.with_single_cert(certs, key).map_err(|e| format!("TLS configuration: {e}"))?;
        config.alpn_protocols = vec![b"http/1.1".to_vec()];
        Ok(Arc::new(config))
    }

    /// Connections that finished their handshake, for `axum::serve`.
    pub(super) struct Listener {
        ready: mpsc::Receiver<(TlsStream<TcpStream>, SocketAddr)>,
        addr: SocketAddr,
        accepting: JoinHandle<()>,
    }

    impl Listener {
        pub(super) fn new(tcp: TcpListener, config: Arc<ServerConfig>) -> std::io::Result<Listener> {
            let addr = tcp.local_addr()?;
            let acceptor = TlsAcceptor::from(config);
            let (tx, ready) = mpsc::channel(64);
            let accepting = tokio::spawn(async move {
                loop {
                    let (conn, peer) = match tcp.accept().await {
                        Ok(c) => c,
                        Err(_) => {
                            // Out of descriptors and the like: wait, then go on.
                            tokio::time::sleep(Duration::from_millis(50)).await;
                            continue;
                        }
                    };
                    let _ = conn.set_nodelay(true);
                    let (acceptor, tx) = (acceptor.clone(), tx.clone());
                    tokio::spawn(async move {
                        if let Ok(Ok(conn)) = tokio::time::timeout(HANDSHAKE, acceptor.accept(conn)).await {
                            let _ = tx.send((conn, peer)).await;
                        }
                    });
                }
            });
            Ok(Listener { ready, addr, accepting })
        }
    }

    impl axum::serve::Listener for Listener {
        type Io = TlsStream<TcpStream>;
        type Addr = SocketAddr;

        async fn accept(&mut self) -> (Self::Io, Self::Addr) {
            match self.ready.recv().await {
                Some(c) => c,
                None => std::future::pending().await,
            }
        }

        fn local_addr(&self) -> std::io::Result<SocketAddr> {
            Ok(self.addr)
        }
    }

    impl Drop for Listener {
        fn drop(&mut self) {
            self.accepting.abort();
        }
    }
}
