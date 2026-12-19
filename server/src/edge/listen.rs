//! The edge's listener: plain TCP, or TLS with the gRPC listener's own
//! certificate, key and client CA (`--tls-cert`, `--tls-key`,
//! `--tls-client-ca`), so a server that asks its gRPC callers for a
//! client certificate asks its JSON callers for one too. It speaks
//! HTTP/1.1. A TLS handshake runs off the accept loop, so a client that
//! never finishes one holds only its own connection, and only for
//! `HANDSHAKE`. Reading a request head (or waiting on an idle keep-alive
//! connection for the next head) is bounded by `HEAD_READ`.

use std::convert::Infallible;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::Request;
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio::task::{JoinHandle, JoinSet};

use super::Edge;
use crate::tls::TlsConfig;

/// How long a client has to send a complete HTTP/1.1 request head, on a
/// new connection or between keep-alive requests, before the listener
/// closes the connection.
const HEAD_READ: Duration = Duration::from_secs(10);

/// Serves `edge` on `tcp` until `stopped` resolves, then lets the
/// requests in flight finish.
pub(crate) fn spawn(
    tcp: TcpListener,
    tls: Option<&TlsConfig>,
    edge: Arc<Edge>,
    stopped: impl Future<Output = ()> + Send + 'static,
) -> Result<JoinHandle<()>, String> {
    let Some(tls) = tls else {
        return Ok(tokio::spawn(serve_plain(tcp, edge, stopped)));
    };
    let listener = secure::Listener::new(tcp, secure::config(tls)?).map_err(|e| format!("HTTP listener: {e}"))?;
    Ok(tokio::spawn(serve_tls(listener, edge, stopped)))
}

async fn serve_plain(tcp: TcpListener, edge: Arc<Edge>, stopped: impl Future<Output = ()>) {
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let mut conns = JoinSet::new();
    let mut stopped = std::pin::pin!(stopped);
    loop {
        tokio::select! {
            biased;
            () = &mut stopped => break,
            accepted = tcp.accept() => match accepted {
                Ok((conn, _)) => {
                    // Without TCP_NODELAY an answer written in two segments waits
                    // for the client's delayed ACK, as on the gRPC listener.
                    let _ = conn.set_nodelay(true);
                    spawn_conn(&mut conns, conn, edge.clone(), shutdown_rx.clone());
                }
                Err(_) => {
                    // Out of descriptors and the like: wait, then go on.
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            },
            Some(_) = conns.join_next(), if !conns.is_empty() => {}
        }
    }
    // Close the socket before draining, so a new client is refused at
    // once instead of waiting in the accept backlog.
    drop(tcp);
    let _ = shutdown_tx.send(true);
    while conns.join_next().await.is_some() {}
}

async fn serve_tls(mut listener: secure::Listener, edge: Arc<Edge>, stopped: impl Future<Output = ()>) {
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let mut conns = JoinSet::new();
    let mut stopped = std::pin::pin!(stopped);
    loop {
        tokio::select! {
            biased;
            () = &mut stopped => break,
            accepted = listener.accept() => match accepted {
                Some(conn) => spawn_conn(&mut conns, conn, edge.clone(), shutdown_rx.clone()),
                None => break,
            },
            Some(_) = conns.join_next(), if !conns.is_empty() => {}
        }
    }
    listener.stop();
    let _ = shutdown_tx.send(true);
    while conns.join_next().await.is_some() {}
}

fn spawn_conn<I>(conns: &mut JoinSet<()>, io: I, edge: Arc<Edge>, mut shutdown: watch::Receiver<bool>)
where
    I: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    conns.spawn(async move {
        let mut builder = http1::Builder::new();
        builder.timer(TokioTimer::new()).header_read_timeout(HEAD_READ);
        let service = service_fn(move |req: Request<Incoming>| {
            let edge = edge.clone();
            async move { Ok::<_, Infallible>(edge.answer(req.map(Body::new)).await) }
        });
        let conn = builder.serve_connection(TokioIo::new(io), service);
        let mut conn = std::pin::pin!(conn);
        let wait_stop = async {
            let _ = shutdown.wait_for(|&done| done).await;
        };
        tokio::select! {
            biased;
            _ = conn.as_mut() => {}
            () = wait_stop => {
                conn.as_mut().graceful_shutdown();
                let _ = conn.await;
            }
        }
    });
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

        pub(super) async fn accept(&mut self) -> Option<TcpStream> {
            match *self {}
        }

        pub(super) fn stop(self) {
            match self {}
        }
    }
}

#[cfg(feature = "tls")]
mod secure {
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Duration;

    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::mpsc;
    use tokio::task::JoinHandle;
    use tokio_rustls::TlsAcceptor;
    use tokio_rustls::rustls::crypto::aws_lc_rs;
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
        let provider = Arc::new(aws_lc_rs::default_provider());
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

    /// Connections that finished their handshake.
    pub(super) struct Listener {
        ready: mpsc::Receiver<TlsStream<TcpStream>>,
        accepting: JoinHandle<()>,
    }

    impl Listener {
        pub(super) fn new(tcp: TcpListener, config: Arc<ServerConfig>) -> std::io::Result<Listener> {
            let acceptor = TlsAcceptor::from(config);
            let (tx, ready) = mpsc::channel(64);
            let accepting = tokio::spawn(async move {
                loop {
                    let (conn, _) = match tcp.accept().await {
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
                            let _ = tx.send(conn).await;
                        }
                    });
                }
            });
            Ok(Listener { ready, accepting })
        }

        pub(super) async fn accept(&mut self) -> Option<TlsStream<TcpStream>> {
            self.ready.recv().await
        }

        pub(super) fn stop(self) {
            // Dropping `self` aborts the accept task and closes `ready`.
        }
    }

    impl Drop for Listener {
        fn drop(&mut self) {
            self.accepting.abort();
        }
    }
}
