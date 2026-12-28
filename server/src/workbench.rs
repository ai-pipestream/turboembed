//! The workbench listener (`--workbench-listen`, off by default;
//! docs/demo.md, In the server): the page and the Connect bridge of
//! `turbo-web`, run in this process on a port of their own.
//!
//! The bridge is a gRPC client of this server's own listener and nothing
//! more: it forwards each call's protobuf bytes unchanged, so the gRPC
//! code path is the one every other client takes. The reads are
//! forwarded, a method that changes the server only when named, and off
//! loopback a write needs a token, as for `turbo-kserve-demo`.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

pub use turbo_web::{Allow, ClientIdentity, UpstreamTls};

use crate::Server;
use crate::tls::TlsConfig;

/// The flag that turns the listener on, which every refusal here names.
const FLAG: &str = "--workbench-listen";

/// The bearer token every call through the workbench must carry. Its
/// text is never printed.
#[derive(Clone, PartialEq, Eq)]
pub struct Token(pub String);

impl std::fmt::Debug for Token {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Token(not shown)")
    }
}

/// Where the workbench listens and what its bridge forwards.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Workbench {
    /// `--workbench-listen`: the page's own address, never the gRPC one.
    pub listen: SocketAddr,
    /// The reads, and each method of `--workbench-allow`.
    pub allow: Allow,
    /// `--workbench-token-file`: required off loopback once a write is
    /// allowed.
    pub token: Option<Token>,
    /// `--workbench-user`: who the page's licence acceptances and
    /// installs are for.
    pub user: Option<String>,
    /// How the bridge calls a gRPC listener that serves TLS: the CA that
    /// signed `--tls-cert`, and its own client identity under
    /// `--tls-client-ca`.
    pub server_tls: Option<UpstreamTls>,
    /// `--workbench-manual-dir`: a folder of lessons served under
    /// `/learn/` in place of the ones built in, read on each request.
    pub manual_dir: Option<std::path::PathBuf>,
}

impl Workbench {
    /// A workbench on `listen` that forwards the reads, with no token.
    pub fn new(listen: SocketAddr) -> Workbench {
        Workbench { listen, allow: Allow::default(), token: None, user: None, server_tls: None, manual_dir: None }
    }

    /// Refuses a workbench that could not serve beside a gRPC listener
    /// with `tls`: each refusal names the flag to add or drop.
    pub fn check(&self, tls: Option<&TlsConfig>) -> Result<(), String> {
        let listen = self.listen;
        if !listen.ip().is_loopback() && self.allow.writes() && self.token.is_none() {
            return Err(format!(
                "{FLAG} {listen}: --workbench-allow forwards a method that changes the server, so off loopback \
                 --workbench-token-file is required"
            ));
        }
        match (tls, &self.server_tls) {
            (None, None) => Ok(()),
            (None, Some(_)) => Err("--workbench-server-tls-ca needs --tls-cert and --tls-key: the gRPC listener \
                                    it would verify does not serve TLS"
                .into()),
            (Some(_), None) => Err(format!(
                "{FLAG}: the gRPC listener serves TLS, and the workbench calls it as any client does, so it needs \
                 --workbench-server-tls-ca"
            )),
            (Some(TlsConfig { client_ca: Some(_), .. }), Some(UpstreamTls { identity: None, .. })) => Err(format!(
                "{FLAG}: --tls-client-ca asks every client for a certificate, so the workbench needs \
                 --workbench-server-tls-cert and --workbench-server-tls-key"
            )),
            (Some(_), Some(_)) => Ok(()),
        }
    }

    /// Starts the listener in front of the gRPC listener bound at `grpc`.
    /// A failure, a port that does not bind included, names the flag.
    pub(crate) async fn start(
        self,
        grpc: SocketAddr,
        tls: Option<&TlsConfig>,
        limits: turbo_web::Limits,
    ) -> Result<turbo_web::Demo, String> {
        self.check(tls)?;
        let scheme = if tls.is_some() { "https" } else { "http" };
        let server = format!("{scheme}://{}", dial(grpc));
        let options = turbo_web::Options {
            limits,
            allow: self.allow,
            token: self.token.map(|t| t.0),
            user: self.user,
            upstream_tls: self.server_tls,
            manual_dir: self.manual_dir,
            ..turbo_web::Options::default()
        };
        turbo_web::Demo::start_with(self.listen, &server, options).await.map_err(|e| match e {
            e if e.starts_with("the manual folder") => format!("--workbench-manual-dir: {e}"),
            e => format!("{FLAG}: {e}"),
        })
    }
}

/// The address a person opens the page at, as the server prints it: the
/// workbench's own, or the loopback address of its family when it listens
/// on every address, since a browser cannot open `0.0.0.0` or `[::]`.
pub fn open_at(listening: SocketAddr) -> SocketAddr {
    dial(listening)
}

/// The address to call the gRPC listener at: its own, or the loopback
/// address of its family when it listens on every address.
fn dial(grpc: SocketAddr) -> SocketAddr {
    let ip = match grpc.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(ip) if ip.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        ip => ip,
    };
    SocketAddr::new(ip, grpc.port())
}

impl Server {
    /// The bound address of the workbench when `--workbench-listen` is
    /// configured.
    pub fn workbench_addr(&self) -> Option<SocketAddr> {
        self.workbench.as_ref().map(turbo_web::Demo::local_addr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tls(client_ca: bool) -> TlsConfig {
        TlsConfig { cert: "cert.pem".into(), key: "key.pem".into(), client_ca: client_ca.then(|| "ca.pem".into()) }
    }

    fn server_tls(identity: bool) -> UpstreamTls {
        let identity = identity.then(|| ClientIdentity { cert: "client.pem".into(), key: "client.key".into() });
        UpstreamTls { ca: "ca.pem".into(), identity, server_name: None }
    }

    #[test]
    fn a_listener_on_every_address_is_called_on_loopback() {
        let at = |a: &str| dial(a.parse().unwrap()).to_string();
        assert_eq!(at("0.0.0.0:8081"), "127.0.0.1:8081");
        assert_eq!(at("[::]:8081"), "[::1]:8081");
        assert_eq!(at("192.0.2.7:8081"), "192.0.2.7:8081");
        assert_eq!(at("127.0.0.1:9"), "127.0.0.1:9");
    }

    #[test]
    fn the_page_is_opened_on_loopback_when_the_workbench_listens_on_every_address() {
        let at = |a: &str| open_at(a.parse().unwrap()).to_string();
        assert_eq!(at("0.0.0.0:8080"), "127.0.0.1:8080");
        assert_eq!(at("[::]:8080"), "[::1]:8080");
        assert_eq!(at("192.0.2.7:8080"), "192.0.2.7:8080");
        assert_eq!(at("127.0.0.1:8080"), "127.0.0.1:8080");
    }

    #[test]
    fn tls_on_the_grpc_listener_and_the_workbench_go_together() {
        let mut w = Workbench::new("127.0.0.1:0".parse().unwrap());
        w.check(None).unwrap();
        let e = w.check(Some(&tls(false))).unwrap_err();
        assert!(e.starts_with("--workbench-listen: the gRPC listener serves TLS") && e.ends_with("-tls-ca"), "{e}");
        w.server_tls = Some(server_tls(false));
        w.check(Some(&tls(false))).unwrap();
        let e = w.check(Some(&tls(true))).unwrap_err();
        assert!(e.contains("--workbench-server-tls-cert and --workbench-server-tls-key"), "{e}");
        let e = w.check(None).unwrap_err();
        assert!(e.starts_with("--workbench-server-tls-ca needs --tls-cert and --tls-key"), "{e}");
        w.server_tls = Some(server_tls(true));
        w.check(Some(&tls(true))).unwrap();
        w.check(Some(&tls(false))).unwrap();
    }

    #[test]
    fn a_token_is_never_printed() {
        let mut w = Workbench::new("127.0.0.1:0".parse().unwrap());
        w.token = Some(Token("s3cret-value".into()));
        assert!(!format!("{w:?}").contains("s3cret"), "{w:?}");
    }
}
