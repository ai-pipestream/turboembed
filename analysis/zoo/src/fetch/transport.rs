//! The fetch transports: what serves the bytes. The zoo verifies whatever
//! a transport returns, so one needs no checks of its own.

use std::str::FromStr;

use super::sources::Keep;
use super::{unpack, verify};
use crate::index::{Artifact, File, Url};
use crate::licence::LicenceClass;

/// `url` as its `scheme://host[:port]` and the path and query after it.
#[cfg(feature = "http")]
pub(super) fn origin(url: &str) -> (&str, &str) {
    let after = url.find("://").map_or(0, |at| at + 3);
    url.split_at(url[after..].find(['/', '?', '#']).map_or(url.len(), |at| after + at))
}

/// Whether `authority` is an explicit loopback host with a non-zero port
/// (`127.0.0.1:<port>`, `[::1]:<port>`, or `localhost:<port>`) and no
/// userinfo (`@`).
#[cfg(feature = "http")]
pub(super) fn is_loopback_authority(authority: &str) -> bool {
    if authority.contains('@') {
        return false;
    }
    let port = authority
        .strip_prefix("127.0.0.1:")
        .or_else(|| authority.strip_prefix("[::1]:"))
        .or_else(|| authority.strip_prefix("localhost:"));
    port.is_some_and(|p| {
        !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) && p.parse::<u16>().is_ok_and(|n| n > 0)
    })
}

/// Fetches the bytes at an address. The zoo verifies whatever it returns,
/// so a transport needs no checks of its own; `size` is the most the zoo
/// takes from the address, so a transport can stop reading once more than
/// that arrives. For a file served compressed it is the larger of the
/// wire size and the unpacked size: a transport that decodes a
/// `Content-Encoding` hands over the file itself.
pub trait Transport {
    fn get(&self, url: &Url, size: u64) -> Result<Vec<u8>, String>;

    /// The bytes of `file`, one of `artifact`'s. The zoo asks through this
    /// call, so a transport that finds a file by its artifact, path or
    /// SHA-256 rather than by its address (a model server, a
    /// content-addressed store) overrides it. By default, [`Transport::get`]
    /// of the file's address, at most [`most_bytes`] of it. For a file
    /// with further locations ([`File::locations`]), each is asked in
    /// order and the first whose bytes verify as the file is handed over,
    /// unpacked; when none does, the error names each location and
    /// what it said, the file's own address first.
    fn get_file(&self, artifact: &Artifact, file: &File) -> Result<Vec<u8>, String> {
        if file.also.is_empty() {
            return self.get(&file.url, most_bytes(file));
        }
        let mut failed = Vec::new();
        for url in file.locations() {
            let held = self.get(url, most_bytes(file)).and_then(|bytes| {
                let bytes = unpack(artifact, file, bytes).map_err(|e| e.to_string())?;
                verify(artifact, file, &bytes).map(|()| bytes).map_err(|e| e.to_string())
            });
            match held {
                Ok(bytes) => return Ok(bytes),
                Err(e) => failed.push(format!("{url}: {e}")),
            }
        }
        Err(failed.join("; "))
    }

    /// The content-addressed store this transport reads first and fills
    /// for an artifact of `class`, as `(name, store)`, when it has one.
    fn keeper(&self, _class: LicenceClass) -> Option<(&str, &(dyn Keep + Send + Sync))> {
        None
    }
}

/// A boxed or shared transport is one too, so a list can hold sources
/// opened at run time (#1744).
impl<T: Transport + ?Sized> Transport for Box<T> {
    fn get(&self, url: &Url, size: u64) -> Result<Vec<u8>, String> {
        (**self).get(url, size)
    }

    fn get_file(&self, artifact: &Artifact, file: &File) -> Result<Vec<u8>, String> {
        (**self).get_file(artifact, file)
    }

    fn keeper(&self, class: LicenceClass) -> Option<(&str, &(dyn Keep + Send + Sync))> {
        (**self).keeper(class)
    }
}

impl<T: Transport + ?Sized> Transport for std::sync::Arc<T> {
    fn get(&self, url: &Url, size: u64) -> Result<Vec<u8>, String> {
        (**self).get(url, size)
    }

    fn get_file(&self, artifact: &Artifact, file: &File) -> Result<Vec<u8>, String> {
        (**self).get_file(artifact, file)
    }

    fn keeper(&self, class: LicenceClass) -> Option<(&str, &(dyn Keep + Send + Sync))> {
        (**self).keeper(class)
    }
}

/// The most the zoo takes for `file`: its size, or for a file served
/// compressed the larger of that and its wire size, since a transport that
/// decodes a `Content-Encoding` hands over the file itself.
pub fn most_bytes(file: &File) -> u64 {
    file.download.as_ref().map_or(file.size, |d| d.download_bytes.max(file.size))
}

/// A transport that fetches nothing: the zoo hands out only what is
/// already in its cache, still checking the licence and every digest.
pub struct Offline;

impl Transport for Offline {
    fn get(&self, _url: &Url, _size: u64) -> Result<Vec<u8>, String> {
        Err("offline: the file is not in the zoo's cache".into())
    }
}

/// How long resolving a host name and connecting may each take, TLS
/// included: thirty seconds. The resolve bound is set on its own, because
/// the connect budget in `ureq` starts only after the host name is
/// resolved; the connect value then bounds trying the resolved addresses
/// and finishing any proxy and TLS handshake. A refused host still fails
/// at once.
#[cfg(feature = "http")]
pub const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// How long one read may wait for more bytes: sixty seconds. Each read
/// starts the limit again, so a large file on a slow link still completes
/// while it keeps arriving, and a host that sends nothing fails. The bound
/// is per resolve, per connect and per read only, so no whole transfer
/// limit is set.
#[cfg(feature = "http")]
pub const READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// HTTPS through `ureq`. Redirects the server issues are followed, up to
/// 10, over HTTPS only: a redirect to a plain `http://` address is an
/// error. Where a redirect leads is not checked against the index (a
/// GitHub release, for one, redirects to another host). The zoo checks
/// the bytes by size, SHA-256 and SHA-512 ([`verify`]), so a file it keeps
/// holds the bytes the index records wherever a redirect led. Reads at most one byte more
/// than the index expects, enough for the size check to fail on a longer
/// body without holding all of it. Asks for the bytes unencoded
/// (`Accept-Encoding: identity`); a server that encodes them anyway may
/// have them decoded on the way, and the zoo keeps those when they verify
/// as the file ([`unpack`]). Resolving a host name and connecting are
/// each bounded by `CONNECT_TIMEOUT` and each read by `READ_TIMEOUT`,
/// with no limit on a whole transfer.
#[cfg(feature = "http")]
pub struct Http {
    agent: ureq::Agent,
}

#[cfg(feature = "http")]
impl Http {
    /// HTTPS with the default (WebPki) root certificates.
    pub fn new() -> Http {
        Http { agent: default_agent().clone() }
    }

    /// As [`Http::new`], and each request, the body included, fails once
    /// it has taken `limit`: for a caller that must not wait without end on
    /// a host that keeps sending slowly (a server's start).
    pub fn with_call_limit(limit: std::time::Duration) -> Http {
        Http { agent: config().https_only(true).timeout_per_call(Some(limit)).build().into() }
    }

    /// HTTPS trusting only the PEM-encoded certificates in `bundle`: the CA
    /// of a self-hosted artifact mirror, for example. Every
    /// `-----BEGIN CERTIFICATE-----` block must parse. The public roots are
    /// not in the set, so a deployment mixing public and mirrored artifacts
    /// keeps the default transport for the public ones.
    pub fn with_root_ca_bundle_pem(bundle: &[u8]) -> Result<Http, String> {
        let mut certs = Vec::new();
        let mut rest = bundle;
        const BEGIN: &[u8] = b"-----BEGIN CERTIFICATE-----";
        const END: &[u8] = b"-----END CERTIFICATE-----";
        while !rest.is_empty() {
            let Some(b) = rest.windows(BEGIN.len()).position(|w| w == BEGIN) else { break };
            let after = &rest[b..];
            let Some(e) = after.windows(END.len()).position(|w| w == END) else { break };
            let end = e + END.len();
            certs.push(ureq::tls::Certificate::from_pem(&after[..end]).map_err(|e| e.to_string())?);
            rest = &after[end..];
        }
        if certs.is_empty() {
            return Err("no PEM certificate block in the CA bundle".into());
        }
        let tls = ureq::tls::TlsConfig::builder().root_certs(ureq::tls::RootCerts::new_with_certs(&certs)).build();
        Ok(Http { agent: config().https_only(true).tls_config(tls).build().into() })
    }
}

#[cfg(feature = "http")]
impl Default for Http {
    fn default() -> Http {
        Http::new()
    }
}

#[cfg(feature = "http")]
impl Transport for Http {
    fn get(&self, url: &Url, size: u64) -> Result<Vec<u8>, String> {
        read(&self.agent, url.as_str(), size)
    }
}

/// A transport that serves every fetch from one mirror: `<base>` joined
/// with the indexed URL's host and path, so a mirror of several origins
/// keeps them apart (`https://host/x` becomes `<base>/host/x`). The zoo's
/// digest checks still run on what the mirror serves.
pub struct Mirror<T> {
    base: String,
    inner: T,
}

impl<T> Mirror<T> {
    /// A mirror of every URL at `base` (an `https://` address), fetched
    /// through `inner`. The base must not contain a query or fragment.
    pub fn new(base: &str, inner: T) -> Result<Mirror<T>, String> {
        let base = Url::from_str(base).map_err(|e| e.to_string())?;
        if base.as_str().contains('?') || base.as_str().contains('#') {
            return Err("a mirror base must not contain a query or fragment".into());
        }
        Ok(Mirror { base: base.as_str().trim_end_matches('/').to_owned(), inner })
    }

    /// The mirror address of an indexed URL.
    pub fn rewrite(&self, url: &Url) -> Url {
        let stripped = url.as_str().strip_prefix("https://").expect("an https URL");
        Url::from_str(&format!("{}/{}", self.base, stripped)).expect("the mirror join is a valid URL")
    }
}

impl<T: Transport> Transport for Mirror<T> {
    fn get(&self, url: &Url, size: u64) -> Result<Vec<u8>, String> {
        self.inner.get(&self.rewrite(url), size)
    }

    fn keeper(&self, class: LicenceClass) -> Option<(&str, &(dyn Keep + Send + Sync))> {
        self.inner.keeper(class)
    }
}

/// One GET through `agent`, reading at most `size` and one byte more.
/// The error keeps `ureq`'s own wording: the zoo names `url` when it wraps
/// the error, so the address is not added here as well.
#[cfg(feature = "http")]
fn read(agent: &ureq::Agent, url: &str, size: u64) -> Result<Vec<u8>, String> {
    let fail = |e: ureq::Error| e.to_string();
    let mut resp = agent.get(url).call().map_err(fail)?;
    resp.body_mut().with_config().limit(size.saturating_add(1)).read_to_vec().map_err(fail)
}

/// Shared settings for bundle, eval and the zoo's HTTP, Drive, OCI, S3
/// and OAuth agents. Start with at most 10 redirects, [`CONNECT_TIMEOUT`]
/// and [`READ_TIMEOUT`], leaving encoding and whole-transfer limits to
/// each caller.
#[cfg(feature = "http")]
pub fn agent_config() -> ureq::config::ConfigBuilder<ureq::typestate::AgentScope> {
    agent_config_with(CONNECT_TIMEOUT, READ_TIMEOUT)
}

/// [`agent_config`] with custom connect and per-read timeouts.
#[cfg(feature = "http")]
pub fn agent_config_with(
    connect: std::time::Duration,
    per_read: std::time::Duration,
) -> ureq::config::ConfigBuilder<ureq::typestate::AgentScope> {
    ureq::Agent::config_builder()
        .max_redirects(10)
        .timeout_resolve(Some(connect))
        .timeout_connect(Some(connect))
        .timeout_per_read(Some(per_read))
}

/// `ureq`'s defaults with at most 10 redirects followed, the bytes asked
/// for unencoded, and [`CONNECT_TIMEOUT`] and [`READ_TIMEOUT`]. No whole
/// transfer limit is set.
#[cfg(feature = "http")]
fn config() -> ureq::config::ConfigBuilder<ureq::typestate::AgentScope> {
    config_with_timeouts(CONNECT_TIMEOUT, READ_TIMEOUT)
}

/// [`config`] with other timeouts, so a test can use short ones. The other
/// fetch transports build on it too, so they share the same bounds.
#[cfg(feature = "http")]
pub(super) fn config_with_timeouts(
    connect: std::time::Duration,
    per_read: std::time::Duration,
) -> ureq::config::ConfigBuilder<ureq::typestate::AgentScope> {
    agent_config_with(connect, per_read).accept_encoding("identity")
}

/// The default agent [`Http::new`] shares: [`config`], with every request
/// and every redirect restricted to HTTPS.
#[cfg(feature = "http")]
fn default_agent() -> &'static ureq::Agent {
    static AGENT: std::sync::OnceLock<ureq::Agent> = std::sync::OnceLock::new();
    AGENT.get_or_init(|| config().https_only(true).build().into())
}

#[cfg(all(test, feature = "http"))]
mod tests;
