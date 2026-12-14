//! The fetch transports: what serves the bytes. The zoo verifies whatever
//! a transport returns, so one needs no checks of its own.

use std::str::FromStr;

use super::{unpack, verify};
use crate::index::{Artifact, File, Url};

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
}

impl<T: Transport + ?Sized> Transport for std::sync::Arc<T> {
    fn get(&self, url: &Url, size: u64) -> Result<Vec<u8>, String> {
        (**self).get(url, size)
    }

    fn get_file(&self, artifact: &Artifact, file: &File) -> Result<Vec<u8>, String> {
        (**self).get_file(artifact, file)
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
/// each bounded by [`CONNECT_TIMEOUT`] and each read by [`READ_TIMEOUT`],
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
mod tests {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use std::str::FromStr;

    use super::{
        CONNECT_TIMEOUT, Http, Mirror, READ_TIMEOUT, Transport, config, config_with_timeouts, default_agent, read,
    };
    use crate::fetch::Zoo;
    use crate::{Acceptances, Index, Policy, Sha256, Sha512, Url, UserId};

    const HELLO: &[u8] = b"hello hello hello\n";

    /// HELLO as Python's `gzip.compress(..., mtime=0)` writes it.
    const HELLO_GZ: [u8; 29] = [
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0xff, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40,
        0x90, 0x5c, 0x00, 0x3b, 0x7c, 0x8a, 0xdf, 0x12, 0x00, 0x00, 0x00,
    ];

    /// The production agent's settings over plain HTTP to a local server,
    /// whatever address the index gives.
    struct Local(ureq::Agent, String);

    impl Transport for Local {
        fn get(&self, _url: &Url, size: u64) -> Result<Vec<u8>, String> {
            read(&self.0, &self.1, size)
        }
    }

    #[test]
    fn a_file_a_server_gzip_encodes_anyway_is_kept_whether_or_not_the_transport_decodes_it() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = format!("http://{}/hello.txt.gz", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let mut head = Vec::new();
            for line in BufReader::new(conn.try_clone().unwrap()).lines() {
                let line = line.unwrap();
                if line.is_empty() {
                    break;
                }
                head.push(line.to_ascii_lowercase());
            }
            let reply = format!(
                "HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                HELLO_GZ.len()
            );
            conn.write_all(reply.as_bytes()).unwrap();
            conn.write_all(&HELLO_GZ).unwrap();
            head
        });
        let json = format!(
            r#"{{"zoo_version": 1, "artifacts": [{{"id": "hello", "kind": "KIND_LEXICON", "format": "FORMAT_TEXT",
              "version": "1", "license": "Apache-2.0", "license_terms": "https://example.org/LICENSE",
              "trained_on": [], "class": "CLASS_PERMISSIVE", "attribution": "Example attribution.",
              "files": [{{"path": "hello.txt", "url": "https://example.org/hello.txt.gz", "size": {}, "sha256": "{}",
                "sha512": "{}", "download": {{"compression": "gzip", "download_bytes": {}, "download_sha256": "{}"}}}}]}}]}}"#,
            HELLO.len(),
            Sha256::of(HELLO),
            Sha512::of(HELLO),
            HELLO_GZ.len(),
            Sha256::of(&HELLO_GZ),
        );
        let dir =
            turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("turbo-zoo-encoded-{}", std::process::id())));
        let local = Local(config().build().into(), addr);
        let zoo = Zoo::new(Index::parse(json.as_bytes()).unwrap(), dir.to_path_buf(), Policy::default(), &local);
        let user: UserId = "alice".parse().unwrap();
        let got = zoo.fetch("hello", &user, &Acceptances::default()).map(|f| std::fs::read(&f.files[0]).unwrap());
        let head = server.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(got.unwrap(), HELLO);
        assert!(head.contains(&"accept-encoding: identity".to_string()), "{head:?}");
    }

    #[test]
    fn the_http_agent_is_https_only_and_follows_at_most_10_redirects() {
        assert!(default_agent().config().https_only());
        assert_eq!(default_agent().config().max_redirects(), 10);
        assert!(format!("{:?}", default_agent().config().accept_encoding()).contains("identity"));
        assert_eq!(default_agent().config().timeouts().resolve, Some(CONNECT_TIMEOUT));
        assert_eq!(default_agent().config().timeouts().connect, Some(CONNECT_TIMEOUT));
        assert_eq!(default_agent().config().timeout_per_read(), Some(READ_TIMEOUT));
        // No whole transfer limit, so a slow trickle can still complete.
        assert_eq!(default_agent().config().timeouts().global, None);
        assert_eq!(default_agent().config().timeouts().recv_body, None);
    }

    #[test]
    fn a_server_that_sends_nothing_fails_within_the_read_limit_and_leaves_no_file() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = format!("http://{}/hello.txt", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            // Send nothing, and hold the connection until the client gives up.
            while matches!(conn.read(&mut buf), Ok(n) if n > 0) {}
        });
        let json = format!(
            r#"{{"zoo_version": 1, "artifacts": [{{"id": "hello", "kind": "KIND_LEXICON", "format": "FORMAT_TEXT",
              "version": "1", "license": "Apache-2.0", "license_terms": "https://example.org/LICENSE",
              "trained_on": [], "class": "CLASS_PERMISSIVE", "attribution": "Example attribution.",
              "files": [{{"path": "hello.txt", "url": "https://example.org/hello.txt", "size": {}, "sha256": "{}",
                "sha512": "{}"}}]}}]}}"#,
            HELLO.len(),
            Sha256::of(HELLO),
            Sha512::of(HELLO)
        );
        let dir =
            turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("turbo-zoo-silent-{}", std::process::id())));
        let cache = dir.to_path_buf();
        let at = addr.clone();
        let (tx, rx) = mpsc::channel();
        // The fetch runs on its own thread with a test bound, so a missing
        // read timeout fails this test instead of hanging it.
        std::thread::spawn(move || {
            let agent = config_with_timeouts(Duration::from_secs(5), Duration::from_millis(200)).build().into();
            let local = Local(agent, at);
            let zoo = Zoo::new(Index::parse(json.as_bytes()).unwrap(), cache, Policy::default(), &local);
            let user: UserId = "alice".parse().unwrap();
            let _ = tx.send(zoo.fetch("hello", &user, &Acceptances::default()).map(|_| ()).map_err(|e| e.to_string()));
        });
        let start = Instant::now();
        let got = rx.recv_timeout(Duration::from_secs(10)).expect("the fetch ends within the test bound");
        let took = start.elapsed();
        server.join().unwrap();
        let err = got.unwrap_err();
        assert!(took < Duration::from_secs(5), "took {took:?}: {err}");
        assert!(err.contains("https://example.org/hello.txt"), "{err}");
        assert_eq!(err.matches("https://example.org/hello.txt").count(), 1, "{err}");
        assert!(err.contains("timeout"), "{err}");
        assert!(!dir.join("hello/hello.txt").exists());
        assert_eq!(std::fs::read_dir(dir.join("hello")).unwrap().count(), 0);
    }

    /// The raw `read()` error is what the zoo wraps as `GET {url}: {message}`, so
    /// it must name no address of its own: the wrapper already names the
    /// request URL once, and a `read()` that named it as well would double
    /// it. The silent server above answers through `Local`, which hands
    /// `read()` the loopback address, so only a direct `read()` call sees
    /// the same URL string `Http::get` passes.
    #[test]
    fn a_silent_server_read_error_names_no_address_and_names_the_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = format!("http://{}/hello.txt", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            // Send nothing, and hold the connection until the client gives up.
            while matches!(conn.read(&mut buf), Ok(n) if n > 0) {}
        });
        let agent = config_with_timeouts(Duration::from_secs(5), Duration::from_millis(200)).build().into();
        let start = Instant::now();
        let err = read(&agent, &addr, HELLO.len() as u64).unwrap_err();
        let took = start.elapsed();
        server.join().unwrap();
        assert!(took < Duration::from_secs(5), "took {took:?}: {err}");
        assert!(err.contains("timeout"), "{err}");
        assert!(!err.contains(&addr), "{err}");
        assert!(!err.contains("127.0.0.1"), "{err}");
    }

    #[test]
    fn a_slow_trickle_longer_than_the_read_limit_still_completes() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = format!("http://{}/hello.txt", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            for line in BufReader::new(conn.try_clone().unwrap()).lines() {
                if line.unwrap().is_empty() {
                    break;
                }
            }
            let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", HELLO.len());
            conn.write_all(head.as_bytes()).unwrap();
            // One byte every 50 ms: each gap is inside the 200 ms read
            // limit, and the whole body takes far longer than it.
            for byte in HELLO {
                conn.write_all(&[*byte]).unwrap();
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        let agent = config_with_timeouts(Duration::from_secs(5), Duration::from_millis(200)).build().into();
        let local = Local(agent, addr);
        let url = Url::from_str("https://example.org/hello.txt").unwrap();
        let start = Instant::now();
        let got = local.get(&url, HELLO.len() as u64).unwrap();
        let took = start.elapsed();
        server.join().unwrap();
        assert_eq!(got, HELLO);
        assert!(took > Duration::from_millis(600), "took {took:?}");
    }

    #[test]
    fn every_http_agent_times_out_connecting_and_reading_and_a_limited_one_each_call() {
        let limited = Http::with_call_limit(std::time::Duration::from_secs(5));
        for agent in [default_agent(), &limited.agent] {
            let c = agent.config();
            assert_eq!((c.timeouts().resolve, c.timeouts().connect), (Some(CONNECT_TIMEOUT), Some(CONNECT_TIMEOUT)));
            assert_eq!(c.timeout_per_read(), Some(READ_TIMEOUT));
            assert!(c.https_only());
        }
        assert_eq!(default_agent().config().timeouts().per_call, None);
        assert_eq!(limited.agent.config().timeouts().per_call, Some(std::time::Duration::from_secs(5)));
    }

    #[test]
    fn the_http_agent_refuses_a_plain_http_address_before_connecting() {
        // The check runs before any connection is made, so the test needs
        // no network.
        match default_agent().get("http://127.0.0.1:9/x").call() {
            Err(ureq::Error::RequireHttpsOnly(_)) => {}
            other => panic!("expected the https-only refusal, got {other:?}"),
        }
    }

    /// A small self-signed test CA, the shape a private mirror's bundle has.
    const TEST_CA_PEM: &[u8] = b"-----BEGIN CERTIFICATE-----\n\
MIIBhDCCASqgAwIBAgIUAVogSpXO+xbeQ4x9o1xRs9pbHo8wCgYIKoZIzj0EAwIw\n\
HzEdMBsGA1UEAwwUdHVyYm8tdGVzdC1zZXJ2ZXItY2EwIBcNMjYxMDI2MDY0NjM3\n\
WhgPMjEyNjEwMDIwNjQ2MzdaMB8xHTAbBgNVBAMMFHR1cmJvLXRlc3Qtc2VydmVy\n\
LWNhMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAE9sFFiocjmxKXQ0kCtYZ7tmSY\n\
4hYeE1i66YfvRcbSiufRzGTY7h3xjboIymPNxoeEgvgk1231MfGd0vS3Xc7Qk6NC\n\
MEAwHQYDVR0OBBYEFOFpRbGCcyAKmJ0s5z3Ahii6GYDdMA8GA1UdEwEB/wQFMAMB\n\
Af8wDgYDVR0PAQH/BAQDAgEGMAoGCCqGSM49BAMCA0gAMEUCIQCYhj6qYO018b+k\n\
THo9t4rdisRMQVK5qXp1b3TTiqwu0wIgPFW9G8RUUEgj76ET9gx6m2PWA+7QmoHs\n\
czkEzHeFhYU=\n\
-----END CERTIFICATE-----\n";

    #[test]
    fn root_ca_bundle_parses_certificates_and_refuses_garbage() {
        assert!(Http::with_root_ca_bundle_pem(TEST_CA_PEM).is_ok());
        assert!(Http::with_root_ca_bundle_pem(b"no certificates here").is_err());
        assert!(Http::with_root_ca_bundle_pem(b"").is_err());
        // A bundle of the same CA twice parses both blocks.
        let mut two = TEST_CA_PEM.to_vec();
        two.extend_from_slice(TEST_CA_PEM);
        assert!(Http::with_root_ca_bundle_pem(&two).is_ok());
        // A broken block inside a bundle is an error, not a partial read.
        let mut broken = TEST_CA_PEM.to_vec();
        broken.extend_from_slice(b"-----BEGIN CERTIFICATE-----\n%!#*\n-----END CERTIFICATE-----\n");
        assert!(Http::with_root_ca_bundle_pem(&broken).is_err());
    }

    struct Record(std::sync::Mutex<Vec<String>>);

    impl Transport for Record {
        fn get(&self, url: &Url, _size: u64) -> Result<Vec<u8>, String> {
            self.0.lock().unwrap().push(url.as_str().to_owned());
            Ok(b"bytes".to_vec())
        }
    }

    #[test]
    fn the_mirror_rewrites_urls_under_one_base() {
        let rec = Record(std::sync::Mutex::new(Vec::new()));
        let mirror = Mirror::new("https://mirror.internal/zoo/", rec).unwrap();
        let url = Url::from_str("https://huggingface.co/models/x/weights").unwrap();
        mirror.get(&url, 16).unwrap();
        let seen = mirror.inner.0.lock().unwrap();
        assert_eq!(seen.as_slice(), ["https://mirror.internal/zoo/huggingface.co/models/x/weights"]);
        assert!(Mirror::new("http://mirror.internal", Record(std::sync::Mutex::new(Vec::new()))).is_err());
        assert!(Mirror::new("https://mirror.internal/zoo?tenant=x", super::Offline).is_err());
        assert!(Mirror::new("https://mirror.internal/zoo?", super::Offline).is_err());
        assert!(Mirror::new("https://mirror.internal/zoo#tenant=x", super::Offline).is_err());
        assert!(Mirror::new("https://mirror.internal/zoo#", super::Offline).is_err());
        assert!(Mirror::new("https://mirror.internal/zoo%3Ftenant=x%23part", super::Offline).is_ok());
    }

    /// Answers every request with `status` and no body, on its own thread.
    fn serve_status(status: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for conn in listener.incoming() {
                let Ok(mut conn) = conn else { continue };
                for line in BufReader::new(conn.try_clone().unwrap()).lines() {
                    if line.map_or(true, |l| l.is_empty()) {
                        break;
                    }
                }
                let _ = conn.write_all(
                    format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes(),
                );
            }
        });
        addr
    }

    /// The production agent's settings over plain HTTP to the local
    /// address paired with each indexed one.
    struct Routed(ureq::Agent, Vec<(&'static str, String)>);

    impl Transport for Routed {
        fn get(&self, url: &Url, size: u64) -> Result<Vec<u8>, String> {
            read(&self.0, &self.1.iter().find(|(at, _)| *at == url.as_str()).unwrap().1, size)
        }
    }

    #[test]
    fn a_fetch_failing_at_every_location_names_each_address_once() {
        let first = "https://first.example.org/hello.txt";
        let second = "https://second.example.org/copies/hello.txt";
        let base = serve_status("500 Internal Server Error");
        let routed =
            Routed(config().build().into(), vec![(first, format!("{base}/one")), (second, format!("{base}/two"))]);
        let index = |rest: &str| {
            let json = format!(
                r#"{{"zoo_version": 1, "artifacts": [{{"id": "hello", "kind": "KIND_LEXICON", "format": "FORMAT_TEXT",
                  "version": "1", "license": "Apache-2.0", "license_terms": "https://first.example.org/LICENSE",
                  "trained_on": [], "class": "CLASS_PERMISSIVE", "attribution": "Example attribution.",
                  "files": [{{"path": "hello.txt", "url": "{first}"{rest}, "size": {}, "sha256": "{}", "sha512": "{}"}}]}}]}}"#,
                HELLO.len(),
                Sha256::of(HELLO),
                Sha512::of(HELLO)
            );
            Index::parse(json.as_bytes()).unwrap()
        };
        let user: UserId = "alice".parse().unwrap();
        let fetch = |name: &str, index: Index| {
            let dir = turbo_scratch::Scratch::at(
                std::env::temp_dir().join(format!("turbo-zoo-{name}-{}", std::process::id())),
            );
            let zoo = Zoo::new(index, dir.to_path_buf(), Policy::default(), &routed);
            zoo.fetch("hello", &user, &Acceptances::default()).map(|_| ()).map_err(|e| e.to_string())
        };
        let err = fetch("every-location", index(&format!(r#", "also": ["{second}"]"#))).unwrap_err();
        assert_eq!(err.matches(first).count(), 1, "{err}");
        assert_eq!(err.matches(second).count(), 1, "{err}");
        assert!(err.starts_with(&format!("GET {first}: ")), "{err}");
        assert!(err.contains(&format!("; {second}: ")), "{err}");
        assert_eq!(err.matches("500").count(), 2, "{err}");
        let direct_index = index(&format!(r#", "also": ["{second}"]"#));
        let artifact = direct_index.get("hello").unwrap();
        let direct = routed.get_file(artifact, &artifact.files[0]).unwrap_err();
        assert_eq!(direct, format!("{first}: http status: 500; {second}: http status: 500"));
        let inner = routed.get(&Url::from_str(first).unwrap(), HELLO.len() as u64).unwrap_err();
        let err = fetch("one-location", index("")).unwrap_err();
        assert_eq!(err, format!("GET {first}: {inner}"));
    }
}
