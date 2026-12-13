//! Fetching a set's files into the cache and checking them.
//!
//! The cache root is the `--cache` path the user gives, or
//! `$TURBO_EVAL_CACHE`; there is no default. A set goes into
//! `<cache>/<name>/`. Each file is downloaded through `ureq`, which takes
//! a proxy from `HTTPS_PROXY` (and `ALL_PROXY`, `HTTP_PROXY`), hashed as
//! it is written to `<file>.partial`, and renamed into place only when
//! its SHA-256 equals the digest recorded for it. A file already in
//! place with the right digest is not fetched again.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use turbo_sha256::{Sha256, sha256, to_hex};

use crate::Result;
use crate::sets::{Digest, RemoteFile, Set, Source};

/// The environment variable naming the cache root when `--cache` is not
/// given.
pub const CACHE_ENV: &str = "TURBO_EVAL_CACHE";

/// The cache root: `arg` when given, else `$TURBO_EVAL_CACHE`.
pub fn cache_root(arg: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = arg {
        return Ok(p.to_path_buf());
    }
    match std::env::var_os(CACHE_ENV) {
        Some(v) if !v.is_empty() => Ok(PathBuf::from(v)),
        _ => Err(format!("no cache root: give --cache <dir> or set {CACHE_ENV}")),
    }
}

/// Fetches every file of `set` into `cache`. Refuses a set with no
/// licence, a file whose digest is not recorded (after downloading it, so
/// the error can print the digest it had), and a digest mismatch.
pub fn fetch(set: &Set, cache: &Path) -> Result<()> {
    set.check_license()?;
    let files = match set.source {
        Source::Files(files) => files,
        Source::Manual { url, layout } => {
            return Err(format!(
                "set {} cannot be fetched file by file: download {url} and unpack {layout}, in {}",
                set.name,
                set.dir(cache).display()
            ));
        }
        Source::Unpublished { note } => return Err(format!("set {} has no published copy: {note}", set.name)),
    };
    let dir = set.dir(cache);
    for f in files {
        fetch_file(set.name, f, &dir)?;
    }
    Ok(())
}

/// How long resolving a host and connecting to it may each take, TLS
/// included.
const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// How long one read may wait for bytes. A host that stops sending fails
/// after it; one that keeps sending, however slowly, does not.
const READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// `ureq`'s defaults with at most 10 redirects followed and
/// [`CONNECT_TIMEOUT`] and [`READ_TIMEOUT`], as the zoo's agent has. No
/// whole-transfer limit is set, so a slow but steady transfer completes.
fn config() -> ureq::config::ConfigBuilder<ureq::typestate::AgentScope> {
    config_with(CONNECT_TIMEOUT, READ_TIMEOUT)
}

/// [`config`] with other timeouts.
fn config_with(
    connect: std::time::Duration,
    read: std::time::Duration,
) -> ureq::config::ConfigBuilder<ureq::typestate::AgentScope> {
    ureq::Agent::config_builder()
        .max_redirects(10)
        .timeout_resolve(Some(connect))
        .timeout_connect(Some(connect))
        .timeout_per_read(Some(read))
}

/// The shared agent every fetch goes through: [`config`].
fn default_agent() -> &'static ureq::Agent {
    static AGENT: std::sync::OnceLock<ureq::Agent> = std::sync::OnceLock::new();
    AGENT.get_or_init(|| config().build().into())
}

fn fetch_file(set: &str, f: &RemoteFile, dir: &Path) -> Result<()> {
    fetch_file_with(default_agent(), set, f, dir)
}

fn fetch_file_with(agent: &ureq::Agent, set: &str, f: &RemoteFile, dir: &Path) -> Result<()> {
    let dest = dir.join(f.path);
    if let Digest::Recorded(want) = f.sha256
        && let Ok(bytes) = fs::read(&dest)
        && to_hex(sha256(&bytes)) == want
    {
        return Ok(());
    }
    let parent = dest.parent().ok_or_else(|| format!("{}: no parent directory", dest.display()))?;
    fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    let mut name = dest.file_name().ok_or_else(|| format!("{}: no file name", dest.display()))?.to_owned();
    name.push(".partial");
    let tmp = dest.with_file_name(name);
    let have = match download_with(agent, f.url, &tmp) {
        Ok(have) => have,
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
    };
    let check = match f.sha256 {
        Digest::Recorded(want) if have == want => Ok(()),
        Digest::Recorded(want) => Err(format!("{}: SHA-256 is {have}, set {set} records {want}", f.url)),
        Digest::NotRecorded => Err(format!(
            "set {set}: {}: digest not recorded yet; the download had SHA-256 {have}, \
             to be checked and recorded in the set's file",
            f.path
        )),
    };
    if let Err(e) = check {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    fs::rename(&tmp, &dest).map_err(|e| format!("{}: {e}", dest.display()))
}

/// Writes `url` to `tmp`, returning its SHA-256 as hex. Every fetch
/// error names `url`.
fn download_with(agent: &ureq::Agent, url: &str, tmp: &Path) -> Result<String> {
    let mut resp = agent.get(url).call().map_err(|e| format!("GET {url}: {e}"))?;
    let mut body = resp.body_mut().with_config().limit(u64::MAX).reader();
    let mut out = fs::File::create(tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = body.read(&mut buf).map_err(|e| format!("GET {url}: {e}"))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        out.write_all(&buf[..n]).map_err(|e| format!("{}: {e}", tmp.display()))?;
    }
    out.sync_all().map_err(|e| format!("{}: {e}", tmp.display()))?;
    Ok(to_hex(h.finish()))
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};

    use super::*;

    fn test_agent() -> ureq::Agent {
        config_with(std::time::Duration::from_secs(5), std::time::Duration::from_millis(400)).build().into()
    }

    fn read_request(conn: &std::net::TcpStream) {
        let mut lines = BufReader::new(conn.try_clone().unwrap()).lines();
        while lines.next().is_some_and(|l| !l.unwrap().is_empty()) {}
    }

    fn dir(label: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("turbo-eval-fetch-{}-{label}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn remote(url: String, digest: String) -> RemoteFile {
        RemoteFile {
            path: "file.bin",
            url: Box::leak(url.into_boxed_str()),
            sha256: Digest::Recorded(Box::leak(digest.into_boxed_str())),
        }
    }

    #[test]
    fn the_fetch_agent_bounds_resolve_connect_and_each_read_without_a_whole_transfer_limit() {
        let c = default_agent().config();
        assert_eq!((c.timeouts().resolve, c.timeouts().connect), (Some(CONNECT_TIMEOUT), Some(CONNECT_TIMEOUT)));
        assert_eq!(c.timeout_per_read(), Some(READ_TIMEOUT));
        assert_eq!((c.timeouts().global, c.timeouts().per_call, c.timeouts().recv_body), (None, None, None));
        assert_eq!(c.max_redirects(), 10);
    }

    #[test]
    fn a_host_that_accepts_and_then_sends_nothing_fails_at_the_read_timeout_and_leaves_no_file() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file.bin", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            read_request(&conn);
            conn.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\nConnection: close\r\n\r\nabc").unwrap();
            conn.flush().unwrap();
            std::thread::sleep(std::time::Duration::from_secs(2));
            drop(conn);
        });
        let d = dir("stalled");
        let f = remote(url.clone(), to_hex(sha256(b"never sent")));
        let started = std::time::Instant::now();
        let e = fetch_file_with(&test_agent(), "test", &f, &d).unwrap_err();
        assert!(started.elapsed() < std::time::Duration::from_millis(1500), "waited {:?}: {e}", started.elapsed());
        assert!(e.contains(&url), "{e}");
        assert!(e.to_ascii_lowercase().contains("timeout"), "{e}");
        assert_eq!(fs::read_dir(&d).unwrap().count(), 0, "no file is left");
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_host_that_trickles_inside_the_read_timeout_completes() {
        let payload: Vec<u8> = (0..12u8).collect();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file.bin", listener.local_addr().unwrap());
        let body = payload.clone();
        let server = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            read_request(&conn);
            let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            conn.write_all(head.as_bytes()).unwrap();
            for b in &body {
                conn.write_all(&[*b]).unwrap();
                conn.flush().unwrap();
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        });
        let d = dir("trickle");
        let f = remote(url, to_hex(sha256(&payload)));
        let started = std::time::Instant::now();
        fetch_file_with(&test_agent(), "test", &f, &d).unwrap();
        server.join().unwrap();
        assert!(started.elapsed() > std::time::Duration::from_millis(400), "took {:?}", started.elapsed());
        assert_eq!(fs::read(d.join("file.bin")).unwrap(), payload);
        fs::remove_dir_all(&d).unwrap();
    }
}
