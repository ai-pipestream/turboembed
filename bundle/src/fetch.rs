//! Fetching the upstream files at the recipe's commit.

use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use turbo::bundle::sha256_hex;

use crate::Result;
use crate::licence::Consent;
use crate::recipe::Recipe;

/// Where `path` is served at `commit` of a Hugging Face repository.
pub fn url(repository: &str, commit: &str, path: &str) -> String {
    format!("{}/resolve/{commit}/{path}", repository.trim_end_matches('/'))
}

/// One upstream file in a recipe's fetch plan: its path in the upstream
/// directory, the URL it is fetched from, and its pinned SHA-256 when
/// the recipe gives one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchFile {
    pub path: String,
    pub url: String,
    pub sha256: Option<String>,
}

/// Refuses a recipe whose upstream directory is written locally by a
/// reference script rather than fetched from its source repository.
fn refuse_script_written(recipe: &Recipe) -> Result<()> {
    if let Some(script) = &recipe.upstream_written_by {
        return Err(format!(
            "this recipe's upstream directory is not fetched: {script} writes it in the reference container \
             (its docstring names the arguments), then `turbo-bundle reference <recipe> <upstream-dir> \
             <bundle-dir>` makes the bundle"
        ));
    }
    Ok(())
}

/// The files `fetch` downloads for `recipe`, in recipe order, each
/// resolved against its own `repository` and `commit` or
/// `manifest.model.source`. Refuses a recipe whose upstream directory is
/// written locally by a reference script.
pub fn plan(recipe: &Recipe) -> Result<Vec<FetchFile>> {
    refuse_script_written(recipe)?;
    recipe
        .upstream
        .iter()
        .map(|u| {
            let (repo, commit) = recipe.upstream_source(u)?;
            Ok(FetchFile { path: u.path.clone(), url: url(repo, commit, &u.path), sha256: u.sha256.clone() })
        })
        .collect()
}

/// What `fetch` writes beside the files: where they came from, under
/// which licence and terms, and their hashes.
pub const PROVENANCE: &str = "turbo-fetch.json";

/// Fetch every upstream file into `dir` at its upstream path. Prints each
/// file's hash so it can be pinned in the recipe, and writes
/// PROVENANCE. A recipe with a notice, terms beyond its licence, is
/// fetched only when `accept_terms` says the caller accepted them.
pub fn fetch(recipe: &Recipe, dir: &Path, accept_terms: bool) -> Result<()> {
    fetch_with(recipe, dir, &Consent::flag(accept_terms))
}

/// [`fetch`], with a licence or `notice_terms` requirement checked
/// against, and recorded in, the zoo's acceptance file as
/// [`crate::licence::check_fetch_with`] and [`crate::licence::check_notice_with`]
/// say. A notice with no `notice_terms` address still needs the flag on
/// each fetch.
pub fn fetch_with(recipe: &Recipe, dir: &Path, consent: &Consent) -> Result<()> {
    refuse_script_written(recipe)?;
    let (repository, commit) = recipe.source()?;
    let license = recipe.str_at("/model/license").unwrap_or("not stated");
    println!("{repository} at {commit}, licence {license}");
    let class = crate::licence::check_fetch_with(&recipe.manifest, consent)?;
    crate::licence::check_notice_with(recipe, consent)?;
    let mut files = serde_json::Map::new();
    for (path, hash) in download(recipe, dir, &|u| get(&u.url))? {
        println!("{hash}  {path}");
        files.insert(path, hash.into());
    }
    let provenance = serde_json::json!({
        "repository": repository,
        "revision": commit,
        "license": license,
        "notice": recipe.notice,
        "license_class": class,
        "terms_accepted": recipe.notice.is_some() || class != turbo::manifest::LicenseClass::Permissive,
        "sha256": files,
    });
    let text = serde_json::to_vec_pretty(&provenance).map_err(|e| e.to_string())?;
    write_atomic(&dir.join(PROVENANCE), &text)
}

/// Every upstream file of `recipe` into `dir` at its upstream path, each
/// asked of `get` by its fetch plan entry, with each path's SHA-256 in
/// recipe order. Checks no licence: the caller has. A file already there is
/// kept only when its hash is pinned and matches; an unpinned one is
/// fetched again, so a directory left from another commit is never used.
/// Fetched bytes that are not the pinned ones are refused before they are
/// written.
pub fn download(
    recipe: &Recipe,
    dir: &Path,
    get: &dyn Fn(&FetchFile) -> Result<Vec<u8>>,
) -> Result<Vec<(String, String)>> {
    let mut files = Vec::new();
    for u in plan(recipe)? {
        let dest = dir.join(&u.path);
        let have = fs::read(&dest).ok().map(|b| sha256_hex(&b));
        let hash = match (&have, &u.sha256) {
            (Some(h), Some(want)) if h == want => h.clone(),
            _ => {
                let bytes = get(&u)?;
                let h = sha256_hex(&bytes);
                if let Some(want) = &u.sha256
                    && &h != want
                {
                    return Err(format!("{}: SHA-256 is {h}, the recipe pins {want}", u.path));
                }
                write_atomic(&dest, &bytes)?;
                h
            }
        };
        files.push((u.path, hash));
    }
    Ok(files)
}

/// How long resolving a host and connecting to it may each take, TLS
/// included.
#[cfg(feature = "http")]
const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// How long one read may wait for bytes. A host that stops sending fails
/// after it; one that keeps sending, however slowly, does not.
#[cfg(feature = "http")]
const READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// `ureq`'s defaults with at most 10 redirects followed and
/// [`CONNECT_TIMEOUT`] and [`READ_TIMEOUT`], as the zoo's agent has. No
/// whole-transfer limit is set, so a slow but steady transfer completes.
#[cfg(feature = "http")]
fn config() -> ureq::config::ConfigBuilder<ureq::typestate::AgentScope> {
    config_with(CONNECT_TIMEOUT, READ_TIMEOUT)
}

/// [`config`] with other timeouts.
#[cfg(feature = "http")]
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

/// The shared agent: [`config`], with every request and every redirect
/// restricted to HTTPS.
#[cfg(feature = "http")]
fn default_agent() -> &'static ureq::Agent {
    static AGENT: std::sync::OnceLock<ureq::Agent> = std::sync::OnceLock::new();
    AGENT.get_or_init(|| config().https_only(true).build().into())
}

/// A GET through an agent that keeps every request and redirect on HTTPS,
/// follows at most 10 redirects, and bounds resolving, connecting and
/// each read, as the zoo's does.
#[cfg(feature = "http")]
fn get(url: &str) -> Result<Vec<u8>> {
    get_with(default_agent(), url)
}

/// One GET of `url` through `agent`. Every error names `url`.
#[cfg(feature = "http")]
fn get_with(agent: &ureq::Agent, url: &str) -> Result<Vec<u8>> {
    let mut resp = agent.get(url).call().map_err(|e| format!("GET {url}: {e}"))?;
    resp.body_mut().with_config().limit(u64::MAX).read_to_vec().map_err(|e| format!("GET {url}: {e}"))
}

/// Built without the http feature: nothing is fetched.
#[cfg(not(feature = "http"))]
fn get(url: &str) -> Result<Vec<u8>> {
    Err(format!("GET {url}: turbo-bundle was built without the http feature"))
}

/// Write through a temporary name, so an interrupted fetch leaves no file
/// that looks complete. The name is this write's own
/// (`<name>.partial.<pid>.<n>`, the next `n` when a name is taken) and is
/// created anew, never opened through
/// a symlink, so fetches of one directory in other processes never touch
/// each other's bytes; it is removed when the write fails. The rename
/// replaces `dest` itself, also when `dest` is a symlink, so nothing is
/// written through one.
pub fn write_atomic(dest: &Path, bytes: &[u8]) -> Result<()> {
    static WRITES: AtomicU64 = AtomicU64::new(0);
    let parent = dest.parent().ok_or_else(|| format!("{}: no parent directory", dest.display()))?;
    fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    let base = dest.file_name().ok_or_else(|| format!("{}: no file name", dest.display()))?.to_owned();
    // A name left by a killed process whose pid came round again is
    // passed over, neither opened nor removed.
    let (tmp, mut f) = loop {
        let mut name = base.clone();
        name.push(format!(".partial.{}.{}", std::process::id(), WRITES.fetch_add(1, Ordering::Relaxed)));
        let tmp = dest.with_file_name(name);
        match fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => break (tmp, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(format!("{}: {e}", tmp.display())),
        }
    };
    let written = f.write_all(bytes).and_then(|_| f.sync_all()).map_err(|e| format!("{}: {e}", tmp.display()));
    drop(f);
    let renamed = written.and_then(|_| fs::rename(&tmp, dest).map_err(|e| format!("{}: {e}", dest.display())));
    if renamed.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    renamed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(label: &str) -> turbo_scratch::Scratch {
        let d = turbo_scratch::Scratch::at(
            std::env::temp_dir().join(format!("turbo-bundle-fetch-{}-{label}", std::process::id())),
        );
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_plain_http_address_is_refused_before_connecting() {
        let e = get("http://127.0.0.1:9/x").unwrap_err();
        assert!(e.contains("https"), "{e}");
    }

    #[test]
    fn concurrent_writes_of_one_file_all_succeed_and_leave_no_temporary_file() {
        let d = dir("concurrent");
        let dest = d.join("model.safetensors");
        std::thread::scope(|s| {
            for i in 0..8u8 {
                let dest = &dest;
                s.spawn(move || {
                    for _ in 0..20 {
                        write_atomic(dest, &[i; 4096]).unwrap();
                    }
                });
            }
        });
        let bytes = fs::read(&dest).unwrap();
        assert!(bytes.len() == 4096 && bytes.iter().all(|&b| b == bytes[0]), "one writer's whole file");
        assert_eq!(fs::read_dir(&d).unwrap().count(), 1, "no temporary file is left");
        fs::remove_dir_all(&d).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_at_the_destination_is_replaced_not_written_through() {
        let d = dir("symlink");
        let victim = d.join("victim");
        fs::write(&victim, b"untouched").unwrap();
        std::os::unix::fs::symlink(&victim, d.join("model.safetensors")).unwrap();
        write_atomic(&d.join("model.safetensors"), b"new").unwrap();
        assert_eq!(fs::read(&victim).unwrap(), b"untouched");
        assert!(!fs::symlink_metadata(d.join("model.safetensors")).unwrap().is_symlink());
        assert_eq!(fs::read(d.join("model.safetensors")).unwrap(), b"new");
        fs::remove_dir_all(&d).unwrap();
    }

    #[cfg(feature = "http")]
    fn recipe_at(repository: &str) -> Recipe {
        Recipe {
            manifest: serde_json::json!({"model": {"source": {"repository": repository, "commit": "abc"}}}),
            notice: None,
            notice_terms: None,
            upstream_written_by: None,
            upstream: vec![crate::recipe::Upstream {
                path: "file.bin".into(),
                to: None,
                repository: None,
                commit: None,
                sha256: None,
            }],
            local: Vec::new(),
            bpe_tokenizer: None,
            distill: None,
            sparse: None,
            matryoshka: None,
            dir: std::path::PathBuf::new(),
        }
    }

    #[cfg(feature = "http")]
    fn test_agent() -> ureq::Agent {
        config_with(std::time::Duration::from_secs(5), std::time::Duration::from_millis(400)).build().into()
    }

    #[cfg(feature = "http")]
    fn read_request(conn: &std::net::TcpStream) {
        use std::io::BufRead;
        let mut lines = std::io::BufReader::new(conn.try_clone().unwrap()).lines();
        while lines.next().is_some_and(|l| !l.unwrap().is_empty()) {}
    }

    #[cfg(feature = "http")]
    #[test]
    fn the_fetch_agent_bounds_resolve_connect_and_each_read_without_a_whole_transfer_limit() {
        let c = default_agent().config();
        assert_eq!((c.timeouts().resolve, c.timeouts().connect), (Some(CONNECT_TIMEOUT), Some(CONNECT_TIMEOUT)));
        assert_eq!(c.timeout_per_read(), Some(READ_TIMEOUT));
        assert_eq!((c.timeouts().global, c.timeouts().per_call, c.timeouts().recv_body), (None, None, None));
        assert!(c.https_only());
        assert_eq!(c.max_redirects(), 10);
    }

    #[cfg(feature = "http")]
    #[test]
    fn a_host_that_accepts_and_then_sends_nothing_fails_at_the_read_timeout_and_leaves_no_file() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (conn, _) = listener.accept().unwrap();
            read_request(&conn);
            std::thread::sleep(std::time::Duration::from_secs(2));
            drop(conn);
        });
        let want_url = url(&base, "abc", "file.bin");
        let agent = test_agent();
        let d = dir("stalled");
        let started = std::time::Instant::now();
        let e = download(&recipe_at(&base), &d, &|u| get_with(&agent, &u.url)).unwrap_err();
        assert!(started.elapsed() < std::time::Duration::from_millis(1500), "waited {:?}: {e}", started.elapsed());
        assert!(e.contains(&want_url), "{e}");
        assert!(e.to_ascii_lowercase().contains("timeout"), "{e}");
        assert_eq!(fs::read_dir(&d).unwrap().count(), 0, "no file is left");
        fs::remove_dir_all(&d).unwrap();
    }

    #[cfg(feature = "http")]
    #[test]
    fn a_host_that_trickles_inside_the_read_timeout_completes() {
        use std::io::Write;
        let payload: Vec<u8> = (0..12u8).collect();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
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
        let agent = test_agent();
        let d = dir("trickle");
        let started = std::time::Instant::now();
        let files = download(&recipe_at(&base), &d, &|u| get_with(&agent, &u.url)).unwrap();
        server.join().unwrap();
        assert!(started.elapsed() > std::time::Duration::from_millis(400), "took {:?}", started.elapsed());
        assert_eq!(files, vec![("file.bin".to_string(), sha256_hex(&payload))]);
        assert_eq!(fs::read(d.join("file.bin")).unwrap(), payload);
        fs::remove_dir_all(&d).unwrap();
    }
}
