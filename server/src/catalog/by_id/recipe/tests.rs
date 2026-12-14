//! What `fetch_file` tells the operator about the store it reads first.

use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use turbo_bundle::fetch::FetchFile;
use turbo_zoo::{Blobs, Index, Sha256, Transport, Url};

use super::fetch_file;
use crate::catalog::Catalog;
use crate::catalog::by_id::{ById, UPSTREAM_FILE_CAP};

const STORE: &str = "file:///probe-store";
const URL: &str = "https://huggingface.co/org/model/resolve/0123/model.safetensors";
const WEIGHTS: &[u8] = b"the pinned weights";

/// An upstream that serves `WEIGHTS` and records the address and size of
/// each ask.
#[derive(Default)]
struct Upstream(Mutex<Vec<(String, u64)>>);

impl Transport for Upstream {
    fn get(&self, url: &Url, size: u64) -> Result<Vec<u8>, String> {
        self.0.lock().unwrap().push((url.as_str().to_owned(), size));
        Ok(WEIGHTS.to_vec())
    }
}

/// Fetches the file pinned to `WEIGHTS` through a store at `dir`, with at
/// most `cap` bytes read of it. Returns the bytes, every warning, and how
/// many times upstream was asked, each ask held to the pinned address and
/// the cap.
fn fetch(dir: &std::path::Path, cap: u64) -> (Result<Vec<u8>, String>, Vec<String>, usize) {
    let upstream = Upstream::default();
    let catalog = Catalog {
        home: dir.to_path_buf(),
        index: Arc::new(Index::builtin()),
        transport: Arc::new(Upstream::default()),
        data: None,
    };
    let by = ById {
        catalog: &catalog,
        recipes: &[],
        upstream: &upstream,
        user: None,
        accept_terms: false,
        upstream_cap: cap,
    };
    let store = Blobs::new(dir);
    let file =
        FetchFile { path: "model.safetensors".into(), url: URL.into(), sha256: Some(Sha256::of(WEIGHTS).to_string()) };
    let warned = RefCell::new(Vec::new());
    let got = fetch_file(&by, Some((STORE, &store)), &file, &|m| warned.borrow_mut().push(m.to_owned()));
    let asks = upstream.0.into_inner().unwrap();
    assert!(asks.iter().all(|(url, size)| (url.as_str(), *size) == (URL, cap)), "{asks:?}");
    (got, warned.into_inner(), asks.len())
}

/// The blob path of `WEIGHTS` in a store at `dir`, its directory made.
fn blob_path(dir: &std::path::Path) -> std::path::PathBuf {
    let blob = Blobs::new(dir).path(&Sha256::of(WEIGHTS));
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    blob
}

/// Asserts `warning` names the store, the file, `cause` and the upstream
/// address.
fn names_the_bad_entry(warning: &str, cause: &str) {
    let named = [STORE, "model.safetensors", cause, URL];
    assert!(named.iter().all(|n| warning.contains(n)), "{warning}");
}

fn scratch(name: &str) -> turbo_scratch::Scratch {
    let d = std::env::temp_dir().join(format!("turbo-kserve-recipe-fetch-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let s = turbo_scratch::Scratch::at(d);
    std::fs::create_dir_all(&s).unwrap();
    s
}

#[test]
fn a_tampered_store_blob_replaced_from_upstream_is_named_in_a_warning() {
    let dir = scratch("tampered");
    let blob = blob_path(&dir);
    std::fs::write(&blob, b"tampered").unwrap();

    let (got, warned, asked) = fetch(&dir, UPSTREAM_FILE_CAP);
    assert_eq!(got.unwrap(), WEIGHTS);
    assert_eq!(asked, 1);
    assert_eq!(std::fs::read(&blob).unwrap(), WEIGHTS, "the bad blob is replaced by the verified bytes");
    let [warning] = warned.as_slice() else { panic!("one warning, not {warned:?}") };
    names_the_bad_entry(warning, &Sha256::of(b"tampered").to_string());
}

#[test]
fn an_oversized_store_blob_replaced_from_upstream_is_named_in_a_warning() {
    let dir = scratch("oversized");
    std::fs::write(blob_path(&dir), [0u8; 64]).unwrap();

    let (got, warned, asked) = fetch(&dir, WEIGHTS.len() as u64);
    assert_eq!((got.unwrap().as_slice(), asked), (WEIGHTS, 1));
    let [warning] = warned.as_slice() else { panic!("one warning, not {warned:?}") };
    names_the_bad_entry(warning, &format!("more than {} bytes", WEIGHTS.len()));
}

/// A symlink at the blob path is refused unread, even to the pinned
/// bytes, and is named when the download replaces it with a plain file.
#[cfg(unix)]
#[test]
fn a_symlink_at_the_blob_path_replaced_from_upstream_is_named_in_a_warning() {
    let dir = scratch("symlink");
    let (blob, outside) = (blob_path(&dir), dir.join("outside"));
    std::fs::write(&outside, WEIGHTS).unwrap();
    std::os::unix::fs::symlink(&outside, &blob).unwrap();

    let (got, warned, asked) = fetch(&dir, UPSTREAM_FILE_CAP);
    assert_eq!((got.unwrap().as_slice(), asked), (WEIGHTS, 1));
    let [warning] = warned.as_slice() else { panic!("one warning, not {warned:?}") };
    names_the_bad_entry(warning, "not a plain file");
    assert!(std::fs::symlink_metadata(&blob).unwrap().is_file(), "the symlink is replaced by a plain file");
    assert_eq!(std::fs::read(&blob).unwrap(), WEIGHTS);
}

/// A blob the store holds but cannot read is named when the download
/// replaces it. Skipped where the file stays readable (root).
#[cfg(unix)]
#[test]
fn an_unreadable_store_blob_replaced_from_upstream_is_named_in_a_warning() {
    use std::os::unix::fs::PermissionsExt;
    let dir = scratch("unreadable");
    let blob = blob_path(&dir);
    std::fs::write(&blob, WEIGHTS).unwrap();
    std::fs::set_permissions(&blob, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::read(&blob).is_ok() {
        eprintln!("skipped: a mode 000 file is readable here");
        return;
    }

    let (got, warned, asked) = fetch(&dir, UPSTREAM_FILE_CAP);
    assert_eq!((got.unwrap().as_slice(), asked), (WEIGHTS, 1));
    let [warning] = warned.as_slice() else { panic!("one warning, not {warned:?}") };
    names_the_bad_entry(warning, "denied");
    assert_eq!(std::fs::read(&blob).unwrap(), WEIGHTS, "the unreadable blob is replaced by the verified bytes");
}

/// A directory at the blob path cannot be replaced: the entry read first
/// is named, then the failed keep.
#[test]
fn a_directory_at_the_blob_path_is_named_before_the_failed_keep() {
    let dir = scratch("directory");
    std::fs::create_dir_all(blob_path(&dir).join("inner")).unwrap();

    let (got, warned, asked) = fetch(&dir, UPSTREAM_FILE_CAP);
    assert_eq!((got.unwrap().as_slice(), asked), (WEIGHTS, 1));
    let [bad, keep] = warned.as_slice() else { panic!("two warnings, not {warned:?}") };
    names_the_bad_entry(bad, "not a plain file");
    assert!(keep.contains("model.safetensors: keeping the fetched file failed"), "{keep}");
}

#[test]
fn a_store_hit_or_miss_warns_of_nothing() {
    let dir = scratch("miss-then-hit");
    let (got, warned, asked) = fetch(&dir, UPSTREAM_FILE_CAP);
    assert_eq!((got.unwrap().as_slice(), asked), (WEIGHTS, 1), "a miss goes upstream");
    assert_eq!(warned, Vec::<String>::new(), "a miss is not a bad blob");
    assert_eq!(std::fs::read(Blobs::new(&dir).path(&Sha256::of(WEIGHTS))).unwrap(), WEIGHTS, "the download is kept");

    let (got, warned, asked) = fetch(&dir, UPSTREAM_FILE_CAP);
    assert_eq!((got.unwrap().as_slice(), asked), (WEIGHTS, 0), "a hit asks nothing upstream");
    assert_eq!(warned, Vec::<String>::new());
}
