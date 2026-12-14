//! What `fetch_file` tells the operator about the store it reads first.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use turbo_bundle::fetch::FetchFile;
use turbo_zoo::{Blobs, Index, Sha256, Transport, Url};

use super::fetch_file;
use crate::catalog::Catalog;
use crate::catalog::by_id::{ById, UPSTREAM_FILE_CAP};

const STORE: &str = "file:///probe-store";
const URL: &str = "https://huggingface.co/org/model/resolve/0123/model.safetensors";
const WEIGHTS: &[u8] = b"the pinned weights";

/// An upstream that serves `WEIGHTS` at any address and counts the asks.
#[derive(Default)]
struct Upstream(AtomicUsize);

impl Transport for Upstream {
    fn get(&self, _url: &Url, _size: u64) -> Result<Vec<u8>, String> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(WEIGHTS.to_vec())
    }
}

/// Fetches the file pinned to `WEIGHTS` through a store at `dir`, with at
/// most `cap` bytes read of it. Returns the bytes, every warning, and how
/// many times upstream was asked.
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
    (got, warned.into_inner(), upstream.0.load(Ordering::SeqCst))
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
    let blob = Blobs::new(&dir).path(&Sha256::of(WEIGHTS));
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::write(&blob, b"tampered").unwrap();

    let (got, warned, asked) = fetch(&dir, UPSTREAM_FILE_CAP);
    assert_eq!(got.unwrap(), WEIGHTS);
    assert_eq!(asked, 1);
    assert_eq!(std::fs::read(&blob).unwrap(), WEIGHTS, "the bad blob is replaced by the verified bytes");
    let [warning] = warned.as_slice() else { panic!("one warning, not {warned:?}") };
    let named = [STORE, "model.safetensors", &Sha256::of(b"tampered").to_string(), URL];
    assert!(named.iter().all(|n| warning.contains(n)), "{warning}");
}

#[test]
fn an_oversized_store_blob_replaced_from_upstream_is_named_in_a_warning() {
    let dir = scratch("oversized");
    let blob = Blobs::new(&dir).path(&Sha256::of(WEIGHTS));
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::write(&blob, [0u8; 64]).unwrap();

    let (got, warned, asked) = fetch(&dir, WEIGHTS.len() as u64);
    assert_eq!((got.unwrap().as_slice(), asked), (WEIGHTS, 1));
    let [warning] = warned.as_slice() else { panic!("one warning, not {warned:?}") };
    assert!(warning.contains(&format!("more than {} bytes", WEIGHTS.len())), "{warning}");
}

#[test]
fn a_store_hit_or_miss_warns_of_nothing() {
    let dir = scratch("miss-then-hit");
    let (got, warned, asked) = fetch(&dir, UPSTREAM_FILE_CAP);
    assert_eq!((got.unwrap().as_slice(), asked), (WEIGHTS, 1), "a miss goes upstream");
    assert_eq!(warned, Vec::<String>::new(), "a miss is not a bad blob");
    assert!(Blobs::new(&dir).get_blob(&Sha256::of(WEIGHTS), UPSTREAM_FILE_CAP).is_ok(), "the download is kept");

    let (got, warned, asked) = fetch(&dir, UPSTREAM_FILE_CAP);
    assert_eq!((got.unwrap().as_slice(), asked), (WEIGHTS, 0), "a hit asks nothing upstream");
    assert_eq!(warned, Vec::<String>::new());
}
