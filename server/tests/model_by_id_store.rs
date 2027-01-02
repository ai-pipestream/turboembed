//! `--model id=<catalogue recipe>` with `--catalog-store` or `--catalog-data`: redistributable
//! recipes read their pinned upstream files from `<store>/blobs/sha256/<hex>`
//! first, verify each file's SHA-256 against the recipe's pin, fall back to
//! upstream only on a miss or bad blob (keeping the verified download in the
//! store), and enforce every licence and notice check before touching either
//! the store or upstream.

#![cfg(all(feature = "full", feature = "catalog-http"))]

use crate::model_by_id_support;

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use model_by_id_support::*;
use tonic::transport::Channel;
use turbo_kserve::catalog::Catalog;
use turbo_kserve::catalog::by_id::BUNDLES;
use turbo_kserve::config::{Args, DEFAULT_MAX_MESSAGE_BYTES};
use turbo_kserve::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_kserve::proto::model_infer_request::InferInputTensor;
use turbo_kserve::proto::{InferTensorContents, ModelInferRequest};
use turbo_kserve::{Serve, Server};
use turbo_zoo::{Acceptances, Blobs, Index, Keep, Licence, Requirement, S3Bucket, Sha256, Sources, Transport, Url};

const HF: &str = "https://huggingface.co";

fn scratch(name: &str) -> turbo_scratch::Scratch {
    let d = std::env::temp_dir().join(format!("turbo-kserve-by-id-store-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let s = turbo_scratch::Scratch::at(d);
    std::fs::create_dir_all(&s).unwrap();
    s
}

fn file_store_url(dir: &Path) -> String {
    format!("file://{}", dir.display())
}

fn seed_blobs(dir: &Path, files: &HashMap<String, Vec<u8>>) {
    let blobs = Blobs::new(dir);
    for bytes in files.values() {
        blobs.put(bytes).unwrap();
    }
}

/// Wraps a [`Blobs`] store and counts every read and write so licence-gate
/// tests can prove zero store reads occurred before a refusal.
#[derive(Clone)]
struct CountingStore {
    blobs: Blobs,
    reads: Arc<AtomicUsize>,
    writes: Arc<AtomicUsize>,
}

impl CountingStore {
    fn new(dir: &Path) -> Self {
        Self { blobs: Blobs::new(dir), reads: Default::default(), writes: Default::default() }
    }

    fn reads(&self) -> usize {
        self.reads.load(Ordering::SeqCst)
    }

    fn writes(&self) -> usize {
        self.writes.load(Ordering::SeqCst)
    }
}

impl Keep for CountingStore {
    fn get_blob(&self, sha256: &Sha256, max_bytes: u64) -> Result<Option<Vec<u8>>, String> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        Keep::get_blob(&self.blobs, sha256, max_bytes)
    }

    fn keep(&self, bytes: &[u8]) -> Result<(), String> {
        self.writes.fetch_add(1, Ordering::SeqCst);
        Keep::keep(&self.blobs, bytes)
    }
}

impl Transport for CountingStore {
    fn get(&self, url: &Url, size: u64) -> Result<Vec<u8>, String> {
        self.blobs.get(url, size)
    }

    fn get_file(&self, artifact: &turbo_zoo::Artifact, file: &turbo_zoo::File) -> Result<Vec<u8>, String> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.blobs.get_file(artifact, file)
    }
}

/// Minimal path-style S3 loopback server supporting `GET` and `PUT` of objects.
struct S3Loopback {
    endpoint: String,
    gets: Arc<AtomicUsize>,
    puts: Arc<AtomicUsize>,
    objects: Arc<Mutex<HashMap<String, Vec<u8>>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl S3Loopback {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let (gets, puts) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let (objects, stop) = (Arc::new(Mutex::new(HashMap::new())), Arc::new(AtomicBool::new(false)));
        let (g, p, o, s) = (gets.clone(), puts.clone(), objects.clone(), stop.clone());
        let thread = std::thread::spawn(move || {
            for conn in listener.incoming() {
                if s.load(Ordering::SeqCst) {
                    break;
                }
                if let Ok(conn) = conn {
                    answer_s3(conn, &g, &p, &o);
                }
            }
        });
        Self { endpoint, gets, puts, objects, stop, thread: Some(thread) }
    }
}

impl Drop for S3Loopback {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.endpoint.trim_start_matches("http://"));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn answer_s3(mut conn: TcpStream, gets: &AtomicUsize, puts: &AtomicUsize, objects: &Mutex<HashMap<String, Vec<u8>>>) {
    let mut reader = BufReader::new(conn.try_clone().unwrap());
    let mut line = String::new();
    if reader.read_line(&mut line).is_err() || line.is_empty() {
        return;
    }
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next().unwrap_or("").to_owned(), parts.next().unwrap_or("").to_owned());
    let mut length = 0usize;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).is_err() || h.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            length = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; length];
    if reader.read_exact(&mut body).is_err() {
        return;
    }
    let (status, out) = match method.as_str() {
        "PUT" => {
            puts.fetch_add(1, Ordering::SeqCst);
            objects.lock().unwrap().insert(path, body);
            ("200 OK", Vec::new())
        }
        "GET" => {
            gets.fetch_add(1, Ordering::SeqCst);
            match objects.lock().unwrap().get(&path).cloned() {
                Some(b) => ("200 OK", b),
                None => ("404 Not Found", Vec::new()),
            }
        }
        _ => ("405 Method Not Allowed", Vec::new()),
    };
    let head = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", out.len());
    let _ = conn.write_all(head.as_bytes()).and_then(|()| conn.write_all(&out));
}

async fn infer_from_cli_flags(
    home: &Path,
    [store_flag, location]: [&str; 2],
    recipes: &[(&str, &str)],
    upstream: &(dyn Transport + Sync),
) -> (String, Vec<u8>) {
    let home_arg = home.to_string_lossy().into_owned();
    let model_arg = format!("id={MODEL},device=cpu,sessions=1");
    let flags = ["--listen", "127.0.0.1:0", "--catalog-dir", &home_arg, store_flag, location, "--model", &model_arg];
    let mut args = Args::parse_with(flags.map(String::from), |_| None).unwrap();
    let cat = Catalog::http(
        PathBuf::from(args.catalog_dir.as_deref().unwrap()),
        None,
        args.catalog_store.as_deref(),
        args.catalog_data.as_deref().map(Path::new),
    )
    .unwrap();
    let name = args.by_id[0].name.clone();
    by(&cat, recipes, upstream, Some("alice"), false).resolve_all(&mut args.models, &args.by_id).unwrap();
    let bundle = args.models[0].bundle.clone();
    let s = Server::start(
        args.listen,
        args.models,
        DEFAULT_MAX_MESSAGE_BYTES,
        Serve { catalog: Some(cat), ..Serve::default() },
    )
    .await
    .unwrap();
    s.load().await.unwrap();
    let mut k = GrpcInferenceServiceClient::<Channel>::connect(format!("http://{}", s.local_addr())).await.unwrap();
    let req = ModelInferRequest {
        model_name: name,
        inputs: vec![InferInputTensor {
            name: "texts".into(),
            datatype: "BYTES".into(),
            shape: vec![1],
            contents: Some(InferTensorContents {
                bytes_contents: vec![b"The quick brown fox".to_vec()],
                ..Default::default()
            }),
            ..Default::default()
        }],
        ..Default::default()
    };
    let out = k.model_infer(req).await.unwrap().into_inner();
    s.stop().await;
    (bundle, out.raw_output_contents[0].to_vec())
}

#[tokio::test]
async fn catalog_data_and_file_store_seal_and_serve_a_recipe_with_zero_upstream_requests() {
    let (home, store, baseline_home) = (scratch("airgap-home"), scratch("airgap-store"), scratch("airgap-ref"));
    let (files, recipe) = repository(|_| {});
    let recipes = [(MODEL, recipe.as_str())];
    seed_blobs(&store, &files);

    // Upstream points to a live counting listener serving nothing (404): zero
    // connections may reach it when the store holds the three pinned blobs.
    let dead_upstream = Loopback::serve(HashMap::new());
    let counting_upstream = ToLoopback::new(HF, &dead_upstream);
    let flags = ["--catalog-store", &file_store_url(&store)];
    let (dir, got) = infer_from_cli_flags(&home, flags, &recipes, &counting_upstream).await;
    assert_eq!(dead_upstream.gets(), 0, "air-gapped seal made zero upstream HTTP requests");
    turbo_bundle::seal::verify(Path::new(&dir)).unwrap();

    let (data_home, data) = (scratch("data-offline-home"), scratch("data-offline"));
    seed_blobs(&data.join("public"), &files);
    let flags = ["--catalog-data", data.to_str().unwrap()];
    let (dir, from_data) = infer_from_cli_flags(&data_home, flags, &recipes, &counting_upstream).await;
    assert_eq!(dead_upstream.gets(), 0);
    turbo_bundle::seal::verify(Path::new(&dir)).unwrap();

    // Vectors match a normal upstream seal byte-for-byte.
    let ref_server = Loopback::serve(files);
    let ref_cat = catalog(&baseline_home, Index::builtin(), Unreachable::default());
    let (_, want) =
        serve_and_embed(&by(&ref_cat, &recipes, &ToLoopback::new(HF, &ref_server), None, false), MODEL).await;
    assert_eq!(got, want);
    assert_eq!(from_data, want);
}

#[tokio::test]
async fn catalog_data_fills_a_public_miss_with_the_verified_download() {
    let (home, data) = (scratch("data-miss-home"), scratch("data-miss"));
    let (mut files, recipe) = repository(|_| {});
    let server = Loopback::serve(files.clone());
    let weights = files.remove(&format!("/{MODEL}/resolve/{COMMIT}/model.safetensors")).unwrap();
    seed_blobs(&data.join("public"), &files);
    let flags = ["--catalog-data", data.to_str().unwrap()];
    let recipes = [(MODEL, recipe.as_str())];
    let (dir, _) = infer_from_cli_flags(&home, flags, &recipes, &ToLoopback::new(HF, &server)).await;
    turbo_bundle::seal::verify(Path::new(&dir)).unwrap();
    assert_eq!(server.gets(), 1);
    assert_eq!(read(&data.join("public/blobs/sha256").join(Sha256::of(&weights).to_string())), weights);
    assert!(!data.join("private/blobs").exists());
}

#[test]
fn catalog_data_keeps_accept_first_files_private() {
    let (home, data) = (scratch("data-terms-home"), scratch("data-terms"));
    let cat = Catalog::http(home.to_path_buf(), None, None, Some(&data)).unwrap();
    let (files, share) = repository(|r| r["manifest"]["model"]["license"] = "CC-BY-SA-4.0".into());
    let server = Loopback::serve(files.clone());
    let online = ToLoopback::new(HF, &server);
    let recipes = [(MODEL, share.as_str())];
    let err = by(&cat, &recipes, &online, Some("alice"), false).resolve(MODEL).unwrap_err();
    assert!(err.contains("has not accepted CC-BY-SA-4.0"), "{err}");
    assert_eq!(server.gets(), 0);
    assert!(!home.join(BUNDLES).exists());

    // Even when public has identical files, share-alike must fill private.
    seed_blobs(&data.join("public"), &files);
    by(&cat, &recipes, &online, Some("alice"), true).resolve(MODEL).unwrap();
    assert_eq!(server.gets(), 3);
    for bytes in files.values() {
        assert_eq!(read(&Blobs::new(data.join("private")).path(&Sha256::of(bytes))), *bytes);
    }
    let other = scratch("data-terms-other");
    let other_cat = Catalog::http(other.to_path_buf(), None, None, Some(&data)).unwrap();
    by(&other_cat, &recipes, &online, Some("alice"), false).resolve(MODEL).unwrap();
    assert_eq!(server.gets(), 3, "uses the shared acceptance and private files");
}

#[test]
fn catalog_data_skips_both_stores_when_a_notice_makes_a_recipe_local_only() {
    let (home, data) = (scratch("data-local-home"), scratch("data-local"));
    let cat = Catalog::http(home.to_path_buf(), None, None, Some(&data)).unwrap();
    let (mut files, notice) = repository(|r| r["notice"] = "Per-start notice.".into());
    let server = Loopback::serve(files.clone());
    let online = ToLoopback::new(HF, &server);
    let weights = files.remove(&format!("/{MODEL}/resolve/{COMMIT}/model.safetensors")).unwrap();
    for side in ["public", "private"] {
        seed_blobs(&data.join(side), &files);
    }
    let recipes = [(MODEL, notice.as_str())];
    let err = by(&cat, &recipes, &online, Some("alice"), false).resolve(MODEL).unwrap_err();
    assert!(err.contains("--accept-terms"), "{err}");
    assert_eq!(server.gets(), 0);
    by(&cat, &recipes, &online, Some("alice"), true).resolve(MODEL).unwrap();
    assert_eq!(server.gets(), 3);
    for side in ["public", "private"] {
        assert!(!Blobs::new(data.join(side)).path(&Sha256::of(&weights)).exists());
    }
}

#[tokio::test]
async fn a_keeper_store_writes_back_verified_recipe_blobs_so_a_second_home_seals_with_zero_upstream_hits() {
    let (home1, home2, store) = (scratch("keep-home1"), scratch("keep-home2"), scratch("keep-store"));
    let (files, recipe) = repository(|_| {});
    let recipes = [(MODEL, recipe.as_str())];
    let server = Loopback::serve(files.clone());
    let online = ToLoopback::new(HF, &server);
    let store_url = file_store_url(&store);

    // First node: empty store, fetches upstream once and writes all three
    // verified blobs into blobs/sha256/<hex>.
    let flags = ["--catalog-store", &store_url];
    let (_, first) = infer_from_cli_flags(&home1, flags, &recipes, &online).await;
    assert_eq!(server.gets(), 3);
    let blobs = Blobs::new(&store);
    for bytes in files.values() {
        assert_eq!(std::fs::read(blobs.path(&Sha256::of(bytes))).unwrap(), *bytes);
    }
    drop(server);

    // Second node: fresh zoo home, unreachable upstream, seals from the store.
    let offline = Unreachable::default();
    let (dir2, second) = infer_from_cli_flags(&home2, flags, &recipes, &offline).await;
    assert_eq!(offline.0.load(Ordering::SeqCst), 0);
    assert_eq!(second, first);
    turbo_bundle::seal::verify(Path::new(&dir2)).unwrap();

    // S3 keeper store (s3://models/zoo on loopback): same read-through and write-back.
    let (s3_home1, s3_home2) = (scratch("s3-home1"), scratch("s3-home2"));
    let s3 = S3Loopback::start();
    let bucket = S3Bucket::with("s3://models/zoo", Some(&s3.endpoint), "us-east-1", None).unwrap();
    let s3_cat1 = catalog(&s3_home1, Index::builtin(), Sources::new().then_keep("s3://models/zoo", bucket.clone()));
    let up = Loopback::serve(files.clone());
    by(&s3_cat1, &recipes, &ToLoopback::new(HF, &up), None, false).resolve(MODEL).unwrap();
    assert_eq!((s3.gets.load(Ordering::SeqCst), s3.puts.load(Ordering::SeqCst), up.gets()), (3, 3, 3));
    for bytes in files.values() {
        let key = format!("/models/zoo/blobs/sha256/{}", Sha256::of(bytes));
        assert_eq!(s3.objects.lock().unwrap().get(&key), Some(bytes));
    }
    drop(up);

    let s3_cat2 = catalog(&s3_home2, Index::builtin(), Sources::new().then_keep("s3://models/zoo", bucket));
    let s3_offline = Unreachable::default();
    let s3_dir = by(&s3_cat2, &recipes, &s3_offline, None, false).resolve(MODEL).unwrap();
    assert_eq!(s3_offline.0.load(Ordering::SeqCst), 0);
    assert_eq!(s3.gets.load(Ordering::SeqCst), 6);
    turbo_bundle::seal::verify(&s3_dir).unwrap();
}

#[test]
fn a_corrupt_or_oversized_store_blob_is_never_sealed_and_matches_the_read_through_contract() {
    let (home, store) = (scratch("corrupt-home"), scratch("corrupt-store"));
    let (files, recipe) = repository(|_| {});
    let recipes = [(MODEL, recipe.as_str())];
    seed_blobs(&store, &files);

    let weights_key = format!("/turbo-testdata/tiny-bert-static-16/resolve/{COMMIT}/model.safetensors");
    let authentic_weights = files[&weights_key].clone();
    let weights_sha = Sha256::of(&authentic_weights);
    let blob_path = Blobs::new(&store).path(&weights_sha);
    std::fs::write(&blob_path, b"tampered weights in the store").unwrap();

    let cat = Catalog::http(home.to_path_buf(), None, Some(&file_store_url(&store)), None).unwrap();

    // Offline upstream: tampered store bytes are refused naming the SHA-256
    // mismatch, upstream is tried only for the corrupt file, and nothing is sealed.
    let offline = Unreachable::default();
    let e = by(&cat, &recipes, &offline, Some("alice"), false).resolve(MODEL).unwrap_err();
    assert!(e.contains("model.safetensors: SHA-256 is") && e.contains(&weights_sha.to_string()), "{e}");
    assert_eq!(offline.0.load(Ordering::SeqCst), 1, "tokenizer.json hit the store; stopped at model.safetensors");
    assert!(names(&home.join(BUNDLES)).is_empty(), "tampered bytes are never sealed");

    // Online upstream: tampered store bytes are passed over, only the one
    // corrupt file is fetched from upstream, and the keeper store is repaired.
    let server = Loopback::serve(files);
    let online = ToLoopback::new(HF, &server);
    let dir = by(&cat, &recipes, &online, Some("alice"), false).resolve(MODEL).unwrap();
    assert_eq!(server.gets(), 1, "only the corrupt blob fell back to upstream");
    assert_eq!(std::fs::read(dir.join("weights/static.safetensors")).unwrap(), authentic_weights);
    assert_eq!(std::fs::read(&blob_path).unwrap(), authentic_weights, "store blob repaired with verified bytes");
    turbo_bundle::seal::verify(&dir).unwrap();
    drop(server);

    // Oversized store blob (> upstream_cap) with offline upstream is refused too.
    let cap_home = scratch("cap-store-home");
    let cap_cat = Catalog::http(cap_home.to_path_buf(), None, Some(&file_store_url(&store)), None).unwrap();
    let cap_offline = Unreachable::default();
    let mut capped = by(&cap_cat, &recipes, &cap_offline, None, false);
    capped.upstream_cap = 64;
    let e = capped.resolve(MODEL).unwrap_err();
    assert!(e.contains("tokenizer.json: more than 64 bytes, the most read of one file"), "{e}");
    assert!(names(&cap_home.join(BUNDLES)).is_empty());

    // Bad bytes from upstream on a store miss are never written into the keeper store.
    let (bad_up_home, bad_up_store) = (scratch("bad-up-home"), scratch("bad-up-store"));
    let (bad_files, bad_recipe) = repository(|_| {});
    let bad_server = Loopback::serve(bad_files);
    bad_server.put(&weights_key, b"upstream tamper".to_vec());
    let bad_cat = Catalog::http(bad_up_home.to_path_buf(), None, Some(&file_store_url(&bad_up_store)), None).unwrap();
    let e = by(&bad_cat, &[(MODEL, bad_recipe.as_str())], &ToLoopback::new(HF, &bad_server), None, false)
        .resolve(MODEL)
        .unwrap_err();
    assert!(e.contains("model.safetensors: SHA-256 is"), "{e}");
    assert!(!Blobs::new(&bad_up_store).path(&weights_sha).exists());
    assert!(!Blobs::new(&bad_up_store).path(&Sha256::of(b"upstream tamper")).exists());
    #[cfg(unix)]
    {
        let (sym_home, sym_store) = (scratch("sym-home"), scratch("sym-store"));
        seed_blobs(&sym_store, &repository(|_| {}).0);
        let target = sym_home.join("outside");
        std::fs::write(&target, &authentic_weights).unwrap();
        let sym_blob = Blobs::new(&sym_store).path(&weights_sha);
        std::fs::remove_file(&sym_blob).unwrap();
        std::os::unix::fs::symlink(&target, &sym_blob).unwrap();
        let sym_cat = Catalog::http(sym_home.to_path_buf(), None, Some(&file_store_url(&sym_store)), None).unwrap();
        let sym_off = Unreachable::default();
        let e = by(&sym_cat, &recipes, &sym_off, None, false).resolve(MODEL).unwrap_err();
        assert!(e.contains("not a plain file"), "{e}");
    }
}

#[test]
fn accept_first_and_notice_gated_recipes_are_refused_before_any_store_read() {
    let store_dir = scratch("gate-store");
    let (files, _) = repository(|_| {});
    seed_blobs(&store_dir, &files);

    // 1. Share-alike (redistributable accept-first): refused with 0 store reads
    // until accepted, then sealed from the store with 0 upstream requests.
    let sa_home = scratch("gate-sa");
    let (_, sa_recipe) = repository(|r| r["manifest"]["model"]["license"] = "CC-BY-SA-4.0".into());
    let sa_recipes = [(MODEL, sa_recipe.as_str())];
    let counting = CountingStore::new(&store_dir);
    let sa_cat = catalog(&sa_home, Index::builtin(), Sources::new().then_keep("file:///store", counting.clone()));
    let offline = Unreachable::default();

    let e = by(&sa_cat, &sa_recipes, &offline, Some("alice"), false).resolve(MODEL).unwrap_err();
    assert!(e.contains("alice has not accepted CC-BY-SA-4.0"), "{e}");
    let e = by(&sa_cat, &sa_recipes, &offline, None, true).resolve(MODEL).unwrap_err();
    assert!(e.contains("no USER is set"), "{e}");
    assert_eq!((counting.reads(), offline.0.load(Ordering::SeqCst)), (0, 0), "no store read before licence gate");
    assert!(!sa_home.join(BUNDLES).exists());

    let dir = by(&sa_cat, &sa_recipes, &offline, Some("alice"), true).resolve(MODEL).unwrap();
    assert_eq!((counting.reads(), offline.0.load(Ordering::SeqCst)), (3, 0));
    turbo_bundle::seal::verify(&dir).unwrap();

    // 2. Notice-gated (with_notice and unrecorded notice): refused before any store read.
    let notice_home = scratch("gate-notice");
    let (_, notice_recipe) = repository(|r| {
        r["notice"] = "Restricted dataset notice.".into();
        r["notice_terms"] = "https://example.org/terms".into();
    });
    let (_, unrecorded_recipe) = repository(|r| r["notice"] = "Per-start notice with no URL.".into());
    let notice_counting = CountingStore::new(&store_dir);
    let notice_cat =
        catalog(&notice_home, Index::builtin(), Sources::new().then_keep("file:///store", notice_counting.clone()));
    for json in [notice_recipe.as_str(), unrecorded_recipe.as_str()] {
        let e = by(&notice_cat, &[(MODEL, json)], &offline, Some("alice"), false).resolve(MODEL).unwrap_err();
        assert!(e.contains("--accept-terms"), "{e}");
    }
    let e = by(&notice_cat, &[(MODEL, notice_recipe.as_str())], &offline, None, false).resolve(MODEL).unwrap_err();
    assert!(e.contains("no USER is set"), "{e}");
    assert_eq!((notice_counting.reads(), offline.0.load(Ordering::SeqCst)), (0, 0));

    // 3. Non-commercial (CC-BY-NC-4.0, CLASS_LOCAL_ONLY): refused before any
    // store read without acceptance or USER, and neither reads nor writes the
    // shared store even after acceptance.
    let nc_home = scratch("gate-nc");
    let (_, nc_recipe) = repository(|r| r["manifest"]["model"]["license"] = "CC-BY-NC-4.0".into());
    let nc_recipes = [(MODEL, nc_recipe.as_str())];
    let nc_counting = CountingStore::new(&store_dir);
    let nc_cat = catalog(&nc_home, Index::builtin(), Sources::new().then_keep("file:///store", nc_counting.clone()));
    let server = Loopback::serve(files);
    let online = ToLoopback::new(HF, &server);

    let e = by(&nc_cat, &nc_recipes, &online, None, false).resolve(MODEL).unwrap_err();
    assert!(e.contains("no USER is set"), "{e}");
    let e = by(&nc_cat, &nc_recipes, &online, Some("alice"), false).resolve(MODEL).unwrap_err();
    assert!(e.contains("alice has not accepted CC-BY-NC-4.0"), "{e}");
    assert_eq!((nc_counting.reads(), server.gets()), (0, 0));

    let mut acc = Acceptances::default();
    acc.accept(&"alice".parse().unwrap(), Requirement::of(Licence::CcByNc40).unwrap().licence, 1_792_000_000).unwrap();
    acc.save(&nc_home.join("acceptances.json")).unwrap();
    let nc_dir = by(&nc_cat, &nc_recipes, &online, Some("alice"), false).resolve(MODEL).unwrap();
    assert_eq!((nc_counting.reads(), nc_counting.writes(), server.gets()), (0, 0, 3));
    turbo_bundle::seal::verify(&nc_dir).unwrap();
}
