//! `--model id=ID` for a zoo encoder bundle (catalog::by_id): an index
//! entry of a sealed bundle, its files served over HTTP on loopback, is
//! fetched into the zoo's cache with every file checked by size, SHA-256
//! and SHA-512, and served; the second start reads the cache with no
//! transport. An entry whose licences need acceptance is refused before
//! any request unless accepted, and `--accept-terms` records it.

#![cfg(all(feature = "full", feature = "catalog-http"))]

use crate::model_by_id_support;

use std::collections::HashMap;
use std::sync::atomic::Ordering;

use model_by_id_support::*;
use turbo_zoo::import::{BundleImport, Described, add_revision_to, add_to};
use turbo_zoo::{Acceptances, Index, Licence, Offline, Requirement, TrainingData, UserId};

const BASE: &str = "https://example.org";
const BERT_FILES: [&str; 4] =
    ["manifest.json", "reference/reference.safetensors", "tokenizer.json", "weights/model.safetensors"];
const FILES: [&str; 5] = [
    "manifest.json",
    "quality/texts.jsonl",
    "reference/reference.safetensors",
    "tokenizer.json",
    "weights/static.safetensors",
];

fn home(name: &str) -> turbo_scratch::Scratch {
    let d = std::env::temp_dir().join(format!("turbo-kserve-by-id-zoo-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    turbo_scratch::Scratch::at(d)
}

/// The tiny static bundle as the zoo entry `id`, published at
/// `BASE/<id>/`, trained on `trained_on`; and its files by request path.
fn published(id: &str, trained_on: Vec<TrainingData>) -> (Index, HashMap<String, Vec<u8>>) {
    let bundle = testdata("tiny-static-bundle");
    let described = Described {
        license_terms: "https://example.org/LICENSE".parse().unwrap(),
        trained_on,
        attribution: Some("Example attribution.".into()),
        origin: None,
        component: None,
        language: None,
    };
    let spec = BundleImport { id: id.parse().unwrap(), base: format!("{BASE}/{id}").parse().unwrap(), described };
    let entry = turbo_zoo::import::bundle(&bundle, spec).unwrap();
    let index = Index::parse(Index::to_canonical_json(&[entry]).as_bytes()).unwrap();
    let files = FILES.iter().map(|f| (format!("/{id}/{f}"), read(&bundle.join(f)))).collect();
    (index, files)
}

#[tokio::test]
async fn a_zoo_bundle_named_by_id_is_fetched_verified_then_served_offline() {
    let home = home("fetch");
    let (index, files) = published("tiny-static", Vec::new());
    let server = Loopback::serve(files);
    let net = Unreachable::default();
    let online = catalog(&home, index.clone(), ToLoopback::new(BASE, &server));
    let (dir, first) = serve_and_embed(&by(&online, &[], &net, None, false), MODEL).await;
    assert_eq!(server.gets(), FILES.len(), "every file once");
    assert_eq!(dir, home.join("artifacts").join("tiny-static").to_string_lossy());
    drop(server);

    // The second start reads the cache and verifies it, with no transport.
    let offline = catalog(&home, index, Offline);
    let (again, second) = serve_and_embed(&by(&offline, &[], &net, None, false), "tiny-static").await;
    assert_eq!((again, second), (dir, first));
    assert_eq!(net.0.load(Ordering::SeqCst), 0, "a zoo bundle never asks the recipe transport");
}

#[test]
fn bytes_that_are_not_the_entrys_are_never_kept() {
    let home = home("integrity");
    let (index, files) = published("tiny-static", Vec::new());
    let server = Loopback::serve(files);
    server.put("/tiny-static/tokenizer.json", b"{}".to_vec());
    let cat = catalog(&home, index, ToLoopback::new(BASE, &server));
    let e = by(&cat, &[], &Unreachable::default(), None, false).resolve("tiny-static").unwrap_err();
    assert!(e.contains("tokenizer.json") && e.contains("size"), "{e}");
    assert!(!home.join("artifacts").join("tiny-static").join("tokenizer.json").exists());
}

#[test]
fn a_bundle_trained_on_share_alike_data_is_refused_before_any_request_unless_accepted() {
    let home = home("accept");
    let data = TrainingData {
        name: "Example treebank".into(),
        license: Licence::CcBySa40,
        license_terms: "https://example.org/treebank/LICENSE".parse().unwrap(),
    };
    let (index, files) = published("tiny-static-sa", vec![data]);
    let server = Loopback::serve(files);
    let cat = catalog(&home, index, ToLoopback::new(BASE, &server));
    let net = Unreachable::default();
    let e = by(&cat, &[], &net, Some("alice"), false).resolve("tiny-static-sa").unwrap_err();
    assert!(e.contains("alice has not accepted CC-BY-SA-4.0") && e.contains("--accept-terms"), "{e}");
    let e = by(&cat, &[], &net, None, false).resolve("tiny-static-sa").unwrap_err();
    assert!(e.contains("no USER is set"), "{e}");
    assert_eq!(server.gets(), 0, "refused before any request");
    assert!(!home.join("artifacts").exists());

    let dir = by(&cat, &[], &net, Some("alice"), true).resolve("tiny-static-sa").unwrap();
    assert_eq!(server.gets(), FILES.len());
    assert!(dir.join("manifest.json").is_file());
    let alice: UserId = "alice".parse().unwrap();
    let sa = Requirement::of(Licence::CcBySa40).unwrap();
    assert!(Acceptances::load(&home.join("acceptances.json")).unwrap().has(&alice, &sa));
    // Accepted now, the next start needs no flag; another user still does.
    by(&cat, &[], &net, Some("alice"), false).resolve("tiny-static-sa").unwrap();
    let e = by(&cat, &[], &net, Some("bob"), false).resolve("tiny-static-sa").unwrap_err();
    assert!(e.contains("bob has not accepted"), "{e}");
    assert_eq!(server.gets(), FILES.len(), "the cache serves both starts");
}

#[tokio::test]
async fn server_zoo_loader_resolves_latest_dated_and_original_revisions_without_cache_collision() {
    let home = home("revisions");
    let bert_dir = testdata("tiny-bert-bundle");
    let static_dir = testdata("tiny-static-bundle");
    let make_spec = |sub: &str| BundleImport {
        id: "tiny-rev".parse().unwrap(),
        base: format!("{BASE}/tiny-rev/{sub}").parse().unwrap(),
        described: Described {
            license_terms: "https://example.org/LICENSE".parse().unwrap(),
            trained_on: Vec::new(),
            attribution: Some("Example attribution.".into()),
            origin: None,
            component: None,
            language: None,
        },
    };
    let orig_entry = turbo_zoo::import::bundle(&bert_dir, make_spec("v0")).unwrap();
    let rev_entry = turbo_zoo::import::bundle(&static_dir, make_spec("2026-05-01")).unwrap();
    let empty = Index::to_canonical_json(&[]);
    let with_orig = add_to(empty.as_bytes(), orig_entry).unwrap();
    let with_rev = add_revision_to(
        with_orig.as_bytes(),
        rev_entry,
        "2026-05-01".parse().unwrap(),
        "Switch tiny-rev bundle to static table.",
    )
    .unwrap();
    let index = Index::parse(with_rev.as_bytes()).unwrap();

    let mut served_files = HashMap::new();
    for f in BERT_FILES {
        served_files.insert(format!("/tiny-rev/v0/{f}"), read(&bert_dir.join(f)));
    }
    for f in FILES {
        served_files.insert(format!("/tiny-rev/2026-05-01/{f}"), read(&static_dir.join(f)));
    }

    let server = Loopback::serve(served_files);
    let net = Unreachable::default();
    let online = catalog(&home, index.clone(), ToLoopback::new(BASE, &server));

    // 1. `@1-no-revision` fetches and serves the original tiny-bert bundle in `artifacts/tiny-rev`.
    let (orig_cached, orig_vec) = serve_and_embed(&by(&online, &[], &net, None, false), "tiny-rev@1-no-revision").await;
    assert_eq!(orig_cached, home.join("artifacts").join("tiny-rev").to_string_lossy());
    assert_eq!(server.gets(), BERT_FILES.len());

    // 2. `@1` resolves to the latest revision (`2026-05-01`) in `artifacts/tiny-rev@revision-2026-05-01`
    //    without overwriting `artifacts/tiny-rev`.
    let (rev_cached, rev_vec) = serve_and_embed(&by(&online, &[], &net, None, false), "tiny-rev@1").await;
    assert_eq!(rev_cached, home.join("artifacts").join("tiny-rev@revision-2026-05-01").to_string_lossy());
    assert_eq!(server.gets(), BERT_FILES.len() + FILES.len());
    assert_ne!(orig_vec, rev_vec, "original BERT and revised static bundle produce distinct embeddings");
    drop(server);

    // 3. Offline starts serve all three reference forms (`@1`, `@1-revision-2026-05-01`, `@1-no-revision`) from cache.
    let offline = catalog(&home, index, Offline);
    let (d_dated, v_dated) =
        serve_and_embed(&by(&offline, &[], &net, None, false), "tiny-rev@1-revision-2026-05-01").await;
    assert_eq!((d_dated, v_dated), (rev_cached, rev_vec));
    let (d_orig_again, v_orig_again) =
        serve_and_embed(&by(&offline, &[], &net, None, false), "tiny-rev@1-no-revision").await;
    assert_eq!((d_orig_again, v_orig_again), (orig_cached, orig_vec));
}
