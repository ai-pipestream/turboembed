//! `--model id=ID` for a zoo encoder bundle (catalog::by_id): an index
//! entry of a sealed bundle, its files served over HTTP on loopback, is
//! fetched into the zoo's cache with every file checked by size, SHA-256
//! and SHA-512, and served; the second start reads the cache with no
//! transport. An entry whose licences need acceptance is refused before
//! any request unless accepted, and `--accept-terms` records it.

#![cfg(all(feature = "full", feature = "catalog-http"))]

mod model_by_id_support;

use std::collections::HashMap;
use std::sync::atomic::Ordering;

use model_by_id_support::*;
use turbo_zoo::import::{BundleImport, Described};
use turbo_zoo::{Acceptances, Index, Licence, Offline, Requirement, TrainingData, UserId};

const BASE: &str = "https://example.org";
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
