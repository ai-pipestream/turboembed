//! `Manifest::is_text_embedder` for a bundle that only embeds, for each
//! thing an encoder can carry, and for another task.

use std::path::Path;

use serde_json::{Value, json};
use turbo::manifest::Manifest;

fn manifest(bundle: &str) -> Value {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata").join(bundle);
    serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap()
}

fn embeds(m: Value) -> bool {
    serde_json::from_value::<Manifest>(m).unwrap().is_text_embedder()
}

#[test]
fn a_bundle_that_only_pools_its_encoder_is_for_embedding() {
    assert!(embeds(manifest("tiny-bert-bundle")));
}

#[test]
fn a_bundle_that_carries_something_on_its_encoder_is_not() {
    let heads = manifest("tiny-bert-heads-bundle");
    assert_eq!(heads["task"], "TASK_EMBED");
    assert!(!embeds(heads), "task heads");

    let mut sparse = manifest("tiny-bert-bundle");
    sparse["embed"]["sparse"] = json!({ "pooling": "SPARSE_POOLING_MAXLOG" });
    assert!(!embeds(sparse), "learned sparse terms");

    for (key, what) in [
        ("classifier", json!({ "kind": "CLASSIFIER_SEQUENCE", "labels": ["joy", "anger"] })),
        ("projection", json!({ "dim": 16 })),
    ] {
        let mut m = manifest("tiny-bert-bundle");
        m[key] = what;
        assert!(!embeds(m), "{key}");
    }
}

/// A reranker has no embedding at all.
#[test]
fn a_bundle_of_another_task_is_not() {
    let mut m = manifest("tiny-bert-bundle");
    m["task"] = json!("TASK_RERANK");
    m.as_object_mut().unwrap().remove("embed");
    assert!(!embeds(m));
}
