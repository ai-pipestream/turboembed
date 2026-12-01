use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::Ordering;

use turbo::deberta::Config;
use turbo::deberta::package::{PackageManifest, digest};
use turbo::safetensors::File;

use super::*;

static DIGEST_TEST_LOCK: Mutex<()> = Mutex::new(());

const REDUCED_RELATION: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../analysis/relation/tests/fixtures/gliner2/reduced.safetensors");
const REDUCED_EXTRA: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../analysis/schema-extract/tests/fixtures/extra.safetensors");
const REDUCED_SPM: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/sentencepiece/unigram-identity.model");

fn overlay_safetensors(base: &[u8], over: &[u8]) -> Vec<u8> {
    let (b, o) = (File::parse("base", base).unwrap(), File::parse("over", over).unwrap());
    let names_of = |bytes: &[u8]| -> Vec<String> {
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
        header.keys().filter(|k| *k != "__metadata__").cloned().collect()
    };
    let mut names: Vec<String> = names_of(base).into_iter().chain(names_of(over)).collect();
    names.sort();
    names.dedup();
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for name in names {
        let tensor = o.tensor(&name).or_else(|| b.tensor(&name)).unwrap();
        let start = data.len();
        data.extend_from_slice(tensor.data);
        header.insert(
            name,
            serde_json::json!({"dtype": "F32", "shape": tensor.shape, "data_offsets": [start, data.len()]}),
        );
    }
    let mut encoded = serde_json::to_vec(&header).unwrap();
    encoded.resize(encoded.len().next_multiple_of(8), b' ');
    let mut out = (encoded.len() as u64).to_le_bytes().to_vec();
    out.extend(encoded);
    out.extend(data);
    out
}

fn write_reduced_package(root: &Path) {
    let config = Config {
        hidden: 32,
        intermediate: 48,
        heads: 2,
        layers: 2,
        vocabulary: 800,
        max_sequence: 512,
        position_buckets: 8,
        max_relative_positions: 32,
        layer_norm_eps: 1e-7,
    };
    let combined =
        overlay_safetensors(&std::fs::read(REDUCED_RELATION).unwrap(), &std::fs::read(REDUCED_EXTRA).unwrap());
    let encoder_weights = turbo_bundle::deberta::convert(&config, &combined, "encoder.").unwrap();
    let manifest = PackageManifest {
        version: 1,
        config,
        source_repository: "reduced".into(),
        source_revision: "0000000000000000000000000000000000000000".into(),
        source_license: "Apache-2.0".into(),
        weights_sha256: digest(&encoder_weights),
    };
    std::fs::create_dir_all(root.join("encoder")).unwrap();
    std::fs::write(root.join("encoder/weights.safetensors"), encoder_weights).unwrap();
    std::fs::write(root.join("encoder/deberta.json"), serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    std::fs::write(root.join("model.safetensors"), combined).unwrap();
    std::fs::write(
        root.join("config.json"),
        br#"{"counting_layer":"count_lstm_v2","token_pooling":"first","max_width":8}"#,
    )
    .unwrap();
    std::fs::write(
        root.join("added_tokens.json"),
        br#"{"[SEP_STRUCT]":790,"[SEP_TEXT]":791,"[P]":792,"[C]":793,"[E]":794,"[L]":795,"[DESCRIPTION]":796}"#,
    )
    .unwrap();
    std::fs::copy(REDUCED_SPM, root.join("spm.model")).unwrap();
}

#[test]
fn package_identity_covers_every_effective_input() {
    let _guard = DIGEST_TEST_LOCK.lock().unwrap();
    let dir = turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("gliner2-identity-{}", std::process::id())));
    std::fs::create_dir_all(dir.join("encoder")).unwrap();
    let names = [
        "config.json",
        "model.safetensors",
        "added_tokens.json",
        "spm.model",
        "encoder/deberta.json",
        "encoder/weights.safetensors",
    ];
    for name in names {
        std::fs::write(dir.join(name), name.as_bytes()).unwrap();
    }
    let first = package_digest(dir.path()).unwrap();
    for name in names {
        let path = dir.join(name);
        let original = std::fs::read(&path).unwrap();
        std::fs::write(&path, b"changed").unwrap();
        assert_ne!(package_digest(dir.path()).unwrap(), first, "{name}");
        std::fs::write(&path, original).unwrap();
    }
}

#[test]
fn package_digest_rejects_oversized_encoder_manifest() {
    let _guard = DIGEST_TEST_LOCK.lock().unwrap();
    let dir =
        turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("gliner2-oversized-{}", std::process::id())));
    write_reduced_package(dir.path());
    std::fs::OpenOptions::new()
        .write(true)
        .open(dir.join("encoder/deberta.json"))
        .unwrap()
        .set_len(MAX_MANIFEST_BYTES + 1)
        .unwrap();
    let error = package_digest(dir.path()).unwrap_err();
    assert!(error.0.contains("encoder/deberta.json") || error.0.contains("encoder\\deberta.json"));
    assert!(error.0.contains("byte limit exceeded"));
}

#[test]
fn predict_partitioned_hashes_package_once_and_matches_single_thread() {
    let _guard = DIGEST_TEST_LOCK.lock().unwrap();
    let dir = turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("gliner2-workers-{}", std::process::id())));
    write_reduced_package(dir.path());

    let sentences = vec![
        Sentence { words: vec!["Alice".into(), "works".into(), "in".into()], labels: vec!["O".into(); 3] },
        Sentence { words: vec!["Paris".into(), "is".into(), "cold".into()], labels: vec!["O".into(); 3] },
        Sentence { words: vec!["Bob".into(), "visited".into(), "Rome".into()], labels: vec!["O".into(); 3] },
        Sentence { words: vec!["Ada".into(), "reads".into(), "code".into()], labels: vec!["O".into(); 3] },
    ];
    let all_types = vec!["person".into(), "location".into()];
    let hold_out = vec!["location".into()];
    let seen_types = vec!["person".into()];
    let schema = gliner_eval::digest(&all_types, 0.5, None);

    PACKAGE_DIGEST_CALLS.store(0, Ordering::SeqCst);
    let (single_model, single_rec) = open_model(dir.path()).unwrap();
    let single_id =
        format!("gliner2:{}@{}#{}", single_model.model().id, single_model.model().revision, single_rec.manifest_sha256);
    let single_cal = Calibration::uniform(&all_types, schema.clone(), 0.5, single_id);
    let single = predict_partitioned(
        dir.path(),
        single_model,
        &sentences,
        &all_types,
        &hold_out,
        &seen_types,
        0.5,
        1,
        None,
        &single_cal,
        None,
    )
    .unwrap();
    assert_eq!(PACKAGE_DIGEST_CALLS.load(Ordering::SeqCst), 1);

    PACKAGE_DIGEST_CALLS.store(0, Ordering::SeqCst);
    let (worker_model, worker_rec) = open_model(dir.path()).unwrap();
    let worker_id =
        format!("gliner2:{}@{}#{}", worker_model.model().id, worker_model.model().revision, worker_rec.manifest_sha256);
    let worker_cal = Calibration::uniform(&all_types, schema, 0.5, worker_id);
    let partitioned = predict_partitioned(
        dir.path(),
        worker_model,
        &sentences,
        &all_types,
        &hold_out,
        &seen_types,
        0.5,
        3,
        None,
        &worker_cal,
        None,
    )
    .unwrap();
    assert_eq!(PACKAGE_DIGEST_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(partitioned.all, single.all);
    assert_eq!(partitioned.held, single.held);
    assert_eq!(partitioned.seen, single.seen);
    let _ = BTreeMap::<String, String>::new();
}
