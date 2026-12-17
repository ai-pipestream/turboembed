//! Session pooling, sequence limits and execution metadata on a sealed
//! [`GlirelRelations`] package.

mod device_support;

use device_support::*;
use turbo::deberta::package::digest;
use turbo_relation::encoder::{Device, EncoderOptions, EncoderStates};
use turbo_relation::{GlirelRelations, RelationScorer};
use turbo_scratch::Scratch;

#[test]
fn glirel_package_opens_sibling_sessions_and_reports_limits_and_execution() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-relation-glirel-sessions-{}", std::process::id())));
    let pkg = dir.join("glirel");
    std::fs::create_dir_all(&pkg).unwrap();
    let weights = std::fs::read(bundle().join("weights/model.safetensors")).unwrap();
    let spm_bytes = spm();
    let cfg = cpu().config().clone();
    let source = ("turboembed/tiny-glirel", "f040d8d433e742f26023553192e8a29aa066358a", "Apache-2.0");
    turbo_bundle::deberta::write_package(cfg.clone(), &weights, "", source, &pkg.join("encoder")).unwrap();
    turbo_bundle::deberta::write_core_bundle(&cfg, &weights, &spm_bytes, source, &pkg).unwrap();
    let heads =
        std::fs::read(format!("{}/tests/fixtures/glirel/reduced.safetensors", env!("CARGO_MANIFEST_DIR"))).unwrap();
    std::fs::write(pkg.join("heads.safetensors"), &heads).unwrap();
    let meta = serde_json::json!({
        "version": 1,
        "cls": 101,
        "sep": 102,
        "rel": 30000,
        "max_words": 512,
        "repository": source.0,
        "revision": source.1,
        "sha256": digest(&heads),
        "license": source.2,
        "heads_sha256": digest(&heads),
        "spm_sha256": digest(&spm_bytes),
    });
    std::fs::write(pkg.join("glirel.json"), serde_json::to_vec(&meta).unwrap()).unwrap();

    let opts = EncoderOptions { device: Device::Cpu, max_seq: 64, cpu_threads: 1, ..Default::default() };
    let model = GlirelRelations::open_package_on(&pkg, &opts).unwrap().with_sessions(3).unwrap();
    assert_eq!(model.model_max_seq(), 128);
    assert_eq!(model.context_limit(), 64);
    assert_eq!(model.max_words(), 512);
    assert_eq!(model.encoder_session_statuses().len(), 3);
    assert!(model.encoder_session_statuses().iter().all(|s| !s.active && !s.poisoned));
    assert_eq!(RelationScorer::execution(&model), model.execution().cloned());
    assert!(RelationScorer::execution(&model).is_some());

    let labels = ["founded", "works for"];
    let first = model.pass(TEXTS[0], &labels).unwrap();
    let second = model.pass(TEXTS[0], &labels).unwrap();
    assert_eq!(first.lstm(), second.lstm());
}
