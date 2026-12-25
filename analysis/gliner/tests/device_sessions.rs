//! Concurrent multi-session GLiNER scoring and head placement verification
//! (`#2924`): four threads scoring simultaneously across `with_sessions(4)`
//! lease independent CUDA head workspaces without serialization or drift.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};

use turbo_analysis::ModelRef;
use turbo_analysis_embed::{Device, EncoderOptions, Precision};
use turbo_gliner::{Config, Decode, ExtractionSchema, Model};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn selected_options() -> (EncoderOptions, Option<String>) {
    let named = std::env::var("TURBO_TEST_DEVICE").ok();
    let req = turbo_pins::device_required(&["cuda", "levelzero", "metal"]);
    turbo_pins::check_test_device(named.as_deref(), req).unwrap_or_else(|e| panic!("{e}"));
    let device = match named.as_deref() {
        None | Some("cpu") => Device::Cpu,
        Some(d) => Device::Backend(d.to_owned()),
    };
    (EncoderOptions { device, precision: Precision::Model, ..EncoderOptions::default() }, named)
}

fn config() -> Config {
    Config {
        hidden: 16,
        projection_factor: 4,
        prompt_factor: 4,
        out_project_mlp: true,
        token_level: false,
        prompt_projection: true,
        max_width: 3,
        entity_token: 30000,
        separator_token: 30001,
        cls_token: 101,
        eos_token: 102,
    }
}

#[test]
fn concurrent_sessions_score_identically_and_report_device_heads() {
    let (opts, named) = selected_options();
    let bundle = root().join("testdata/tiny-deberta-bundle");
    let heads = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/heads.safetensors")).unwrap();
    let spm = std::fs::read(root().join("testdata/sentencepiece/unigram-identity.model")).unwrap();
    let id = ModelRef { id: "turboembed/tiny-deberta".into(), revision: "1".into(), sha256: String::new() };
    let model = Arc::new(Model::open_on(&bundle, &opts, config(), &heads, &spm, id).unwrap().with_sessions(4).unwrap());

    let backend = model.execution().unwrap().backend.as_str();
    match backend {
        "cuda" => {
            assert!(matches!(model.lstm_device(), turbo::device::Device::Cuda(_)));
            assert!(matches!(model.heads_device(), turbo::device::Device::Cuda(_)));
        }
        "levelzero" => {
            assert!(matches!(model.lstm_device(), turbo::device::Device::LevelZero(_)));
            assert!(matches!(model.heads_device(), turbo::device::Device::LevelZero(_)));
        }
        "metal" => {
            assert!(matches!(model.lstm_device(), turbo::device::Device::Metal(_)));
            assert_eq!(model.heads_device(), turbo::device::Device::Cpu);
        }
        _ => {
            assert_eq!(named.as_deref().unwrap_or("cpu"), "cpu");
            assert_eq!(model.lstm_device(), turbo::device::Device::Cpu);
            assert_eq!(model.heads_device(), turbo::device::Device::Cpu);
        }
    }

    let schema = ExtractionSchema::new(vec!["person".into(), "place".into(), "org".into()], 0.5, Decode::Flat).unwrap();
    let words = ["Alice", "visited", "Paris", "with", "Bob", "from", "Acme", "on", "Tuesday"];
    let packed = model.pack(&words, &schema).unwrap();
    let want_all = model.score_packed(&packed, &schema).unwrap();
    let want_pred = model.predict(&words, &schema).unwrap();

    let barrier = Arc::new(Barrier::new(4));
    std::thread::scope(|s| {
        for _ in 0..4 {
            let (m, b, sc, p) = (Arc::clone(&model), Arc::clone(&barrier), &schema, &packed);
            let (wa, wp) = (&want_all, &want_pred);
            s.spawn(move || {
                b.wait();
                for _ in 0..16 {
                    assert_eq!(&m.score_packed(p, sc).unwrap(), wa);
                    assert_eq!(&m.predict(&words, sc).unwrap(), wp);
                }
            });
        }
    });
}
