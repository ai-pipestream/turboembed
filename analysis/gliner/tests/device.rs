//! GLiNER through the backend table against the CPU encoder (#883): the
//! tiny DeBERTa-v2 bundle of testdata/tiny-deberta-bundle as the encoder,
//! with the heads of tests/fixtures and a small SentencePiece model, on the
//! device TURBO_TEST_DEVICE names (`cpu`, `levelzero`, `cuda`, `metal`; the CPU when
//! it is not set) at the precision TURBO_TEST_PRECISION names (model, or
//! exact). Every logit within 1e-4 of the CPU encoder's and within 1e-3 of
//! the largest logit of its input, the decoded
//! entities the same. With TURBO_TEST_REQUIRE_CUDA,
//! TURBO_TEST_REQUIRE_LEVELZERO or TURBO_TEST_REQUIRE_METAL set, the test fails unless it runs there.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use turbo::deberta::{
    Config as EncoderConfig, Encoder,
    package::{PackageManifest, digest},
};
use turbo_analysis::{Annotator, Document, Key, ModelRef, Span, Spans, View, ViewId};
use turbo_analysis_embed::{Device, EncoderOptions, Precision};
use turbo_analysis_layers::Tokens;
use turbo_gliner::{Config, Decode, ExtractionSchema, GlinerAnnotator, Model, decode, package::Manifest};
use turbo_scratch::Scratch;

/// The largest logit difference from the CPU encoder: the F32 device bound,
/// and at most this fraction of the largest logit of the same input.
const BOUND: f32 = 1e-4;
const RELATIVE: f32 = 1e-3;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn bundle() -> PathBuf {
    root().join("testdata/tiny-deberta-bundle")
}

/// The backend a TURBO_TEST_REQUIRE_* variable requires, if any.
fn required() -> Option<&'static str> {
    turbo_pins::device_required(&["cuda", "levelzero", "metal"])
}

fn options() -> EncoderOptions {
    let named = std::env::var("TURBO_TEST_DEVICE").ok();
    let req = required();
    turbo_pins::check_test_device(named.as_deref(), req).unwrap_or_else(|e| panic!("{e}"));
    let device = match named.as_deref() {
        None | Some("cpu") => Device::Cpu,
        Some(d) => Device::Backend(d.to_owned()),
    };
    let precision = match std::env::var("TURBO_TEST_PRECISION").as_deref() {
        Err(_) | Ok("model") => Precision::Model,
        Ok("exact") => Precision::Exact,
        Ok(p) => panic!("TURBO_TEST_PRECISION={p}: model or exact"),
    };
    EncoderOptions { device, precision, ..EncoderOptions::default() }
}

fn expected_lstm_device(backend: &str) -> turbo::device::Device {
    match backend {
        "cuda" => turbo::device::Device::Cuda(0),
        "levelzero" => turbo::device::Device::LevelZero(0),
        "metal" => turbo::device::Device::Metal(0),
        _ => turbo::device::Device::Cpu,
    }
}

/// The heads fixture's configuration, over the tiny encoder of width 32,
/// its marker ids past the SentencePiece model's pieces and inside the
/// encoder's vocabulary.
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

fn heads() -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/heads.safetensors")).unwrap()
}

fn spm() -> Vec<u8> {
    std::fs::read(root().join("testdata/sentencepiece/unigram-identity.model")).unwrap()
}

fn identity() -> ModelRef {
    ModelRef { id: "turboembed/tiny-deberta".into(), revision: "1".into(), sha256: String::new() }
}

/// The CPU encoder on the bundle's own weights, its longest sequence the
/// bundle's 128.
fn cpu_model() -> Model {
    let ec = EncoderConfig {
        hidden: 32,
        intermediate: 64,
        heads: 4,
        layers: 2,
        vocabulary: 30522,
        max_sequence: 128,
        position_buckets: 8,
        max_relative_positions: 512,
        layer_norm_eps: 1e-7,
    };
    let bytes = std::fs::read(bundle().join("weights/model.safetensors")).unwrap();
    let encoder = Encoder::from_safetensors(ec, &bytes).unwrap().with_threads(1).unwrap();
    Model::new(encoder, config(), &heads(), &spm(), identity()).unwrap()
}

fn texts() -> Vec<Vec<&'static str>> {
    let long: Vec<&str> = "the quick brown fox jumps over the lazy dog while seven wizards quietly judge \
                           every boxing match on the long road to the city of light and back again"
        .split(' ')
        .cycle()
        .take(90)
        .collect();
    vec![
        vec!["Alice", "visited", "Paris", "in", "May", "."],
        vec!["Zoë"],
        "Apple and Microsoft announced a joint venture in Seattle on Tuesday".split(' ').collect(),
        long,
    ]
}

#[test]
fn the_backend_table_scores_as_the_cpu_encoder() {
    let o = options();
    if let Some(b) = required() {
        assert!(!matches!(o.device, Device::Cpu), "{b} is required but TURBO_TEST_DEVICE names no device");
    }
    let device = Model::open_on(&bundle(), &o, config(), &heads(), &spm(), identity()).unwrap();
    let execution = device.execution().expect("the backend table").clone();
    if let Some(b) = required() {
        assert_eq!(execution.backend, b, "the session runs on the backend required");
    }
    let cpu = cpu_model();
    assert_eq!(cpu.lstm_device(), turbo::device::Device::Cpu);
    assert_eq!(device.lstm_device(), expected_lstm_device(&execution.backend));
    assert_eq!(device.lstm_precision(), turbo::device::Precision::Model);
    let schemas = [
        ExtractionSchema::new(vec!["person".into(), "location".into(), "date".into()], 0.0, Decode::Flat).unwrap(),
        ExtractionSchema::new(vec!["organization".into(), "city".into()], 0.4, Decode::Nested).unwrap(),
    ];
    let (mut worst, mut largest, mut row_worst) = (0f32, 0f32, 0f32);
    for words in texts() {
        for schema in &schemas {
            // A long text cut to the most words that fit the encoder's
            // longest sequence, so a row runs near it.
            let n = (1..=words.len()).rev().find(|&n| cpu.pack(&words[..n], schema).is_ok()).unwrap();
            let words = &words[..n];
            let p = cpu.pack(words, schema).unwrap();
            assert_eq!(device.pack(words, schema).unwrap().ids, p.ids, "packed ids");
            // The rows the heads read, compared directly.
            let (x, y) = (cpu.states(&p, schema).unwrap(), device.states(&p, schema).unwrap());
            assert_eq!(x.len(), y.len());
            let d = x.iter().zip(&y).map(|(u, v)| (u - v).abs()).fold(0f32, f32::max);
            assert!(d < BOUND, "{words:?}: encoder rows differ by {d:e}");
            row_worst = row_worst.max(d);
            let (want, got) = (cpu.score_packed(&p, schema).unwrap(), device.score_packed(&p, schema).unwrap());
            assert_eq!(want.len(), got.len());
            // The heads fixture's logits are small, so each difference is
            // held to the set's scale too.
            let scale = want.iter().map(|c| c.logit.abs()).fold(0f32, f32::max);
            for (a, b) in want.iter().zip(&got) {
                assert_eq!((a.start, a.end, a.label), (b.start, b.end, b.label));
                let d = (a.logit - b.logit).abs();
                assert!(
                    d < BOUND && d <= RELATIVE * scale,
                    "{words:?}: span {}..{} label {}: {} vs {}",
                    a.start,
                    a.end,
                    a.label,
                    a.logit,
                    b.logit
                );
                worst = worst.max(d);
                largest = largest.max(a.logit.abs());
            }
            let (want, got) = (decode(want, schema), decode(got, schema));
            let spans = |c: &[turbo_gliner::Candidate]| c.iter().map(|c| (c.start, c.end, c.label)).collect::<Vec<_>>();
            assert_eq!(spans(&want), spans(&got), "{words:?}: decoded entities");
        }
    }
    println!(
        "gliner on {} {} ({}): encoder rows: largest difference {row_worst:e}; largest logit difference from the \
         cpu encoder {worst:e}, of logits up to {largest:e}",
        execution.backend, execution.device, execution.precision
    );
}

/// A bundle of another family is refused by name.
#[test]
fn a_bert_bundle_is_not_a_gliner_encoder() {
    let e = Model::open_on(
        &root().join("testdata/tiny-bert-bundle"),
        &EncoderOptions::default(),
        config(),
        &heads(),
        &spm(),
        identity(),
    )
    .err()
    .unwrap();
    assert!(e.contains("not FAMILY_DEBERTA_V2"), "{e}");
}

fn write_fixture_package(pkg: &Path) -> (PackageManifest, Manifest) {
    std::fs::create_dir_all(pkg.join("encoder")).unwrap();
    let enc_weights = std::fs::read(bundle().join("weights/model.safetensors")).unwrap();
    let heads_bytes = heads();
    let spm_bytes = spm();
    let enc_manifest = PackageManifest {
        version: 1,
        config: EncoderConfig {
            hidden: 32,
            intermediate: 64,
            heads: 4,
            layers: 2,
            vocabulary: 30522,
            max_sequence: 128,
            position_buckets: 8,
            max_relative_positions: 512,
            layer_norm_eps: 1e-7,
        },
        source_repository: "turboembed/tiny-deberta".into(),
        source_revision: "0000000000000000000000000000000000000001".into(),
        source_license: "Apache-2.0".into(),
        weights_sha256: digest(&enc_weights),
    };
    let enc_meta = serde_json::to_vec_pretty(&enc_manifest).unwrap();
    std::fs::write(pkg.join("encoder/deberta.json"), &enc_meta).unwrap();
    std::fs::write(pkg.join("encoder/weights.safetensors"), &enc_weights).unwrap();
    std::fs::write(pkg.join("heads.safetensors"), &heads_bytes).unwrap();
    std::fs::write(pkg.join("spm.model"), &spm_bytes).unwrap();
    let manifest = Manifest {
        version: 1,
        config: config(),
        encoder_sha256: digest(&enc_meta),
        heads_sha256: digest(&heads_bytes),
        tokenizer_sha256: digest(&spm_bytes),
    };
    std::fs::write(pkg.join("gliner.json"), serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    (enc_manifest, manifest)
}

#[test]
fn manifest_open_on_identity_tracks_the_encoder_bundle_manifest() {
    let scratch =
        Scratch::at(std::env::temp_dir().join(format!("turbo-gliner-bundle-identity-{}", std::process::id())));
    let pkg = scratch.join("package");
    let encoder = scratch.join("bundle");
    write_fixture_package(&pkg);
    let mut manifest = turbo::bundle::Bundle::open(&bundle()).unwrap().manifest;
    for file in &manifest.files {
        let dest = encoder.join(&file.path);
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
        std::fs::copy(bundle().join(&file.path), dest).unwrap();
    }

    // The same encoder files and GLiNER package, at the same paths. Only
    // the bundle's declared batch limit changes between the two loads.
    let options = EncoderOptions { device: Device::Cpu, cpu_threads: 1, ..Default::default() };
    let mut open = |max_batch| {
        manifest.embed.as_mut().unwrap().max_batch = max_batch;
        std::fs::write(encoder.join("manifest.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
        let model = Manifest::open_on(&pkg, &encoder, &options).unwrap();
        model.identity().clone()
    };
    let original = open(8);
    let smaller_batch = open(4);
    assert_eq!(original.id, smaller_batch.id);
    assert_eq!(original.revision, smaller_batch.revision);
    assert_ne!(original.sha256, smaller_batch.sha256);
    assert_eq!(open(8), original);
}

#[test]
fn package_load_refuses_swapped_encoder_roles() {
    let pkg = Scratch::at(std::env::temp_dir().join(format!("turbo-gliner-role-binding-{}", std::process::id())));
    let (native, _) = write_fixture_package(&pkg);
    let weights = std::fs::read(pkg.join("encoder/weights.safetensors")).unwrap();
    let source = (&*native.source_repository, &*native.source_revision, &*native.source_license);
    turbo_bundle::deberta::write_core_bundle(&native.config, &weights, &spm(), source, &pkg).unwrap();
    let options = EncoderOptions { device: Device::Cpu, ..Default::default() };
    Manifest::open_package_on(&pkg, &options).unwrap();

    let core = pkg.join(turbo::deberta::package::CORE_BUNDLE_SUBDIR);
    let path = core.join("manifest.json");
    let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let names = manifest["artifacts"][0]["tensor_names"].as_object_mut().unwrap();
    let query = names["q_weight"].clone();
    let key = names.insert("k_weight".into(), query).unwrap();
    names.insert("q_weight".into(), key);
    std::fs::write(path, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    turbo::deberta::package::write_package_seal(&pkg).unwrap();

    let err = Manifest::open_package_on(&pkg, &options).err().expect("swapped roles must fail");
    assert_eq!(err.code, turbo::status::BUNDLE_INVALID);
    assert!(err.message.contains("q_weight") || err.message.contains("k_weight"), "{err}");
}

/// Builds a checked GLiNER package directory from in-tree fixtures matching
/// `testdata/tiny-deberta-bundle` and verifies `Manifest::open_on` runs both
/// the DeBERTa-v2 encoder and the recurrent BiLSTM on the session's device.
#[test]
fn manifest_open_on_runs_encoder_and_recurrent_bilstm_on_device() {
    let o = options();
    let pkg = Scratch::at(std::env::temp_dir().join(format!("turbo-gliner-pkg-{}", std::process::id())));
    let (enc_manifest, manifest) = write_fixture_package(&pkg);
    let cpu = Manifest::load(&pkg).unwrap();
    let dev = Manifest::open_on(&pkg, &bundle(), &o).unwrap();
    let exec = dev.execution().expect("backend table execution").clone();
    if let Some(b) = required() {
        assert_eq!(exec.backend, b);
    }
    assert_eq!(cpu.lstm_device(), turbo::device::Device::Cpu);
    assert_eq!(dev.lstm_device(), expected_lstm_device(&exec.backend));

    let schema =
        ExtractionSchema::new(vec!["person".into(), "location".into(), "date".into()], 0.0, Decode::Flat).unwrap();
    let sample = "Alice visited Paris in May .";
    let doc = Document::new(sample);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let mut tok_spans = Spans::new(ViewId::SOURCE);
    let mut start = 0u32;
    for w in sample.split(' ') {
        tok_spans.push(Span::new(start, start + w.len() as u32));
        start += w.len() as u32 + 1;
    }
    let toks = Tokens { spans: tok_spans, sentence: None };

    let ann_cpu = GlinerAnnotator::new(Arc::new(cpu), schema.clone());
    let ann_dev = GlinerAnnotator::new(Arc::new(dev), schema);
    let (ent_c, dec_c) = ann_cpu.annotate((view, &toks, None)).unwrap();
    let (ent_d, dec_d) = ann_dev.annotate((view, &toks, None)).unwrap();
    assert_eq!((ent_c.tokens, ent_c.kind), (ent_d.tokens, ent_d.kind));
    assert_eq!(dec_c.logits.len(), dec_d.logits.len());
    for (lc, ld) in dec_c.logits.iter().zip(&dec_d.logits) {
        assert!((lc - ld).abs() < BOUND, "logit {lc} vs {ld}");
    }

    // Keep both files' tensors identical while changing the declared native digest.
    let mut enc_manifest = enc_manifest;
    enc_manifest.weights_sha256 = "0".repeat(64);
    let enc_meta = serde_json::to_vec_pretty(&enc_manifest).unwrap();
    std::fs::write(pkg.join("encoder/deberta.json"), &enc_meta).unwrap();
    let manifest = Manifest { encoder_sha256: digest(&enc_meta), ..manifest };
    std::fs::write(pkg.join("gliner.json"), serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();

    let native_err = Manifest::load(&pkg).err().expect("native loader must check the weights digest");
    assert!(native_err.contains("deberta weights SHA-256 mismatch"), "{native_err}");
    let external_err =
        Manifest::open_on(&pkg, &bundle(), &o).err().expect("external loader must check the native weights digest");
    assert!(external_err.contains("deberta weights SHA-256 mismatch"), "{external_err}");
}

fn flip_one_tensor_and_reseal(core_bundle: &Path, tensor_name: &str) {
    let weights_path = core_bundle.join("weights/model.safetensors");
    let raw = std::fs::read(&weights_path).unwrap();
    let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let hdr: serde_json::Value = serde_json::from_slice(&raw[8..8 + n]).unwrap();
    let off = hdr[tensor_name]["data_offsets"][0].as_u64().unwrap() as usize + 8 + n;
    let mut tampered = raw;
    tampered[off + 3] ^= 0x01;
    // A new file: the native weights the bundle may share stay as they were.
    std::fs::remove_file(&weights_path).unwrap();
    std::fs::write(&weights_path, tampered).unwrap();
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(core_bundle.join("manifest.json")).unwrap()).unwrap();
    manifest.as_object_mut().unwrap().remove("files");
    turbo_bundle::seal::seal_manifest(manifest, core_bundle).unwrap();
}

/// Builds a self-contained GLiNER package carrying `encoder-bundle/` and
/// `encoder-seal.json`, verifies single-path `Manifest::open_package_on` across
/// CPU (byte-identical to `Manifest::load`) and the configured device, and
/// checks 1-tensor weight tamper refusal and missing-backend `UNSUPPORTED_OPTION`.
#[test]
fn manifest_open_package_on_loads_from_single_path_and_refuses_tamper_or_missing_backend() {
    let o = options();
    let pkg = Scratch::at(std::env::temp_dir().join(format!("turbo-gliner-core-pkg-{}", std::process::id())));
    std::fs::create_dir_all(pkg.join("encoder")).unwrap();
    let enc_weights = std::fs::read(bundle().join("weights/model.safetensors")).unwrap();
    let heads_bytes = heads();
    let spm_bytes = spm();
    let enc_cfg = EncoderConfig {
        hidden: 32,
        intermediate: 64,
        heads: 4,
        layers: 2,
        vocabulary: 30522,
        max_sequence: 128,
        position_buckets: 8,
        max_relative_positions: 512,
        layer_norm_eps: 1e-7,
    };
    let source = ("turboembed/tiny-deberta", "0000000000000000000000000000000000000001", "Apache-2.0");
    let enc_manifest = PackageManifest {
        version: 1,
        config: enc_cfg.clone(),
        source_repository: source.0.into(),
        source_revision: source.1.into(),
        source_license: source.2.into(),
        weights_sha256: digest(&enc_weights),
    };
    let enc_meta = serde_json::to_vec_pretty(&enc_manifest).unwrap();
    std::fs::write(pkg.join("encoder/deberta.json"), &enc_meta).unwrap();
    std::fs::write(pkg.join("encoder/weights.safetensors"), &enc_weights).unwrap();
    std::fs::write(pkg.join("heads.safetensors"), &heads_bytes).unwrap();
    std::fs::write(pkg.join("spm.model"), &spm_bytes).unwrap();
    let manifest = Manifest {
        version: 1,
        config: config(),
        encoder_sha256: digest(&enc_meta),
        heads_sha256: digest(&heads_bytes),
        tokenizer_sha256: digest(&spm_bytes),
    };
    std::fs::write(pkg.join("gliner.json"), serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    turbo_bundle::deberta::write_core_bundle(&enc_cfg, &enc_weights, &spm_bytes, source, &pkg).unwrap();

    let seal_path = pkg.join(turbo::deberta::package::ENCODER_SEAL_FILE);
    let seal_bytes = std::fs::read(&seal_path).unwrap();
    std::fs::remove_file(&seal_path).unwrap();
    let result = Manifest::open_package_on(&pkg, &EncoderOptions::default());
    std::fs::write(&seal_path, seal_bytes).unwrap();
    assert_eq!(result.err().expect("missing seal must fail").code, turbo::status::BUNDLE_NOT_FOUND);

    // CPU single-path load is byte-identical to Manifest::load.
    let cpu_ref = Manifest::load(&pkg).unwrap();
    let cpu_pkg = Manifest::open_package_on(&pkg, &EncoderOptions::default()).unwrap();
    assert_eq!(cpu_pkg.execution().unwrap().backend, "cpu");
    let schema =
        ExtractionSchema::new(vec!["person".into(), "location".into(), "date".into()], 0.0, Decode::Flat).unwrap();
    let words = ["Alice", "visited", "Paris", "in", "May", "."];
    let p = cpu_ref.pack(&words, &schema).unwrap();
    assert_eq!(cpu_pkg.states(&p, &schema).unwrap(), cpu_ref.states(&p, &schema).unwrap());
    assert_eq!(cpu_pkg.score_packed(&p, &schema).unwrap(), cpu_ref.score_packed(&p, &schema).unwrap());

    // Device single-path load works on TURBO_TEST_DEVICE.
    let dev = Manifest::open_package_on(&pkg, &o).unwrap();
    let exec = dev.execution().expect("backend table execution");
    if let Some(b) = required() {
        assert_eq!(exec.backend, b);
    }

    let core_dir = pkg.join(turbo::deberta::package::CORE_BUNDLE_SUBDIR);
    let core_manifest = core_dir.join("manifest.json");
    let original_manifest = std::fs::read(&core_manifest).unwrap();
    let mut mismatched: serde_json::Value = serde_json::from_slice(&original_manifest).unwrap();
    mismatched["architecture"]["layer_norm_eps"] = serde_json::json!(0.01);
    std::fs::write(&core_manifest, serde_json::to_vec(&mismatched).unwrap()).unwrap();
    turbo::deberta::package::write_package_seal(&pkg).unwrap();
    let result = Manifest::open_package_on(&pkg, &EncoderOptions::default());
    std::fs::write(&core_manifest, original_manifest).unwrap();
    turbo::deberta::package::write_package_seal(&pkg).unwrap();
    let err = result.err().expect("different epsilon must fail even with identical weights");
    assert_eq!(err.code, turbo::status::BUNDLE_INVALID);
    assert!(err.message.contains("architecture"), "{err}");

    // Remove "cpu" from core bundle artifact backends, re-seal, and verify UNSUPPORTED_OPTION names "cpu".
    let core_dir = pkg.join(turbo::deberta::package::CORE_BUNDLE_SUBDIR);
    let mut core_m: serde_json::Value =
        serde_json::from_slice(&std::fs::read(core_dir.join("manifest.json")).unwrap()).unwrap();
    core_m["artifacts"][0]["backends"] = serde_json::json!(["cuda"]);
    core_m.as_object_mut().unwrap().remove("files");
    turbo_bundle::seal::seal_manifest(core_m, &core_dir).unwrap();
    turbo::deberta::package::write_package_seal(&pkg).unwrap();
    let missing = Manifest::open_package_on(&pkg, &EncoderOptions::default()).err().unwrap();
    assert_eq!(missing.code, turbo::status::UNSUPPORTED_OPTION, "{missing:?}");
    assert!(missing.message.contains("cpu"), "{missing:?}");

    // Flip 1 tensor in encoder-bundle and re-seal: refused tensor-for-tensor.
    flip_one_tensor_and_reseal(&core_dir, "encoder.layer.0.output.dense.bias");
    turbo::deberta::package::write_package_seal(&pkg).unwrap();
    let tampered = Manifest::open_package_on(&pkg, &o).err().unwrap();
    assert_eq!(tampered.code, turbo::status::BUNDLE_INVALID, "{tampered:?}");
    assert!(tampered.message.contains("encoder.layer.0.output.dense.bias"), "{tampered:?}");
}

/// Windows of several lengths as the rows of one run (#2915), on the
/// device TURBO_TEST_DEVICE names, against the same windows one a run:
/// every logit within the device bound. Two sessions each, so the second
/// is made on the device too. The annotator's cut of a document into runs
/// is held on the CPU (device_tests.rs).
///
/// The heads fixture's logits are small and every candidate is over the
/// threshold of 0, so which of two overlapping candidates the decode keeps
/// can turn on a difference far under the bound. The entities are
/// therefore held to what the logits allow: the run's entities are a
/// decode of the single windows' logits in which every candidate left out
/// lost to a kept one that overlaps it and scored no lower, within twice
/// the window's largest difference. Where no two overlapping candidates
/// are that close, that is the same entities exactly.
#[test]
fn a_run_of_windows_scores_as_one_window_a_run() {
    let o = options();
    let open = |max_batch| {
        let o = EncoderOptions { max_batch, ..o.clone() };
        Model::open_on(&bundle(), &o, config(), &heads(), &spm(), identity()).unwrap().with_sessions(2).unwrap()
    };
    let (alone, together) = (open(0), open(4));
    if let Some(b) = required() {
        assert_eq!(together.execution().expect("the backend table").backend, b);
    }
    assert_eq!((alone.batch_limit(), together.batch_limit()), (1, 4));
    assert_eq!(together.encoder_session_statuses().len(), 2);

    let schema =
        ExtractionSchema::new(vec!["person".into(), "location".into(), "date".into()], 0.0, Decode::Flat).unwrap();
    let text = "Alice visited Paris in May and Bob met Carol near Lake Geneva before the long winter .".repeat(40);
    let words: Vec<&str> = text.split_whitespace().collect();
    // The most words that fit the encoder's longest sequence, then windows
    // from that length down to a few words, so the rows of a run differ in
    // length and the last run is a part of one.
    let most = (1..=words.len()).rev().find(|&n| alone.pack(&words[..n], &schema).is_ok()).unwrap();
    let cuts = [
        (0, most),
        (5, most * 3 / 4),
        (11, most / 2),
        (3, most),
        (7, 9),
        (2, most - 1),
        (13, most / 3),
        (1, 4),
        (9, most),
        (4, most * 2 / 3),
    ];
    // A cut that starts later may hold fewer words in the same sequence.
    let pack = |&(at, n): &(usize, usize)| {
        (1..=n).rev().find_map(|n| alone.pack(&words[at..at + n], &schema).ok()).expect("a window that packs")
    };
    let packed: Vec<_> = cuts.iter().map(pack).collect();
    let lengths: std::collections::BTreeSet<_> = packed.iter().map(|p| p.ids.len()).collect();
    assert!(lengths.len() > 4, "windows of several lengths: {lengths:?}");
    assert!(packed.len() > 8 && packed.len() % 4 > 1, "{} windows: full runs and a part of one", packed.len());

    let single: Vec<_> = packed.iter().map(|p| alone.score_packed(p, &schema).unwrap()).collect();
    let run = together.score_batch(&packed.iter().collect::<Vec<_>>(), &schema).unwrap();
    assert_eq!(single.len(), run.len());
    // The logits first, so a failure of the entities below is read beside
    // the difference measured.
    let mut worst = Vec::with_capacity(single.len());
    for (w, (a, b)) in single.iter().zip(&run).enumerate() {
        assert_eq!(a.len(), b.len(), "window {w}");
        let scale = a.iter().map(|c| f64::from(c.logit.abs())).fold(0.0, f64::max);
        // In f64, where the difference of two f32 logits is exact.
        let mut d = 0f64;
        for (a, b) in a.iter().zip(b) {
            assert_eq!((a.start, a.end, a.label), (b.start, b.end, b.label), "window {w}");
            d = d.max((f64::from(a.logit) - f64::from(b.logit)).abs());
        }
        assert!(
            d < f64::from(BOUND) && d <= f64::from(RELATIVE) * scale,
            "window {w}: logits differ by {d:e}, of logits up to {scale:e}"
        );
        worst.push(d);
    }
    let largest = worst.iter().copied().fold(0.0, f64::max);
    println!("gliner windows, four a run against one a run: largest logit difference {largest:e}");

    let mut same = 0;
    for (w, ((a, b), &d)) in single.iter().zip(&run).zip(&worst).enumerate() {
        let id = |c: &turbo_gliner::Candidate| (c.start, c.end, c.label);
        let (alone, kept) = (decode(a.clone(), &schema), decode(b.clone(), &schema));
        assert!(kept.len() > 1, "window {w}: entities to compare");
        let kept: Vec<_> = kept.iter().map(id).collect();
        if alone.iter().map(id).collect::<Vec<_>>() == kept {
            same += 1;
            continue;
        }
        // The single window's logit of each entity the run kept.
        let logit = |k: &(usize, usize, usize)| f64::from(a.iter().find(|c| id(c) == *k).unwrap().logit);
        let kept: Vec<_> = kept.iter().map(|k| (*k, logit(k))).collect();
        for c in a.iter().filter(|c| !kept.iter().any(|(k, _)| *k == id(c))) {
            let floor = f64::from(c.logit) - 2.0 * d;
            let lost = kept.iter().any(|&((start, end, _), l)| c.start < end && start < c.end && l >= floor);
            let within = 2.0 * d;
            assert!(lost, "window {w}: {c:?} is left out of the run's entities, no entity over it within {within:e}");
        }
    }
    println!(
        "gliner windows: the same entities in {same} of {} windows; in the others each candidate left out lost to \
         an entity over it within twice the window's logit difference",
        single.len()
    );
}
