//! GLiNER package integrity, single-path `Manifest::open_package_on`,
//! BiLSTM device execution, and tamper/missing-backend refusals.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use turbo::deberta::{
    Config as EncoderConfig,
    package::{PackageManifest, digest},
};
use turbo_analysis::{Annotator, Document, Key, Span, Spans, View, ViewId};
use turbo_analysis_embed::{Device, EncoderOptions, Precision};
use turbo_analysis_layers::Tokens;
use turbo_gliner::{Config, Decode, ExtractionSchema, GlinerAnnotator, package::Manifest};
use turbo_scratch::Scratch;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn bundle() -> PathBuf {
    root().join("testdata/tiny-deberta-bundle")
}

fn required() -> Option<&'static str> {
    turbo_pins::device_required(&["cuda", "levelzero", "metal", "hailo"])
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
        Ok("fastest") => Precision::Fastest,
        Ok(p) => panic!("TURBO_TEST_PRECISION={p}: model, exact, or fastest"),
    };
    EncoderOptions { device, precision, ..EncoderOptions::default() }
}

/// The largest logit difference from the CPU encoder: the F32 device bound
/// at MODEL/EXACT, and at FASTEST the F16 bound the core's DeBERTa-v2
/// FASTEST tests hold (cuda_deberta_fastest.rs).
fn logit_bound(p: Precision) -> f32 {
    if p == Precision::Fastest { 1.5e-2 } else { 1e-4 }
}

fn expected_lstm_device(backend: &str) -> turbo::device::Device {
    match backend {
        "cuda" => turbo::device::Device::Cuda(0),
        "levelzero" => turbo::device::Device::LevelZero(0),
        "metal" => turbo::device::Device::Metal(0),
        _ => turbo::device::Device::Cpu,
    }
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

fn heads() -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/heads.safetensors")).unwrap()
}

fn spm() -> Vec<u8> {
    std::fs::read(root().join("testdata/sentencepiece/unigram-identity.model")).unwrap()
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

#[test]
fn manifest_open_on_runs_encoder_and_recurrent_bilstm_on_device() {
    let o = options();
    let bound = logit_bound(o.precision);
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
        assert!((lc - ld).abs() < bound, "logit {lc} vs {ld}");
    }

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

/// On a Hailo (TURBO_TEST_DEVICE=hailo:0): a package without a HEF, and one
/// whose HEFs are for other chips, are refused and run nowhere else. Each
/// refusal says what every artifact lacks.
#[test]
#[ignore = "needs a Hailo; see docs/hailo.md"]
fn a_package_without_a_hef_for_the_chip_is_refused() {
    let o = options();
    let pkg = Scratch::at(std::env::temp_dir().join(format!("turbo-gliner-no-hef-{}", std::process::id())));
    let (native, _) = write_fixture_package(&pkg);
    let weights = std::fs::read(pkg.join("encoder/weights.safetensors")).unwrap();
    let source = (&*native.source_repository, &*native.source_revision, &*native.source_license);
    turbo_bundle::deberta::write_core_bundle(&native.config, &weights, &spm(), source, &pkg).unwrap();
    let refused = || {
        let e = Manifest::open_package_on(&pkg, &o).err().expect("a package with no HEF for this chip");
        assert_eq!(e.code, turbo::status::BUNDLE_NO_ARTIFACT, "{e:?}");
        println!("{}", e.message);
        e.message
    };
    let none = refused();
    assert!(none.contains("has no hailo"), "{none}");
    let chip = none.split_once("the hailo backend on ").and_then(|(_, m)| m.split_once(" loads")).unwrap().0;

    let core = pkg.join(turbo::deberta::package::CORE_BUNDLE_SUBDIR);
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(core.join("manifest.json")).unwrap()).unwrap();
    manifest.as_object_mut().unwrap().remove("files");
    std::fs::create_dir(core.join("hailo")).unwrap();
    let others: Vec<_> = ["hailo8", "hailo8l", "hailo10h"].into_iter().filter(|&t| t != chip).collect();
    assert_eq!(others.len(), 2, "{chip}");
    let weights = manifest["artifacts"][0]["name"].clone();
    for target in &others {
        let file = format!("hailo/{target}.hef");
        std::fs::write(core.join(&file), target).unwrap();
        manifest["artifacts"].as_array_mut().unwrap().push(serde_json::json!({
            "name": format!("hef-{target}"), "format": "FORMAT_HEF", "files": [file], "backends": ["hailo"],
            "target": target, "fixed_seq": 32, "fixed_batch": 1, "compute_dtype": "DTYPE_I8",
            "graph_input": "INPUT_EMBEDDINGS", "graph_output": "OUTPUT_HIDDEN_STATES", "host_weights": weights,
        }));
    }
    turbo_bundle::seal::seal_manifest(manifest, &core).unwrap();
    turbo::deberta::package::write_package_seal(&pkg).unwrap();
    let wrong = refused();
    for target in others {
        assert!(wrong.contains(&format!("hef-{target}: target {target} is not this device's {chip}")), "{wrong}");
    }
}

fn flip_one_tensor_and_reseal(core_bundle: &Path, tensor_name: &str) {
    let weights_path = core_bundle.join("weights/model.safetensors");
    let raw = std::fs::read(&weights_path).unwrap();
    let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let hdr: serde_json::Value = serde_json::from_slice(&raw[8..8 + n]).unwrap();
    let off = hdr[tensor_name]["data_offsets"][0].as_u64().unwrap() as usize + 8 + n;
    let mut tampered = raw;
    tampered[off + 3] ^= 0x01;
    std::fs::remove_file(&weights_path).unwrap();
    std::fs::write(&weights_path, tampered).unwrap();
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(core_bundle.join("manifest.json")).unwrap()).unwrap();
    manifest.as_object_mut().unwrap().remove("files");
    turbo_bundle::seal::seal_manifest(manifest, core_bundle).unwrap();
}

#[test]
fn manifest_open_package_on_loads_from_single_path_and_refuses_tamper_or_missing_backend() {
    let o = options();
    let pkg = Scratch::at(std::env::temp_dir().join(format!("turbo-gliner-core-pkg-{}", std::process::id())));
    let (enc_manifest, _) = write_fixture_package(&pkg);
    let enc_weights = std::fs::read(pkg.join("encoder/weights.safetensors")).unwrap();
    let spm_bytes = spm();
    let source = (&*enc_manifest.source_repository, &*enc_manifest.source_revision, &*enc_manifest.source_license);
    turbo_bundle::deberta::write_core_bundle(&enc_manifest.config, &enc_weights, &spm_bytes, source, &pkg).unwrap();

    let seal_path = pkg.join(turbo::deberta::package::ENCODER_SEAL_FILE);
    let seal_bytes = std::fs::read(&seal_path).unwrap();
    std::fs::remove_file(&seal_path).unwrap();
    let result = Manifest::open_package_on(&pkg, &EncoderOptions::default());
    std::fs::write(&seal_path, seal_bytes).unwrap();
    assert_eq!(result.err().expect("missing seal must fail").code, turbo::status::BUNDLE_NOT_FOUND);

    let cpu_ref = Manifest::load(&pkg).unwrap();
    let cpu_pkg = Manifest::open_package_on(&pkg, &EncoderOptions::default()).unwrap();
    assert_eq!(cpu_pkg.execution().unwrap().backend, "cpu");
    let schema =
        ExtractionSchema::new(vec!["person".into(), "location".into(), "date".into()], 0.0, Decode::Flat).unwrap();
    let words = ["Alice", "visited", "Paris", "in", "May", "."];
    let p = cpu_ref.pack(&words, &schema).unwrap();
    assert_eq!(cpu_pkg.states(&p, &schema).unwrap(), cpu_ref.states(&p, &schema).unwrap());
    assert_eq!(cpu_pkg.score_packed(&p, &schema).unwrap(), cpu_ref.score_packed(&p, &schema).unwrap());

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

    let mut core_m: serde_json::Value =
        serde_json::from_slice(&std::fs::read(core_dir.join("manifest.json")).unwrap()).unwrap();
    core_m["artifacts"][0]["backends"] = serde_json::json!(["cuda"]);
    core_m.as_object_mut().unwrap().remove("files");
    turbo_bundle::seal::seal_manifest(core_m, &core_dir).unwrap();
    turbo::deberta::package::write_package_seal(&pkg).unwrap();
    let missing = Manifest::open_package_on(&pkg, &EncoderOptions::default()).err().unwrap();
    assert_eq!(missing.code, turbo::status::UNSUPPORTED_OPTION, "{missing:?}");
    assert!(missing.message.contains("cpu"), "{missing:?}");

    flip_one_tensor_and_reseal(&core_dir, "encoder.layer.0.output.dense.bias");
    turbo::deberta::package::write_package_seal(&pkg).unwrap();
    let tampered = Manifest::open_package_on(&pkg, &o).err().unwrap();
    assert_eq!(tampered.code, turbo::status::BUNDLE_INVALID, "{tampered:?}");
    assert!(tampered.message.contains("encoder.layer.0.output.dense.bias"), "{tampered:?}");
}
