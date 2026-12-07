use std::fs;
use std::path::{Path, PathBuf};

use turbo::deberta::package::{CORE_BUNDLE_SUBDIR, ENCODER_SEAL_FILE, ENCODER_SUBDIR, verify_core_bundle};
use turbo::manifest::Format;
use turbo_scratch::Scratch;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn synthetic_spm() -> Vec<u8> {
    fn varint(bytes: &[u8], pos: &mut usize) -> usize {
        let mut out = 0;
        for shift in (0..64).step_by(7) {
            let b = bytes[*pos];
            *pos += 1;
            out |= usize::from(b & 127) << shift;
            if b < 128 {
                return out;
            }
        }
        panic!("varint");
    }
    let mut out = Vec::new();
    for (name, kind) in [("<unk>", 2), ("<s>", 3), ("</s>", 3), ("▁", 1)] {
        let mut piece = vec![10, name.len() as u8];
        piece.extend_from_slice(name.as_bytes());
        piece.extend_from_slice(&[24, kind]);
        out.extend_from_slice(&[10, piece.len() as u8]);
        out.extend(piece);
    }
    let bytes = fs::read(root().join("testdata/sentencepiece/t5.model")).unwrap();
    let mut pos = 0;
    while pos < bytes.len() {
        let start = pos;
        let key = varint(&bytes, &mut pos);
        let len = varint(&bytes, &mut pos);
        pos += len;
        if key >> 3 == 3 {
            out.extend_from_slice(&bytes[start..pos]);
            return out;
        }
    }
    panic!("normalizer missing");
}

/// Whether `dir` can hold hard links. A filesystem that refuses them says so
/// with `Unsupported` or `PermissionDenied`; any other error fails the test.
fn hard_links_in(dir: &Path) -> bool {
    let (a, b) = (dir.join("link-probe-a"), dir.join("link-probe-b"));
    fs::write(&a, b"probe").unwrap();
    let made = fs::hard_link(&a, &b);
    let _ = fs::remove_file(&b);
    fs::remove_file(&a).unwrap();
    match made {
        Ok(()) => true,
        Err(e) if matches!(e.kind(), std::io::ErrorKind::Unsupported | std::io::ErrorKind::PermissionDenied) => false,
        Err(e) => panic!("hard link probe in {}: {e}", dir.display()),
    }
}

#[test]
fn gliner2_convert_and_verify_emit_sealed_core_bundle() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-bundle-gliner2-{}", std::process::id())));
    fs::create_dir_all(&dir).unwrap();
    let spm_path = dir.join("spm.model");
    fs::write(&spm_path, synthetic_spm()).unwrap();
    let gc_path = dir.join("gliner2_config.json");
    fs::write(
        &gc_path,
        serde_json::to_vec(&serde_json::json!({
            "counting_layer": "count_lstm_v2",
            "token_pooling": "first",
            "max_width": 8
        }))
        .unwrap(),
    )
    .unwrap();
    let added_path = dir.join("added_tokens.json");
    fs::write(
        &added_path,
        serde_json::to_vec(&serde_json::json!({
            "[SEP_STRUCT]": 12,
            "[SEP_TEXT]": 13,
            "[P]": 14,
            "[R]": 15
        }))
        .unwrap(),
    )
    .unwrap();
    let pkg = dir.join("pkg");
    turbo_bundle::gliner2::convert_files(
        &root().join("core/tests/fixtures/deberta/config.json"),
        &gc_path,
        &root().join("analysis/relation/tests/fixtures/gliner2/reduced.safetensors"),
        &added_path,
        &spm_path,
        ("fixture/gliner2", &"1".repeat(40), "Apache-2.0"),
        &pkg,
    )
    .unwrap();
    assert!(pkg.join(CORE_BUNDLE_SUBDIR).join("manifest.json").is_file());
    assert!(pkg.join(ENCODER_SEAL_FILE).is_file());
    turbo_bundle::gliner2::verify_package(&pkg).unwrap();

    let checkpoint = pkg.join("model.safetensors");
    let original = fs::read(&checkpoint).unwrap();
    fs::copy(pkg.join("encoder/weights.safetensors"), &checkpoint).unwrap();
    let missing_heads = turbo_bundle::gliner2::verify_package(&pkg);
    fs::write(&checkpoint, original).unwrap();
    assert!(missing_heads.unwrap_err().contains("span_rep"));

    let original = fs::read(&checkpoint).unwrap();
    let header_len = u64::from_le_bytes(original[..8].try_into().unwrap()) as usize;
    let mut header: serde_json::Value = serde_json::from_slice(&original[8..8 + header_len]).unwrap();
    let tensor = &mut header["span_rep.span_rep_layer.out_project.0.weight"];
    let shape = tensor["shape"].as_array().unwrap();
    let count = shape.iter().map(|dim| dim.as_u64().unwrap()).product::<u64>();
    tensor["shape"] = serde_json::json!([count]);
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut wrong_shape = (header.len() as u64).to_le_bytes().to_vec();
    wrong_shape.extend(header);
    wrong_shape.extend_from_slice(&original[8 + header_len..]);
    fs::write(&checkpoint, wrong_shape).unwrap();
    let malformed_heads = turbo_bundle::gliner2::verify_package(&pkg);
    fs::write(&checkpoint, original).unwrap();
    assert!(malformed_heads.unwrap_err().contains("span_rep"));

    // Tamper 1 tensor inside encoder-bundle, re-seal manifest.json only, and verify fails.
    let weights_path = pkg.join(CORE_BUNDLE_SUBDIR).join("weights/model.safetensors");
    let mut weights = fs::read(&weights_path).unwrap();
    let last = weights.len() - 1;
    weights[last] ^= 1;
    // A new file: the native weights the bundle shares stay as they were.
    fs::remove_file(&weights_path).unwrap();
    fs::write(&weights_path, weights).unwrap();
    let mut core_m: serde_json::Value =
        serde_json::from_slice(&fs::read(pkg.join(CORE_BUNDLE_SUBDIR).join("manifest.json")).unwrap()).unwrap();
    core_m.as_object_mut().unwrap().remove("files");
    turbo_bundle::seal::seal_manifest(core_m, &pkg.join(CORE_BUNDLE_SUBDIR)).unwrap();
    let err = turbo_bundle::gliner2::verify_package(&pkg).unwrap_err();
    assert!(err.contains("encoder-seal.json") || err.contains("is not the package encoder"), "{err}");
}

const DEBERTA_SOURCE: (&str, &str, &str) =
    ("fixture/deberta", "2222222222222222222222222222222222222222", "Apache-2.0");

fn native_package(tag: &str) -> (Scratch, PathBuf, turbo::deberta::Config, Vec<u8>, Vec<u8>) {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-bundle-{tag}-{}", std::process::id())));
    let pkg = dir.join("pkg");
    fs::create_dir_all(&pkg).unwrap();
    let cfg_json: serde_json::Value =
        serde_json::from_slice(&fs::read(root().join("core/tests/fixtures/deberta/config.json")).unwrap()).unwrap();
    let cfg = turbo_bundle::deberta::from_huggingface(&cfg_json).unwrap();
    let weights = fs::read(root().join("core/tests/fixtures/deberta/weights.safetensors")).unwrap();
    let spm = synthetic_spm();
    let enc_weights = turbo_bundle::deberta::write_package_weights(
        cfg.clone(),
        &weights,
        "",
        DEBERTA_SOURCE,
        &pkg.join(ENCODER_SUBDIR),
    )
    .unwrap();
    (dir, pkg, cfg, enc_weights, spm)
}

#[cfg(unix)]
#[test]
fn core_bundle_copies_weights_from_a_relative_native_symlink() {
    let (_dir, pkg, cfg, weights, spm) = native_package("native-symlink");
    let native = pkg.join(ENCODER_SUBDIR).join("weights.safetensors");
    fs::rename(&native, native.with_file_name("payload.safetensors")).unwrap();
    std::os::unix::fs::symlink("payload.safetensors", &native).unwrap();

    turbo_bundle::deberta::write_core_bundle(&cfg, &weights, &spm, DEBERTA_SOURCE, &pkg).unwrap();
    let bundled = pkg.join(CORE_BUNDLE_SUBDIR).join("weights/model.safetensors");
    assert!(fs::symlink_metadata(&bundled).unwrap().is_file());
    assert_eq!(fs::read(bundled).unwrap(), weights);
    turbo_bundle::deberta::verify_core_package(&pkg).unwrap();
}

#[test]
fn core_bundle_layout_supports_sealed_device_specific_artifacts_and_detects_tamper() {
    let (_dir, pkg, cfg, enc_weights, spm) = native_package("device-slot");
    turbo_bundle::deberta::write_core_bundle(&cfg, &enc_weights, &spm, DEBERTA_SOURCE, &pkg).unwrap();
    let native = pkg.join(ENCODER_SUBDIR).join("weights.safetensors");
    let bundled = pkg.join(CORE_BUNDLE_SUBDIR).join("weights/model.safetensors");
    assert_eq!(fs::read(&native).unwrap(), fs::read(&bundled).unwrap());
    assert_eq!(
        turbo::deberta::package::same_file(&native, &bundled).unwrap(),
        cfg!(unix) && hard_links_in(&pkg),
        "identical bundle weights share the native file where hard links exist"
    );

    // Add a second backend-scoped artifact in a subdirectory inside encoder-bundle/
    // and verify multi-artifact selection, sealing, and tamper detection.
    let core_dir = pkg.join(CORE_BUNDLE_SUBDIR);
    fs::create_dir_all(core_dir.join("cuda")).unwrap();
    fs::copy(core_dir.join("weights/model.safetensors"), core_dir.join("cuda/model.safetensors")).unwrap();
    let mut core_m: serde_json::Value =
        serde_json::from_slice(&fs::read(core_dir.join("manifest.json")).unwrap()).unwrap();
    let mut cuda_art = core_m["artifacts"][0].clone();
    cuda_art["name"] = serde_json::json!("weights-cuda-f32");
    cuda_art["files"] = serde_json::json!(["cuda/model.safetensors"]);
    cuda_art["backends"] = serde_json::json!(["cuda"]);
    core_m["artifacts"][0]["backends"] = serde_json::json!(["cpu"]);
    core_m["artifacts"].as_array_mut().unwrap().push(cuda_art);
    core_m.as_object_mut().unwrap().remove("files");
    turbo_bundle::seal::seal_manifest(core_m, &core_dir).unwrap();
    let mut seal = turbo::deberta::package::write_package_seal(&pkg).unwrap();
    assert_eq!(seal.artifacts.len(), 2);
    assert_eq!(seal.artifacts[0].backends, vec!["cpu"]);
    assert_eq!(seal.artifacts[1].backends, vec!["cuda"]);
    turbo_bundle::deberta::verify_core_package(&pkg).unwrap();

    // Verify EncoderBundleSeal carries structured fields for fixed-shape OpenVINO IR
    // and per-target Hailo HEF artifacts bound to the package encoder digest.
    seal.artifacts.push(turbo::deberta::package::SealedArtifact {
        name: "openvino-f16".into(),
        format: Format::OpenvinoIr,
        backends: vec!["npu".into()],
        target: String::new(),
        fixed_seq: 128,
        fixed_batch: 1,
        sha256: "a".repeat(64),
    });
    seal.artifacts.push(turbo::deberta::package::SealedArtifact {
        name: "hef-hailo10h-s128".into(),
        format: Format::Hef,
        backends: vec!["hailo".into()],
        target: "hailo10h".into(),
        fixed_seq: 128,
        fixed_batch: 1,
        sha256: "b".repeat(64),
    });
    let roundtrip: turbo::deberta::package::EncoderBundleSeal =
        serde_json::from_slice(&serde_json::to_vec(&seal).unwrap()).unwrap();
    assert_eq!(roundtrip, seal);

    // Tamper the secondary artifact and re-seal core manifest without updating encoder-seal.json: refused!
    let mut cuda_bytes = fs::read(core_dir.join("cuda/model.safetensors")).unwrap();
    let last = cuda_bytes.len() - 1;
    cuda_bytes[last] ^= 1;
    fs::write(core_dir.join("cuda/model.safetensors"), cuda_bytes).unwrap();
    let mut core_m: serde_json::Value =
        serde_json::from_slice(&fs::read(core_dir.join("manifest.json")).unwrap()).unwrap();
    core_m.as_object_mut().unwrap().remove("files");
    turbo_bundle::seal::seal_manifest(core_m, &core_dir).unwrap();
    let err =
        verify_core_bundle(&pkg.join(ENCODER_SUBDIR), &core_dir, Some(&pkg.join(ENCODER_SEAL_FILE))).err().unwrap();
    assert!(err.message.contains("encoder-seal.json"), "{err:?}");
}

#[test]
fn gliner2_rejects_oversized_wrapped_config_before_creating_output() {
    use turbo_relation::gliner2::tokenizer::{REPOSITORY, REVISION};

    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-bundle-gliner2-config-{}", std::process::id())));
    fs::create_dir(&dir).unwrap();
    let config = dir.join("config.json");
    let mut bytes = br#"{"counting_layer":"count_lstm_v2","metadata":""#.to_vec();
    bytes.resize(65_536 - 2, b'x');
    bytes.extend_from_slice(br#""}"#);
    fs::write(&config, bytes).unwrap();
    let out = dir.join("package");
    let unused = dir.join("unused");
    let err = turbo_bundle::gliner2::convert_with_policy(
        &root().join("core/tests/fixtures/deberta/config.json"),
        &config,
        &unused,
        &unused,
        &unused,
        (REPOSITORY, REVISION, "Apache-2.0"),
        &out,
        Some(&unused),
    )
    .unwrap_err();
    assert!(err.contains("config.json") && err.contains("65536"), "{err}");
    assert!(!out.exists());
}

/// Converts with only the GLiNER2 config real: every other input is missing,
/// so a refusal of the config must come before anything else is read.
fn convert_config_only(dir: &Path, name: &str, config: &[u8], source: (&str, &str), fast: bool) -> (String, bool) {
    let path = dir.join(format!("{name}.json"));
    fs::write(&path, config).unwrap();
    let out = dir.join(name);
    let unused = dir.join("unused");
    let err = turbo_bundle::gliner2::convert_with_policy(
        &root().join("core/tests/fixtures/deberta/config.json"),
        &path,
        &unused,
        &unused,
        &unused,
        (source.0, source.1, "Apache-2.0"),
        &out,
        fast.then_some(unused.as_path()),
    )
    .unwrap_err();
    (err, out.exists())
}

#[test]
fn gliner2_refuses_configs_it_cannot_package_before_reading_weights() {
    use turbo_relation::gliner2::tokenizer::{POLICY, POLICY_FIELD, REPOSITORY, REVISION};

    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-bundle-gliner2-refuse-{}", std::process::id())));
    fs::create_dir(&dir).unwrap();
    let pinned = (REPOSITORY, REVISION);

    // An input that already declares a policy, with or without the option.
    let declared = format!(r#"{{"counting_layer":"count_lstm_v2","{POLICY_FIELD}":"{POLICY}"}}"#);
    for fast in [false, true] {
        let (err, written) = convert_config_only(&dir, &format!("declared-{fast}"), declared.as_bytes(), pinned, fast);
        assert!(err.contains("already declares") && !written, "{err}");
    }

    // The option for another revision or repository.
    let plain = br#"{"counting_layer":"count_lstm_v2"}"#;
    for (k, source) in
        [(REPOSITORY, "0000000000000000000000000000000000000000"), ("other/model", REVISION)].into_iter().enumerate()
    {
        let (err, written) = convert_config_only(&dir, &format!("source-{k}"), plain, source, true);
        assert!(err.contains("unsupported source revision") && !written, "{err}");
    }

    // The deepest config the parser reads: wrapping nests it one level more.
    let nested = |depth: usize| {
        format!(r#"{{"counting_layer":"count_lstm_v2","metadata":{}{}}}"#, "[".repeat(depth), "]".repeat(depth))
    };
    let depth = (1..).take_while(|&d| serde_json::from_str::<serde_json::Value>(&nested(d)).is_ok()).last().unwrap();
    let (err, written) = convert_config_only(&dir, "deepest", nested(depth).as_bytes(), pinned, true);
    assert!(err.starts_with("gliner2 config.json") && err.contains("recursion") && !written, "{err}");
    // Without the option the same config is not refused for its depth.
    let (err, _) = convert_config_only(&dir, "deepest-raw", nested(depth).as_bytes(), pinned, false);
    assert!(!err.starts_with("gliner2 config.json"), "{err}");
}
