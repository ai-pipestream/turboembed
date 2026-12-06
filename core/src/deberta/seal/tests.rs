use super::*;
use std::path::PathBuf;
use turbo_scratch::Scratch;

fn tiny_deberta_bundle() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/tiny-deberta-bundle")
}

fn setup_package(tag: &str) -> (Scratch, PathBuf, PathBuf, PathBuf) {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-seal-{tag}-{}", std::process::id())));
    let enc_dir = dir.join(ENCODER_SUBDIR);
    fs::create_dir_all(&enc_dir).unwrap();
    let bundle_dir = tiny_deberta_bundle();
    let weights = fs::read(bundle_dir.join("weights/model.safetensors")).unwrap();
    let meta = PackageManifest {
        version: 1,
        config: Config {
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
        source_revision: "1".repeat(40),
        source_license: "Apache-2.0".into(),
        weights_sha256: digest(&weights),
    };
    fs::write(enc_dir.join("deberta.json"), serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    fs::write(enc_dir.join("weights.safetensors"), &weights).unwrap();
    let seal = build_seal(&enc_dir, &bundle_dir).unwrap();
    let seal_path = dir.join(ENCODER_SEAL_FILE);
    fs::write(&seal_path, serde_json::to_vec_pretty(&seal).unwrap()).unwrap();
    (dir, enc_dir, bundle_dir, seal_path)
}

#[test]
fn split_encoder_verifies_every_shard() {
    let (scratch, native, source, _) = setup_package("split");
    let dir = scratch.join("bundle");
    fs::create_dir_all(dir.join("weights")).unwrap();
    fs::copy(source.join("tokenizer.json"), dir.join("tokenizer.json")).unwrap();
    let raw = fs::read(native.join("weights.safetensors")).unwrap();
    let tensors = File::parse("fixture", &raw).unwrap();
    let selected = "encoder.layer.0.attention.self.query_proj.weight";
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(source.join("manifest.json")).unwrap()).unwrap();
    let paths = ["weights/first.safetensors", "weights/second.safetensors"];
    manifest["artifacts"][0]["files"] = serde_json::json!(paths);
    manifest["files"].as_array_mut().unwrap().retain(|file| file["path"] != "weights/model.safetensors");
    let write_shard = |manifest: &mut serde_json::Value, idx: usize, tamper: bool| {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, tensor) in tensors.iter().filter(|(name, _)| idx == 2 || (*name == selected) == (idx == 1)) {
            let start = data.len();
            data.extend_from_slice(tensor.data);
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "shape": tensor.shape, "dtype": "F32", "data_offsets": [start, data.len()]
                }),
            );
        }
        if tamper {
            data[0] ^= 1;
        }
        let mut header = serde_json::to_vec(&header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(data);
        let path = paths[idx % 2];
        fs::write(dir.join(path), &bytes).unwrap();
        let files = manifest["files"].as_array_mut().unwrap();
        files.retain(|file| file["path"] != path);
        files.push(serde_json::json!({ "path": path, "size": bytes.len(), "sha256": digest(&bytes) }));
        fs::write(dir.join("manifest.json"), serde_json::to_vec(manifest).unwrap()).unwrap();
    };
    write_shard(&mut manifest, 0, false);
    write_shard(&mut manifest, 1, false);
    let (_, bundle) = verify_core_bundle(&native, &dir, None).unwrap();
    crate::model::Weights::load(&bundle, 0).unwrap();

    // A split bundle retains no bytes: the loader reads each shard
    // against the manifest captured during verification.
    let (_, snapshot, verified) = prepare_core_bundle(&native, &dir, None).unwrap();
    assert!(verified.is_none());
    crate::model::Weights::load_with_verified(snapshot.bundle(), 0, verified).unwrap();

    write_shard(&mut manifest, 1, true);
    let err = verify_core_bundle(&native, &dir, None).err().unwrap();
    assert_eq!(err.code, crate::status::BUNDLE_INVALID);
    assert!(err.message.contains("q_weight of layer 0"), "{err}");
    // A shard replaced after verification no longer matches the captured manifest.
    let stale = crate::model::Weights::load_with_verified(snapshot.bundle(), 0, None).err().unwrap();
    assert_eq!(stale.code, crate::status::BUNDLE_INTEGRITY, "{stale}");
    // Index 2 writes every tensor into the first shard: the query is in both.
    write_shard(&mut manifest, 1, false);
    write_shard(&mut manifest, 2, false);
    let err = verify_core_bundle(&native, &dir, None).err().unwrap();
    assert!(err.message.contains("duplicate tensor"), "{err}");
}

#[test]
fn selected_model_takes_the_allocation_checked_by_package_verification() {
    let (dir, encoder, source, _) = setup_package("model-handoff");
    let path = dir.join("external");
    fs::create_dir_all(path.join("weights")).unwrap();
    for file in ["manifest.json", "weights/model.safetensors"] {
        fs::copy(source.join(file), path.join(file)).unwrap();
    }
    let (_, bundle, snapshot) = prepare_core_bundle(&encoder, &path, None).unwrap();
    let snapshot = snapshot.expect("sole safetensors artifact");
    let addr = snapshot.bytes().as_ptr();
    // A second path read cannot satisfy this load.
    fs::rename(path.join("weights/model.safetensors"), path.join("checked.safetensors")).unwrap();
    let reread = crate::model::Weights::load(bundle.bundle(), 0).err().unwrap();
    assert_eq!(reread.code, crate::status::BUNDLE_NOT_FOUND);
    let weights = crate::model::Weights::load_with_verified(bundle.bundle(), 0, Some(snapshot)).unwrap();
    assert_eq!(weights.files()[0].as_ptr(), addr);
}

/// The snapshot verification kept is only for the bundle it was read
/// from: a bundle opened again from another directory, or after its
/// manifest changed, is refused and never handed those bytes.
#[test]
fn verified_weights_are_refused_for_another_bundle() {
    let (dir, encoder, source, _) = setup_package("handoff-other");
    for name in ["first", "second"] {
        fs::create_dir_all(dir.join(name).join("weights")).unwrap();
        for file in ["manifest.json", "weights/model.safetensors"] {
            fs::copy(source.join(file), dir.join(name).join(file)).unwrap();
        }
    }
    let other = Bundle::open(&dir.join("second")).unwrap();
    let (_, _, snapshot) = prepare_core_bundle(&encoder, &dir.join("first"), None).unwrap();
    let err = crate::model::Weights::load_with_verified(&other, 0, snapshot).err().unwrap();
    assert_eq!(err.code, crate::status::BUNDLE_INTEGRITY, "{err:?}");

    let (_, _, snapshot) = prepare_core_bundle(&encoder, &dir.join("first"), None).unwrap();
    let manifest = dir.join("first/manifest.json");
    let mut value: serde_json::Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
    value["model"]["revision"] = serde_json::json!("2");
    fs::write(&manifest, serde_json::to_vec_pretty(&value).unwrap()).unwrap();
    let reopened = Bundle::open(&dir.join("first")).unwrap();
    let err = crate::model::Weights::load_with_verified(&reopened, 0, snapshot).err().unwrap();
    assert_eq!(err.code, crate::status::BUNDLE_INTEGRITY, "{err:?}");
}

fn flip_hex_char(value: &mut serde_json::Value) {
    let s = value.as_str().unwrap();
    let first = if s.starts_with('0') { '1' } else { '0' };
    *value = serde_json::Value::String(format!("{first}{}", &s[1..]));
}

#[test]
fn check_seal_file_refuses_every_tampered_field_with_exact_error() {
    let (_dir, enc_dir, bundle_dir, seal_path) = setup_package("seal-fields");
    verify_core_bundle(&enc_dir, &bundle_dir, Some(&seal_path)).unwrap();
    let original = fs::read(&seal_path).unwrap();

    let check_edited = |edit: fn(&mut serde_json::Value), expected_msg: &str| {
        let mut seal: serde_json::Value = serde_json::from_slice(&original).unwrap();
        edit(&mut seal);
        fs::write(&seal_path, serde_json::to_vec_pretty(&seal).unwrap()).unwrap();
        let err = verify_core_bundle(&enc_dir, &bundle_dir, Some(&seal_path)).err().unwrap();
        assert_eq!(err.message, expected_msg);
    };

    check_edited(|s| s["version"] = serde_json::json!(2), "encoder-seal.json: unsupported version");
    check_edited(|s| flip_hex_char(&mut s["encoder_sha256"]), "encoder-seal.json: package encoder digest mismatch");
    check_edited(|s| flip_hex_char(&mut s["weights_sha256"]), "encoder-seal.json: package encoder digest mismatch");
    check_edited(
        |s| flip_hex_char(&mut s["bundle_manifest_sha256"]),
        "encoder-seal.json: core bundle manifest digest mismatch",
    );
    check_edited(
        |s| flip_hex_char(&mut s["artifacts"][0]["sha256"]),
        "encoder-seal.json: core bundle artifacts do not match the seal",
    );
    check_edited(
        |s| s["artifacts"][0]["backends"] = serde_json::json!(["cpu"]),
        "encoder-seal.json: core bundle artifacts do not match the seal",
    );
}

#[test]
fn unsealed_verification_checks_manifest_and_compares_weights_tensor_for_tensor() {
    let (_dir, enc_dir, bundle_dir, seal_path) = setup_package("unsealed");
    verify_core_bundle(&enc_dir, &bundle_dir, None).unwrap();

    // Corrupt deberta.json must still be refused when seal_path is None.
    let meta_path = enc_dir.join("deberta.json");
    let orig_meta = fs::read(&meta_path).unwrap();
    let mut bad_meta: serde_json::Value = serde_json::from_slice(&orig_meta).unwrap();
    bad_meta["version"] = serde_json::json!(2);
    fs::write(&meta_path, serde_json::to_vec_pretty(&bad_meta).unwrap()).unwrap();
    let err = verify_core_bundle(&enc_dir, &bundle_dir, None).err().unwrap();
    assert_eq!(err.message, "deberta package version/source/digest invalid");
    fs::write(&meta_path, &orig_meta).unwrap();

    // Tamper one tensor byte in encoder/weights.safetensors without updating deberta.json.
    let weights_path = enc_dir.join("weights.safetensors");
    let mut tampered = fs::read(&weights_path).unwrap();
    let last = tampered.len() - 1;
    tampered[last] ^= 1;
    fs::write(&weights_path, &tampered).unwrap();

    // Optional-seal path catches the mismatch tensor-for-tensor; sealed path catches weights SHA-256.
    let unsealed_err = verify_core_bundle(&enc_dir, &bundle_dir, None).err().unwrap();
    assert!(unsealed_err.message.contains("is not the package encoder's"), "{unsealed_err:?}");
    let sealed_err = verify_core_bundle(&enc_dir, &bundle_dir, Some(&seal_path)).err().unwrap();
    assert_eq!(sealed_err.message, "deberta weights SHA-256 mismatch");
}

#[test]
fn sealed_identical_weights_load_from_one_hashed_read_of_the_native_file() {
    let (_dir, enc_dir, bundle_dir, seal_path) = setup_package("sole-copy");
    let native = enc_dir.join("weights.safetensors");
    let (_, _, kept) = prepare_core_bundle(&enc_dir, &bundle_dir, Some(&seal_path)).unwrap();
    assert_eq!(kept.expect("sole raw weights file").bytes(), &fs::read(&native).unwrap()[..]);
    let mut tampered = fs::read(&native).unwrap();
    let last = tampered.len() - 1;
    tampered[last] ^= 1;
    fs::write(&native, &tampered).unwrap();
    let err = prepare_core_bundle(&enc_dir, &bundle_dir, Some(&seal_path)).err().unwrap();
    assert_eq!(err.message, "deberta weights SHA-256 mismatch");
}

#[test]
fn a_damaged_bundle_copy_of_identical_weights_is_refused() {
    let (dir, encoder, source, _) = setup_package("sole-copy-bundle");
    let path = dir.join("external");
    fs::create_dir_all(path.join("weights")).unwrap();
    for file in ["manifest.json", "weights/model.safetensors"] {
        fs::copy(source.join(file), path.join(file)).unwrap();
    }
    prepare_core_bundle(&encoder, &path, None).unwrap();
    let copy = path.join("weights/model.safetensors");
    let mut damaged = fs::read(&copy).unwrap();
    let last = damaged.len() - 1;
    damaged[last] ^= 1;
    fs::write(&copy, &damaged).unwrap();
    let err = prepare_core_bundle(&encoder, &path, None).err().unwrap();
    assert_eq!(err.code, crate::status::BUNDLE_INTEGRITY, "{err:?}");
}

/// Identical copies that are both altered in the same way still match each
/// other and their declared digests, so only the hash of the bytes read can
/// refuse them, with or without a seal.
#[test]
fn identical_copies_altered_together_are_refused_by_the_native_hash() {
    let (dir, encoder, source, _) = setup_package("sole-copy-both");
    let path = dir.join("external");
    fs::create_dir_all(path.join("weights")).unwrap();
    for file in ["manifest.json", "weights/model.safetensors"] {
        fs::copy(source.join(file), path.join(file)).unwrap();
    }
    let seal_path = dir.join("external-seal.json");
    let seal = build_seal(&encoder, &path).unwrap();
    fs::write(&seal_path, serde_json::to_vec_pretty(&seal).unwrap()).unwrap();
    for seal in [None, Some(seal_path.as_path())] {
        assert!(prepare_core_bundle(&encoder, &path, seal).unwrap().2.is_some());
    }
    let copies = [encoder.join("weights.safetensors"), path.join("weights/model.safetensors")];
    for copy in &copies {
        let mut altered = fs::read(copy).unwrap();
        let last = altered.len() - 1;
        altered[last] ^= 1;
        fs::write(copy, &altered).unwrap();
    }
    assert_eq!(fs::read(&copies[0]).unwrap(), fs::read(&copies[1]).unwrap());
    for seal in [None, Some(seal_path.as_path())] {
        let err = prepare_core_bundle(&encoder, &path, seal).err().unwrap();
        assert_eq!(err.message, "deberta weights SHA-256 mismatch");
    }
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

/// A bundle whose weights are a hard link to the native file is one file:
/// it is read once, hashed against `deberta.json`, and refused when altered.
/// Without hard links the bundle holds a copy, which must be handed over the
/// same way and refused when both copies are altered.
#[test]
fn one_weights_file_for_both_paths_is_hashed_and_handed_over() {
    let (dir, encoder, source, _) = setup_package("sole-copy-linked");
    let path = dir.join("linked");
    fs::create_dir_all(path.join("weights")).unwrap();
    fs::copy(source.join("manifest.json"), path.join("manifest.json")).unwrap();
    let native = encoder.join("weights.safetensors");
    let bundled = path.join("weights/model.safetensors");
    let linked = hard_links_in(&dir);
    if linked {
        fs::hard_link(&native, &bundled).unwrap();
    } else {
        fs::copy(&native, &bundled).unwrap();
    }
    let seal_path = dir.join("linked-seal.json");
    fs::write(&seal_path, serde_json::to_vec_pretty(&build_seal(&encoder, &path).unwrap()).unwrap()).unwrap();
    for seal in [None, Some(seal_path.as_path())] {
        let kept = prepare_core_bundle(&encoder, &path, seal).unwrap().2.expect("sole raw weights file");
        assert_eq!(kept.bytes(), &fs::read(&native).unwrap()[..]);
    }
    let mut altered = fs::read(&native).unwrap();
    let last = altered.len() - 1;
    altered[last] ^= 1;
    fs::write(&native, &altered).unwrap();
    if !linked {
        fs::write(&bundled, &altered).unwrap();
    }
    for seal in [None, Some(seal_path.as_path())] {
        let err = prepare_core_bundle(&encoder, &path, seal).err().unwrap();
        assert_eq!(err.message, "deberta weights SHA-256 mismatch");
    }
}

#[test]
fn unsealed_repacked_weights_checks_native_digest() {
    let (_dir, enc_dir, bundle_dir, _) = setup_package("repacked");
    let orig_weights = fs::read(enc_dir.join("weights.safetensors")).unwrap();
    let header_len = u64::from_le_bytes(orig_weights[..8].try_into().unwrap()) as usize;
    let mut repacked = Vec::with_capacity(orig_weights.len() + 8);
    repacked.extend_from_slice(&((header_len + 8) as u64).to_le_bytes());
    repacked.extend_from_slice(&orig_weights[8..8 + header_len]);
    repacked.extend_from_slice(b"        ");
    repacked.extend_from_slice(&orig_weights[8 + header_len..]);
    assert_ne!(digest(&repacked), digest(&orig_weights));
    fs::write(enc_dir.join("weights.safetensors"), &repacked).unwrap();

    let meta_path = enc_dir.join("deberta.json");
    let mut meta_val: serde_json::Value = serde_json::from_slice(&fs::read(&meta_path).unwrap()).unwrap();
    meta_val["weights_sha256"] = serde_json::Value::String(digest(&repacked));
    fs::write(&meta_path, serde_json::to_vec_pretty(&meta_val).unwrap()).unwrap();

    verify_core_bundle(&enc_dir, &bundle_dir, None).unwrap();
    assert!(prepare_core_bundle(&enc_dir, &bundle_dir, None).unwrap().2.is_some());

    flip_hex_char(&mut meta_val["weights_sha256"]);
    fs::write(&meta_path, serde_json::to_vec_pretty(&meta_val).unwrap()).unwrap();

    let err = verify_core_bundle(&enc_dir, &bundle_dir, None).err().unwrap();
    assert_eq!(err.message, "deberta weights SHA-256 mismatch");
    let prepared_error = prepare_core_bundle(&enc_dir, &bundle_dir, None).err().unwrap();
    assert_eq!((prepared_error.code, prepared_error.message), (err.code, err.message));
}
