use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::Config;
use super::package::{MAX_MANIFEST_BYTES, MAX_WEIGHT_BYTES, PackageManifest, digest, read_limited};
use crate::bundle::{Bundle, BundleSnapshot, VerifiedWeights};
use crate::manifest::{Architecture, Family, Format, Relative};
use crate::model::{artifact_sha256, bert_tensors};
use crate::safetensors::{Dtype, File};
use crate::status::{Error, Result, invalid};

/// Default directory inside a package for the native DeBERTa encoder package.
pub const ENCODER_SUBDIR: &str = "encoder";
/// Fixed subdirectory inside a package carrying the sealed core encoder bundle.
pub const CORE_BUNDLE_SUBDIR: &str = "encoder-bundle";
/// Package-level seal binding `encoder-bundle/` artifacts to `encoder/`.
pub const ENCODER_SEAL_FILE: &str = "encoder-seal.json";

fn is_zero(v: &u32) -> bool {
    *v == 0
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SealedArtifact {
    pub name: String,
    pub format: Format,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub backends: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub target: String,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub fixed_seq: u32,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub fixed_batch: u32,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EncoderBundleSeal {
    pub version: u32,
    pub encoder_sha256: String,
    pub weights_sha256: String,
    pub bundle_manifest_sha256: String,
    pub artifacts: Vec<SealedArtifact>,
}

fn read_encoder_manifest(encoder_dir: &Path) -> Result<Vec<u8>> {
    read_limited(&encoder_dir.join("deberta.json"), MAX_MANIFEST_BYTES)
}

fn check_weights_digest(weights: &[u8], meta: &PackageManifest) -> Result<()> {
    if digest(weights) != meta.weights_sha256 {
        return Err(invalid("deberta weights SHA-256 mismatch"));
    }
    Ok(())
}

fn read_encoder_weights(encoder_dir: &Path) -> Result<Vec<u8>> {
    read_limited(&encoder_dir.join("weights.safetensors"), MAX_WEIGHT_BYTES)
}

fn sealed_artifacts(bundle: &Bundle) -> Vec<SealedArtifact> {
    bundle
        .manifest
        .artifacts
        .iter()
        .map(|a| SealedArtifact {
            name: a.name.clone(),
            format: a.format,
            backends: a.backends.clone(),
            target: a.target.clone(),
            fixed_seq: a.fixed_seq,
            fixed_batch: a.fixed_batch,
            sha256: artifact_sha256(&bundle.manifest, a),
        })
        .collect()
}

/// Build an [`EncoderBundleSeal`] binding `bundle_dir` to `encoder_dir`.
pub fn build_seal(encoder_dir: &Path, bundle_dir: &Path) -> Result<EncoderBundleSeal> {
    let meta_bytes = read_encoder_manifest(encoder_dir)?;
    let meta = PackageManifest::parse(&meta_bytes)?;
    check_weights_digest(&read_encoder_weights(encoder_dir)?, &meta)?;
    let bundle = Bundle::open(bundle_dir)?;
    deberta_architecture(&bundle)?;
    Ok(EncoderBundleSeal {
        version: 1,
        encoder_sha256: digest(&meta_bytes),
        weights_sha256: meta.weights_sha256,
        bundle_manifest_sha256: bundle.manifest_sha256.clone(),
        artifacts: sealed_artifacts(&bundle),
    })
}

fn deberta_architecture(bundle: &Bundle) -> Result<(&Architecture, Relative)> {
    let a = bundle.manifest.architecture.as_ref().ok_or_else(|| invalid("encoder bundle: no architecture"))?;
    let relative = a
        .relative
        .filter(|_| a.family == Family::DebertaV2)
        .ok_or_else(|| invalid("encoder bundle: the family is not FAMILY_DEBERTA_V2"))?;
    Ok((a, relative))
}

fn check_encoder_config(meta: &PackageManifest, bundle: &Bundle) -> Result<()> {
    let (a, r) = deberta_architecture(bundle)?;
    let config = Config {
        hidden: a.hidden as usize,
        intermediate: a.intermediate as usize,
        heads: a.heads as usize,
        layers: a.layers as usize,
        vocabulary: a.vocab_size as usize,
        max_sequence: bundle.manifest.embed.as_ref().map_or(a.max_positions, |e| e.max_seq) as usize,
        position_buckets: r.position_buckets as usize,
        max_relative_positions: r.max_relative_positions as usize,
        layer_norm_eps: a.layer_norm_eps,
    };
    let mut expected = meta.config.clone();
    expected.max_sequence = expected.max_sequence.min(config.max_sequence);
    if config != expected {
        return Err(invalid("encoder bundle: architecture does not match the package encoder configuration"));
    }
    Ok(())
}

fn check_seal_file(seal_path: &Path, enc_meta_bytes: &[u8], meta: &PackageManifest, bundle: &Bundle) -> Result<()> {
    let raw = read_limited(seal_path, 262_144)?;
    let seal: EncoderBundleSeal =
        serde_json::from_slice(&raw).map_err(|e| invalid(format!("encoder-seal.json: {e}")))?;
    if seal.version != 1 {
        return Err(invalid("encoder-seal.json: unsupported version"));
    }
    if seal.encoder_sha256 != digest(enc_meta_bytes) || seal.weights_sha256 != meta.weights_sha256 {
        return Err(invalid("encoder-seal.json: package encoder digest mismatch"));
    }
    if seal.bundle_manifest_sha256 != bundle.manifest_sha256 {
        return Err(invalid("encoder-seal.json: core bundle manifest digest mismatch"));
    }
    if seal.artifacts != sealed_artifacts(bundle) {
        return Err(invalid("encoder-seal.json: core bundle artifacts do not match the seal"));
    }
    Ok(())
}

fn check_weights(
    meta: &PackageManifest,
    encoder_dir: &Path,
    bundle: &Bundle,
    sealed: bool,
    retain: bool,
) -> Result<Option<VerifiedWeights>> {
    let mut safetensors_artifacts =
        bundle.manifest.artifacts.iter().enumerate().filter(|(_, a)| a.format == Format::Safetensors).peekable();
    let has_safetensors = safetensors_artifacts.peek().is_some();
    if !sealed && !has_safetensors {
        return Err(invalid("encoder bundle: no weights"));
    }
    let ours_bytes = read_encoder_weights(encoder_dir)?;
    if sealed {
        check_weights_digest(&ours_bytes, meta)?;
        if !has_safetensors {
            return Ok(None);
        }
    }
    let ours = File::parse("package encoder", &ours_bytes)?;
    let shapes = meta.config.tensor_shapes()?;
    let mut digest_verified = sealed;
    let mut verified = None;
    let (arch, _) = deberta_architecture(bundle)?;
    for (index, art) in safetensors_artifacts {
        // A sole raw file can be passed directly to the selected loader.
        let ordinary;
        let shards: Vec<&[u8]> = if retain && bundle.manifest.artifacts.len() == 1 && art.files.len() == 1 {
            vec![verified.insert(bundle.verified_weights(&art.files[0])?).bytes()]
        } else {
            ordinary = art.files.iter().map(|file| bundle.read_verified(file)).collect::<Result<Vec<_>>>()?;
            ordinary.iter().map(Vec::as_slice).collect()
        };
        // With one shard, the verified digest also covers the native file if
        // both serializations agree.
        let identical = !digest_verified
            && shards.len() == 1
            && bundle.manifest.file(&art.files[0]).sha256 == meta.weights_sha256
            && shards[0] == ours_bytes;
        digest_verified |= identical;
        let parsed =
            art.files.iter().zip(shards).map(|(file, bytes)| File::parse(file, bytes)).collect::<Result<Vec<_>>>()?;
        let roles = bert_tensors(index, art, arch, parsed.iter().map(File::len).sum())?;
        for (name, shape) in &shapes {
            let a = ours.get(name, Dtype::F32, shape.len())?;
            // Both encoders use the same backend tensor slots.
            let slot = super::weights::table_index(name).expect("canonical DeBERTa tensor has a backend slot");
            let role = &roles[slot];
            let mut matches = parsed.iter().filter_map(|file| file.tensor(&role.name));
            let b = matches.next().ok_or_else(|| {
                invalid(format!("encoder bundle: {} ({name}): missing tensor {:?}", role.what, role.name))
            })?;
            if matches.next().is_some() {
                return Err(invalid(format!(
                    "encoder bundle: {} ({name}): duplicate tensor {:?}",
                    role.what, role.name
                )));
            }
            if b.dtype != Dtype::F32 || a.shape != b.shape || ((!identical || role.name != *name) && a.data != b.data) {
                return Err(invalid(format!("encoder bundle: {} ({name}) is not the package encoder's", role.what)));
            }
        }
    }
    if !digest_verified {
        check_weights_digest(&ours_bytes, meta)?;
    }
    Ok(verified)
}

/// Verify that `bundle_dir` is a `FAMILY_DEBERTA_V2` core bundle matching
/// `encoder_dir` tensor-for-tensor (for any safetensors artifact) and
/// matching `deberta.json`'s native `weights_sha256` (reusing the bundle's
/// verified digest when byte-identical, or hashing the native file otherwise),
/// and when `seal_path` is supplied, requiring and checking `encoder-seal.json`.
pub fn verify_core_bundle(
    encoder_dir: &Path,
    bundle_dir: &Path,
    seal_path: Option<&Path>,
) -> Result<(PackageManifest, Bundle)> {
    let manifest = read_encoder_manifest(encoder_dir)?;
    verify_for_load(encoder_dir, &manifest, bundle_dir, seal_path, false)
        .map(|(meta, bundle, _)| (meta, bundle.into_bundle()))
}

/// Verify the native encoder and all declared safetensors as in
/// `verify_core_bundle`, retaining the sole raw file for the selected loader.
pub fn prepare_core_bundle(
    encoder_dir: &Path,
    bundle_dir: &Path,
    seal_path: Option<&Path>,
) -> Result<(PackageManifest, BundleSnapshot, Option<VerifiedWeights>)> {
    let manifest = read_encoder_manifest(encoder_dir)?;
    prepare_core_bundle_from_manifest(encoder_dir, &manifest, bundle_dir, seal_path)
}

/// Prepare the bundle using the supplied native DeBERTa manifest bytes.
/// The native weights come from `encoder_dir`. When present, the seal must
/// bind the supplied bytes and the captured core bundle manifest.
pub fn prepare_core_bundle_from_manifest(
    encoder_dir: &Path,
    manifest: &[u8],
    bundle_dir: &Path,
    seal_path: Option<&Path>,
) -> Result<(PackageManifest, BundleSnapshot, Option<VerifiedWeights>)> {
    verify_for_load(encoder_dir, manifest, bundle_dir, seal_path, true)
}

fn verify_for_load(
    encoder_dir: &Path,
    manifest: &[u8],
    bundle_dir: &Path,
    seal_path: Option<&Path>,
    retain: bool,
) -> Result<(PackageManifest, BundleSnapshot, Option<VerifiedWeights>)> {
    let meta = PackageManifest::parse(manifest)?;
    let snapshot = BundleSnapshot::open(bundle_dir)?;
    let bundle = snapshot.bundle();
    check_encoder_config(&meta, bundle)?;
    if let Some(path) = seal_path {
        if !path.is_file() {
            return Err(Error::new(
                crate::status::BUNDLE_NOT_FOUND,
                format!("{}: missing encoder-seal.json", path.display()),
            ));
        }
        check_seal_file(path, manifest, &meta, bundle)?;
    }
    let verified = check_weights(&meta, encoder_dir, bundle, seal_path.is_some(), retain)?;
    Ok((meta, snapshot, verified))
}

/// Write `encoder-seal.json` for `package_dir` binding `encoder/` and `encoder-bundle/`.
pub fn write_package_seal(package_dir: &Path) -> Result<EncoderBundleSeal> {
    let seal = build_seal(&package_dir.join(ENCODER_SUBDIR), &package_dir.join(CORE_BUNDLE_SUBDIR))?;
    let bytes = serde_json::to_vec_pretty(&seal).map_err(|e| invalid(e.to_string()))?;
    fs::write(package_dir.join(ENCODER_SEAL_FILE), bytes)
        .map_err(|e| invalid(format!("write {ENCODER_SEAL_FILE}: {e}")))?;
    Ok(seal)
}

#[cfg(test)]
mod tests {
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
}
