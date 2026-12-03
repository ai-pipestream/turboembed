use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::Config;
use super::package::{MAX_WEIGHT_BYTES, PackageManifest, digest, read_limited};
use crate::bundle::Bundle;
use crate::manifest::{Architecture, Family, Format, Relative};
use crate::model::artifact_sha256;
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

fn read_encoder_manifest(encoder_dir: &Path) -> Result<(PackageManifest, Vec<u8>)> {
    let meta_bytes = read_limited(&encoder_dir.join("deberta.json"), 65536)?;
    let meta: PackageManifest =
        serde_json::from_slice(&meta_bytes).map_err(|e| invalid(format!("deberta manifest: {e}")))?;
    meta.check()?;
    Ok((meta, meta_bytes))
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
    let (meta, meta_bytes) = read_encoder_manifest(encoder_dir)?;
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
    check_native_digest: bool,
) -> Result<()> {
    let mut safetensors_artifacts =
        bundle.manifest.artifacts.iter().filter(|a| a.format == Format::Safetensors).peekable();
    let has_safetensors = safetensors_artifacts.peek().is_some();
    if !sealed && !has_safetensors {
        return Err(invalid("encoder bundle: no weights"));
    }
    let ours_bytes = read_encoder_weights(encoder_dir)?;
    if sealed {
        check_weights_digest(&ours_bytes, meta)?;
        if !has_safetensors {
            return Ok(());
        }
    }
    let ours = File::parse("package encoder", &ours_bytes)?;
    let shapes = meta.config.tensor_shapes()?;
    let mut digest_verified = sealed;
    for art in safetensors_artifacts {
        let file = art.files.first().ok_or_else(|| invalid("encoder bundle: no weights"))?;
        let theirs_bytes = bundle.read_verified(file)?;
        // read_verified hashed these exact bytes. If the entire serialization matches,
        // that digest covers the native file and the tensor payloads are already equal.
        let identical =
            !digest_verified && bundle.manifest.file(file).sha256 == meta.weights_sha256 && theirs_bytes == ours_bytes;
        digest_verified |= identical;
        let theirs = File::parse("encoder bundle", &theirs_bytes)?;
        for (name, shape) in &shapes {
            let a = ours.get(name, Dtype::F32, shape.len())?;
            let b = theirs.get(name, Dtype::F32, shape.len())?;
            if a.shape != b.shape || (!identical && a.data != b.data) {
                return Err(invalid(format!("encoder bundle: {name} is not the package encoder's")));
            }
        }
    }
    if check_native_digest && !digest_verified {
        check_weights_digest(&ours_bytes, meta)?;
    }
    Ok(())
}

/// Verify that `bundle_dir` is a `FAMILY_DEBERTA_V2` core bundle matching
/// `encoder_dir` tensor-for-tensor (for any safetensors artifact) and, when
/// a seal path is supplied, requiring and checking `encoder-seal.json`.
///
/// When `seal_path` is `Some`, the native encoder `weights_sha256` digest is
/// always checked. When `seal_path` is `None`, the native digest is checked
/// only when `check_weights_digest` is `true`; a byte-identical bundle file
/// covers it without hashing the native file again.
pub fn verify_core_bundle(
    encoder_dir: &Path,
    bundle_dir: &Path,
    seal_path: Option<&Path>,
    check_weights_digest: bool,
) -> Result<(PackageManifest, Bundle)> {
    let (meta, meta_bytes) = read_encoder_manifest(encoder_dir)?;
    let bundle = Bundle::open(bundle_dir)?;
    check_encoder_config(&meta, &bundle)?;
    if let Some(path) = seal_path {
        if !path.is_file() {
            return Err(Error::new(
                crate::status::BUNDLE_NOT_FOUND,
                format!("{}: missing encoder-seal.json", path.display()),
            ));
        }
        check_seal_file(path, &meta_bytes, &meta, &bundle)?;
    }
    check_weights(&meta, encoder_dir, &bundle, seal_path.is_some(), check_weights_digest)?;
    Ok((meta, bundle))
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

    fn flip_hex_char(value: &mut serde_json::Value) {
        let s = value.as_str().unwrap();
        let first = if s.starts_with('0') { '1' } else { '0' };
        *value = serde_json::Value::String(format!("{first}{}", &s[1..]));
    }

    #[test]
    fn check_seal_file_refuses_every_tampered_field_with_exact_error() {
        let (_dir, enc_dir, bundle_dir, seal_path) = setup_package("seal-fields");
        verify_core_bundle(&enc_dir, &bundle_dir, Some(&seal_path), true).unwrap();
        let original = fs::read(&seal_path).unwrap();

        let check_edited = |edit: fn(&mut serde_json::Value), expected_msg: &str| {
            let mut seal: serde_json::Value = serde_json::from_slice(&original).unwrap();
            edit(&mut seal);
            fs::write(&seal_path, serde_json::to_vec_pretty(&seal).unwrap()).unwrap();
            let err = verify_core_bundle(&enc_dir, &bundle_dir, Some(&seal_path), true).err().unwrap();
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
        verify_core_bundle(&enc_dir, &bundle_dir, None, true).unwrap();

        // Corrupt deberta.json must still be refused when seal_path is None.
        let meta_path = enc_dir.join("deberta.json");
        let orig_meta = fs::read(&meta_path).unwrap();
        let mut bad_meta: serde_json::Value = serde_json::from_slice(&orig_meta).unwrap();
        bad_meta["version"] = serde_json::json!(2);
        fs::write(&meta_path, serde_json::to_vec_pretty(&bad_meta).unwrap()).unwrap();
        let err = verify_core_bundle(&enc_dir, &bundle_dir, None, true).err().unwrap();
        assert_eq!(err.message, "deberta package version/source/digest invalid");
        fs::write(&meta_path, &orig_meta).unwrap();

        // Tamper one tensor byte in encoder/weights.safetensors without updating deberta.json.
        let weights_path = enc_dir.join("weights.safetensors");
        let mut tampered = fs::read(&weights_path).unwrap();
        let last = tampered.len() - 1;
        tampered[last] ^= 1;
        fs::write(&weights_path, &tampered).unwrap();

        // Optional-seal path catches the mismatch tensor-for-tensor; sealed path catches weights SHA-256.
        let unsealed_err = verify_core_bundle(&enc_dir, &bundle_dir, None, true).err().unwrap();
        assert!(unsealed_err.message.contains("is not the package encoder's"), "{unsealed_err:?}");
        let sealed_err = verify_core_bundle(&enc_dir, &bundle_dir, Some(&seal_path), true).err().unwrap();
        assert_eq!(sealed_err.message, "deberta weights SHA-256 mismatch");
    }

    #[test]
    fn unsealed_repacked_weights_checks_digest_only_when_requested() {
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

        verify_core_bundle(&enc_dir, &bundle_dir, None, true).unwrap();
        verify_core_bundle(&enc_dir, &bundle_dir, None, false).unwrap();

        flip_hex_char(&mut meta_val["weights_sha256"]);
        fs::write(&meta_path, serde_json::to_vec_pretty(&meta_val).unwrap()).unwrap();

        let err = verify_core_bundle(&enc_dir, &bundle_dir, None, true).err().unwrap();
        assert_eq!(err.message, "deberta weights SHA-256 mismatch");
        verify_core_bundle(&enc_dir, &bundle_dir, None, false).unwrap();
    }
}
