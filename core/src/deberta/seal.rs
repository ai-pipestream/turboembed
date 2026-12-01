use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::package::{MAX_WEIGHT_BYTES, PackageManifest, digest, read_limited};
use crate::bundle::Bundle;
use crate::manifest::{Family, Format};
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

fn read_encoder(encoder_dir: &Path) -> Result<(PackageManifest, Vec<u8>, Vec<u8>)> {
    let meta_bytes = read_limited(&encoder_dir.join("deberta.json"), 65536)?;
    let meta: PackageManifest =
        serde_json::from_slice(&meta_bytes).map_err(|e| invalid(format!("deberta manifest: {e}")))?;
    meta.check()?;
    let weights_bytes = read_limited(&encoder_dir.join("weights.safetensors"), MAX_WEIGHT_BYTES)?;
    if digest(&weights_bytes) != meta.weights_sha256 {
        return Err(invalid("deberta weights SHA-256 mismatch"));
    }
    Ok((meta, meta_bytes, weights_bytes))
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
    let (meta, meta_bytes, _) = read_encoder(encoder_dir)?;
    let bundle = Bundle::open(bundle_dir)?;
    check_deberta_family(&bundle)?;
    Ok(EncoderBundleSeal {
        version: 1,
        encoder_sha256: digest(&meta_bytes),
        weights_sha256: meta.weights_sha256,
        bundle_manifest_sha256: bundle.manifest_sha256.clone(),
        artifacts: sealed_artifacts(&bundle),
    })
}

fn check_deberta_family(bundle: &Bundle) -> Result<()> {
    let a = bundle.manifest.architecture.as_ref().ok_or_else(|| invalid("encoder bundle: no architecture"))?;
    if a.family != Family::DebertaV2 || a.relative.is_none() {
        return Err(invalid("encoder bundle: the family is not FAMILY_DEBERTA_V2"));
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

fn check_safetensors_weights(
    meta: &PackageManifest,
    ours_bytes: &[u8],
    bundle: &Bundle,
    require_one: bool,
) -> Result<()> {
    let safetensors_artifacts: Vec<_> =
        bundle.manifest.artifacts.iter().filter(|a| a.format == Format::Safetensors).collect();
    if safetensors_artifacts.is_empty() {
        if require_one {
            return Err(invalid("encoder bundle: no weights"));
        }
        return Ok(());
    }
    let ours = File::parse("package encoder", ours_bytes)?;
    let shapes = meta.config.tensor_shapes()?;
    for art in safetensors_artifacts {
        let file = art.files.first().ok_or_else(|| invalid("encoder bundle: no weights"))?;
        let theirs_bytes = bundle.read_verified(file)?;
        let theirs = File::parse("encoder bundle", &theirs_bytes)?;
        for (name, shape) in &shapes {
            let a = ours.get(name, Dtype::F32, shape.len())?;
            let b = theirs.get(name, Dtype::F32, shape.len())?;
            if a.shape != b.shape || a.data != b.data {
                return Err(invalid(format!("encoder bundle: {name} is not the package encoder's")));
            }
        }
    }
    Ok(())
}

/// Verify that `bundle_dir` is a `FAMILY_DEBERTA_V2` core bundle matching
/// `encoder_dir` tensor-for-tensor (for any safetensors artifact) and, when
/// `seal_path` is present or `require_seal` is true, matching `encoder-seal.json`.
pub fn verify_core_bundle(
    encoder_dir: &Path,
    bundle_dir: &Path,
    seal_path: Option<&Path>,
    require_seal: bool,
) -> Result<(PackageManifest, Bundle)> {
    let (meta, meta_bytes, weights_bytes) = read_encoder(encoder_dir)?;
    let bundle = Bundle::open(bundle_dir)?;
    check_deberta_family(&bundle)?;
    let mut sealed = false;
    if let Some(p) = seal_path {
        if p.is_file() {
            check_seal_file(p, &meta_bytes, &meta, &bundle)?;
            sealed = true;
        } else if require_seal {
            return Err(Error::new(
                crate::status::BUNDLE_NOT_FOUND,
                format!("{}: missing encoder-seal.json", p.display()),
            ));
        }
    }
    check_safetensors_weights(&meta, &weights_bytes, &bundle, !sealed)?;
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
