use std::path::Path;
use std::{collections::BTreeSet, fs};

use serde::{Deserialize, Serialize};

use super::Config;
use super::package::{MAX_MANIFEST_BYTES, MAX_WEIGHT_BYTES, PackageManifest, digest, read_limited};
use super::sole_copy::sole_copy;
use crate::bundle::{Bundle, BundleSnapshot, VerifiedWeights};
use crate::manifest::{Architecture, Artifact, Family, Format, Relative};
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

pub(super) fn check_weights_digest(weights: &[u8], meta: &PackageManifest) -> Result<()> {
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

pub(super) fn deberta_architecture(bundle: &Bundle) -> Result<(&Architecture, Relative)> {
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

fn safetensors_artifacts(bundle: &Bundle) -> impl Iterator<Item = (usize, &Artifact)> {
    bundle.manifest.artifacts.iter().enumerate().filter(|(_, a)| a.format == Format::Safetensors)
}

fn check_weights(
    meta: &PackageManifest,
    encoder_dir: &Path,
    bundle: &Bundle,
    sealed: bool,
    retain: bool,
) -> Result<Option<VerifiedWeights>> {
    let mut safetensors_artifacts = safetensors_artifacts(bundle).peekable();
    let has_safetensors = safetensors_artifacts.peek().is_some();
    if !sealed && !has_safetensors {
        return Err(invalid("encoder bundle: no weights"));
    }
    if retain && let Some(copy) = sole_copy(meta, encoder_dir, bundle)? {
        return Ok(Some(copy));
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

/// Verify the sealed encoder binding and the size and digest of every listed bundle file.
pub fn verify_sealed_core_bundle_files(encoder_dir: &Path, bundle_dir: &Path, seal_path: &Path) -> Result<()> {
    let (_, bundle) = verify_core_bundle(encoder_dir, bundle_dir, Some(seal_path))?;
    // The tensor comparison verifies every file of each safetensors artifact.
    let checked: BTreeSet<&str> =
        safetensors_artifacts(&bundle).flat_map(|(_, art)| art.files.iter().map(String::as_str)).collect();
    for file in &bundle.manifest.files {
        if !checked.contains(file.path.as_str()) {
            bundle.read_verified(&file.path)?;
        }
    }
    Ok(())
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
mod tests;
