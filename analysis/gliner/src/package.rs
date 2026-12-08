mod source_file;

use crate::{Config, Model};
use serde::{Deserialize, Serialize};
use source_file::SourceFile;
use std::{fs, path::Path};
use turbo::bundle::{BundleSnapshot, VerifiedWeights};
use turbo::deberta::package::{
    CORE_BUNDLE_SUBDIR, ENCODER_SEAL_FILE, ENCODER_SUBDIR, PackageManifest, digest, prepare_core_bundle_from_manifest,
    same_file, verify_sealed_core_bundle_files,
};
use turbo::status::{Error, invalid};
use turbo_analysis_embed::EncoderOptions;

/// Digests bind the head, tokenizer, encoder manifest and GLiNER configuration.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub version: u32,
    pub config: Config,
    pub encoder_sha256: String,
    pub heads_sha256: String,
    pub tokenizer_sha256: String,
}
pub fn read(path: &Path, limit: u64) -> Result<Vec<u8>, String> {
    Ok(SourceFile::read(path, limit)?.bytes)
}
struct Checked {
    manifest: Manifest,
    metadata: Vec<u8>,
    encoder_metadata: SourceFile,
    heads: Vec<u8>,
    tokenizer: SourceFile,
}

struct PreparedPackage {
    config: Config,
    heads: Vec<u8>,
    tokenizer: Vec<u8>,
    identity: turbo_analysis::ModelRef,
    checkpoint_sha256: String,
    core: BundleSnapshot,
    verified: Option<VerifiedWeights>,
}

impl PreparedPackage {
    fn open(self, options: &EncoderOptions) -> Result<Model, Error> {
        let mut model = Model::open_from_snapshot(
            &self.core,
            options,
            self.config,
            &self.heads,
            &self.tokenizer,
            self.identity,
            self.verified,
        )?;
        model.checkpoint_sha256 = Some(self.checkpoint_sha256);
        Ok(model)
    }
}

/// Claims a new export directory and reports any failure to remove partial output.
fn write_export(dest: &Path, write: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    fs::create_dir(dest).map_err(|e| e.to_string())?;
    let mut incomplete = IncompleteExport(Some(dest));
    let result = write();
    incomplete.0 = None;
    result.map_err(|write_error| match fs::remove_dir_all(dest) {
        Ok(()) => write_error,
        Err(cleanup_error) if cleanup_error.kind() == std::io::ErrorKind::NotFound => write_error,
        Err(cleanup_error) => {
            format!("{write_error}. Export cleanup failed for {}: {cleanup_error}", dest.display())
        }
    })
}

struct IncompleteExport<'a>(Option<&'a Path>);

impl Drop for IncompleteExport<'_> {
    fn drop(&mut self) {
        if let Some(dest) = self.0 {
            let _ = fs::remove_dir_all(dest);
        }
    }
}

impl Manifest {
    fn checkpoint_sha256(&self, encoder: &PackageManifest) -> String {
        digest(format!("{}:{}", encoder.weights_sha256, self.heads_sha256).as_bytes())
    }

    /// Load the package from a single directory, using its embedded sealed
    /// core encoder bundle (`encoder-bundle/`) on the device `options` names.
    pub fn open_package_on(dir: &Path, options: &EncoderOptions) -> Result<Model, Error> {
        Self::open_on_status(dir, &dir.join(CORE_BUNDLE_SUBDIR), Some(&dir.join(ENCODER_SEAL_FILE)), options)
    }

    /// The package's heads and tokenizer over its encoder as the
    /// FAMILY_DEBERTA_V2 core bundle at `bundle`, on the device `options`
    /// names, through the backend table (Model::open_on). The package is
    /// checked as `load` checks it, and the bundle's weights must be the
    /// package encoder's, tensor for tensor.
    pub fn open_on(dir: &Path, bundle: &Path, options: &EncoderOptions) -> Result<Model, String> {
        Self::open_on_status(dir, bundle, None, options).map_err(|e| e.to_string())
    }

    fn open_on_status(
        dir: &Path,
        bundle: &Path,
        seal: Option<&Path>,
        options: &EncoderOptions,
    ) -> Result<Model, Error> {
        Self::prepare(dir, bundle, seal)?.open(options)
    }

    fn prepare(dir: &Path, bundle: &Path, seal: Option<&Path>) -> Result<PreparedPackage, Error> {
        let checked = Self::read_checked(dir).map_err(invalid)?;
        Self::prepare_checked(dir, bundle, seal, checked)
    }

    fn prepare_checked(
        dir: &Path,
        bundle: &Path,
        seal: Option<&Path>,
        checked: Checked,
    ) -> Result<PreparedPackage, Error> {
        let Checked { manifest: m, metadata: meta, encoder_metadata, heads, tokenizer } = checked;
        let (e, core, verified) =
            prepare_core_bundle_from_manifest(&dir.join(ENCODER_SUBDIR), &encoder_metadata.bytes, bundle, seal)?;
        let checkpoint_sha256 = m.checkpoint_sha256(&e);
        let identity = turbo_analysis::ModelRef {
            id: e.source_repository,
            revision: e.source_revision,
            sha256: digest(format!("{}:{}", digest(&meta), core.bundle().manifest_sha256).as_bytes()),
        };
        Ok(PreparedPackage {
            config: m.config,
            heads,
            tokenizer: tokenizer.bytes,
            identity,
            checkpoint_sha256,
            core,
            verified,
        })
    }

    /// Read the package metadata, heads and tokenizer and check their digests.
    fn read_checked(dir: &Path) -> Result<Checked, String> {
        let meta = read(&dir.join("gliner.json"), 65536)?;
        let m: Self = serde_json::from_slice(&meta).map_err(|e| e.to_string())?;
        if m.version != 1 {
            return Err("gliner unsupported package version".into());
        }
        let enc_meta = SourceFile::read(&dir.join("encoder/deberta.json"), 65536)?;
        let heads = read(&dir.join("heads.safetensors"), 256 << 20)?;
        let tokenizer = SourceFile::read(&dir.join("spm.model"), 16 << 20)?;
        if digest(&enc_meta.bytes) != m.encoder_sha256
            || digest(&heads) != m.heads_sha256
            || digest(&tokenizer.bytes) != m.tokenizer_sha256
        {
            return Err("gliner package SHA-256 mismatch".into());
        }
        Ok(Checked { manifest: m, metadata: meta, encoder_metadata: enc_meta, heads, tokenizer })
    }

    /// Before publishing tuned heads in a new directory, verifies copied weights and any embedded bundle/seal pair.
    /// Both are required if either is present. Shared source weights stay shared when hard links
    /// are available. On failure, attempts cleanup and reports removal errors.
    /// On Unix, the copied tokenizer and encoder manifest keep their source access bits. A source mode without
    /// owner read permission is refused before the destination is created.
    pub fn write_tuned(source: &Path, dest: &Path, heads: &[u8]) -> Result<(), String> {
        Self::write_tuned_checked(source, dest, heads, Self::read_checked(source)?)
    }

    fn write_tuned_checked(source: &Path, dest: &Path, heads: &[u8], checked: Checked) -> Result<(), String> {
        let Checked { mut manifest, encoder_metadata, tokenizer, .. } = checked;
        #[cfg(unix)]
        {
            encoder_metadata.require_owner_read("encoder/deberta.json")?;
            tokenizer.require_owner_read("spm.model")?;
        }
        write_export(dest, || {
            fs::create_dir(dest.join("encoder")).map_err(|e| e.to_string())?;
            encoder_metadata.write_copy(&dest.join("encoder/deberta.json")).map_err(|e| e.to_string())?;
            let weights = "encoder/weights.safetensors";
            fs::copy(source.join(weights), dest.join(weights)).map_err(|e| e.to_string())?;
            tokenizer.write_copy(&dest.join("spm.model")).map_err(|e| e.to_string())?;
            fs::write(dest.join("heads.safetensors"), heads).map_err(|e| e.to_string())?;
            manifest.heads_sha256 = digest(heads);
            let encoder = dest.join(ENCODER_SUBDIR);
            let bundle = source.join(CORE_BUNDLE_SUBDIR);
            let seal = source.join(ENCODER_SEAL_FILE);
            if bundle.try_exists().map_err(|e| e.to_string())? || seal.try_exists().map_err(|e| e.to_string())? {
                let dest_bundle = dest.join(CORE_BUNDLE_SUBDIR);
                let dest_seal = dest.join(ENCODER_SEAL_FILE);
                let bundle_weights = bundle.join("weights/model.safetensors");
                let native_weights = dest.join(weights);
                let shared_weights = same_file(&source.join(weights), &bundle_weights)
                    .unwrap_or(false)
                    .then_some((bundle_weights.as_path(), native_weights.as_path()));
                copy_dir_all(&bundle, &dest_bundle, shared_weights)?;
                fs::copy(seal, &dest_seal).map_err(|e| e.to_string())?;
                verify_sealed_core_bundle_files(&encoder, &dest_bundle, &dest_seal).map_err(|e| e.message)?;
            } else {
                PackageManifest::verify_weights(&encoder).map_err(|e| e.message)?;
            }
            let meta = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
            fs::write(dest.join("gliner.json"), meta).map_err(|e| e.to_string())
        })
    }

    /// Writes a package with tuned heads and a merged LoRA encoder.
    /// The destination must be new. On write failure, this attempts to remove
    /// the partial export and reports any cleanup error. Retry once the
    /// destination is absent. On Unix, the tokenizer keeps its source access bits
    /// and must grant owner read permission; the generated encoder manifest uses
    /// the process's normal file creation permissions.
    pub fn write_tuned_encoder(source: &Path, dest: &Path, heads: &[u8], encoder: &[u8]) -> Result<(), String> {
        Self::write_tuned_encoder_checked(dest, heads, encoder, Self::read_checked(source)?)
    }

    fn write_tuned_encoder_checked(dest: &Path, heads: &[u8], encoder: &[u8], checked: Checked) -> Result<(), String> {
        let Checked { mut manifest, encoder_metadata: encoder_meta, tokenizer, .. } = checked;
        #[cfg(unix)]
        tokenizer.require_owner_read("spm.model")?;
        let mut encoder_manifest: PackageManifest =
            serde_json::from_slice(&encoder_meta.bytes).map_err(|e| e.to_string())?;
        encoder_manifest.weights_sha256 = digest(encoder);
        let encoder_meta = serde_json::to_vec_pretty(&encoder_manifest).map_err(|e| e.to_string())?;
        write_export(dest, || {
            fs::create_dir(dest.join("encoder")).map_err(|e| e.to_string())?;
            tokenizer.write_copy(&dest.join("spm.model")).map_err(|e| e.to_string())?;
            fs::write(dest.join("encoder/deberta.json"), &encoder_meta).map_err(|e| e.to_string())?;
            fs::write(dest.join("encoder/weights.safetensors"), encoder).map_err(|e| e.to_string())?;
            fs::write(dest.join("heads.safetensors"), heads).map_err(|e| e.to_string())?;
            manifest.heads_sha256 = digest(heads);
            manifest.encoder_sha256 = digest(&encoder_meta);
            let meta = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
            fs::write(dest.join("gliner.json"), meta).map_err(|e| e.to_string())
        })
    }

    pub fn load(dir: &Path) -> Result<Model, String> {
        Self::load_checked(dir, Self::read_checked(dir)?)
    }

    fn load_checked(dir: &Path, checked: Checked) -> Result<Model, String> {
        let Checked { manifest: m, metadata: meta, encoder_metadata, heads, tokenizer } = checked;
        let (e, encoder) = PackageManifest::load_from_manifest(&dir.join(ENCODER_SUBDIR), &encoder_metadata.bytes)
            .map_err(|e| e.message)?;
        let checkpoint_sha256 = m.checkpoint_sha256(&e);
        let identity =
            turbo_analysis::ModelRef { id: e.source_repository, revision: e.source_revision, sha256: digest(&meta) };
        let mut model = Model::new(encoder, m.config, &heads, &tokenizer.bytes, identity)?;
        model.checkpoint_sha256 = Some(checkpoint_sha256);
        Ok(model)
    }
}

fn copy_dir_all(src: &Path, dst: &Path, shared_weights: Option<(&Path, &Path)>) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| e.to_string())?;
    for entry in fs::read_dir(src).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if entry.file_type().map_err(|e| e.to_string())?.is_dir() {
            copy_dir_all(&from, &to, shared_weights)?;
        } else if !shared_weights.is_some_and(|(bundle_weights, native_weights)| {
            from == bundle_weights && fs::hard_link(native_weights, &to).is_ok()
        }) {
            fs::copy(&from, &to).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
