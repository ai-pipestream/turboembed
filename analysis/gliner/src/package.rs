use crate::{Config, Model};
use serde::{Deserialize, Serialize};
use std::{fs, io::Read, path::Path};
use turbo::deberta::package::{
    CORE_BUNDLE_SUBDIR, ENCODER_SEAL_FILE, ENCODER_SUBDIR, PackageManifest, digest, verify_core_bundle,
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
    let f = fs::File::open(path).map_err(|e| e.to_string())?;
    if f.metadata().map_err(|e| e.to_string())?.len() > limit {
        return Err("gliner package byte limit exceeded".into());
    }
    let mut b = Vec::new();
    f.take(limit.saturating_add(1)).read_to_end(&mut b).map_err(|e| e.to_string())?;
    if b.len() as u64 > limit {
        return Err("gliner package byte limit exceeded".into());
    }
    Ok(b)
}
/// What `read_checked` returns: the manifest, its bytes, the heads and
/// the tokenizer.
type Checked = (Manifest, Vec<u8>, Vec<u8>, Vec<u8>);

impl Manifest {
    /// Load the package from a single directory, using its embedded sealed
    /// core encoder bundle (`encoder-bundle/`) on the device `options` names.
    pub fn open_package_on(dir: &Path, options: &EncoderOptions) -> Result<Model, Error> {
        Self::open_on_status(dir, &dir.join(CORE_BUNDLE_SUBDIR), Some(&dir.join(ENCODER_SEAL_FILE)), options)
    }

    /// The package's heads and tokenizer over its encoder as the
    /// FAMILY_DEBERTA_V2 core bundle at `bundle`, on the device `options`
    /// names, through the backend table (Model::open_on). The package's
    /// manifests are checked as `load` checks them, and the bundle's weights
    /// must be the package encoder's, tensor for tensor. The comparison
    /// stands in for the native file's `weights_sha256`, which is not hashed
    /// here.
    pub fn open_on(dir: &Path, bundle: &Path, options: &EncoderOptions) -> Result<Model, String> {
        Self::open_on_status(dir, bundle, None, options).map_err(|e| e.to_string())
    }

    fn open_on_status(
        dir: &Path,
        bundle: &Path,
        seal: Option<&Path>,
        options: &EncoderOptions,
    ) -> Result<Model, Error> {
        let (m, meta, heads, tokenizer) = Self::read_checked(dir).map_err(invalid)?;
        // A sealed package checks the native digest through its seal. Without
        // one, the tensor comparison covers the weights the bundle runs.
        let (e, core) = verify_core_bundle(&dir.join(ENCODER_SUBDIR), bundle, seal, false)?;
        let identity = turbo_analysis::ModelRef {
            id: e.source_repository,
            revision: e.source_revision,
            sha256: digest(format!("{}:{}", digest(&meta), core.manifest_sha256).as_bytes()),
        };
        Model::open_on_status(bundle, options, m.config, &heads, &tokenizer, identity)
    }

    /// gliner.json, its bytes, the heads and the tokenizer, every digest
    /// checked.
    fn read_checked(dir: &Path) -> Result<Checked, String> {
        let meta = read(&dir.join("gliner.json"), 65536)?;
        let m: Self = serde_json::from_slice(&meta).map_err(|e| e.to_string())?;
        if m.version != 1 {
            return Err("gliner unsupported package version".into());
        }
        let enc_meta = read(&dir.join("encoder/deberta.json"), 65536)?;
        let heads = read(&dir.join("heads.safetensors"), 256 << 20)?;
        let tokenizer = read(&dir.join("spm.model"), 16 << 20)?;
        if digest(&enc_meta) != m.encoder_sha256
            || digest(&heads) != m.heads_sha256
            || digest(&tokenizer) != m.tokenizer_sha256
        {
            return Err("gliner package SHA-256 mismatch".into());
        }
        Ok((m, meta, heads, tokenizer))
    }

    /// Writes a package with the original encoder and tokenizer and tuned heads.
    pub fn write_tuned(source: &Path, dest: &Path, heads: &[u8]) -> Result<(), String> {
        let (mut manifest, _, _, _) = Self::read_checked(source)?;
        fs::create_dir(dest).map_err(|e| e.to_string())?;
        fs::create_dir(dest.join("encoder")).map_err(|e| e.to_string())?;
        for file in ["encoder/deberta.json", "encoder/weights.safetensors", "spm.model"] {
            fs::copy(source.join(file), dest.join(file)).map_err(|e| e.to_string())?;
        }
        fs::write(dest.join("heads.safetensors"), heads).map_err(|e| e.to_string())?;
        manifest.heads_sha256 = digest(heads);
        let meta = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
        fs::write(dest.join("gliner.json"), meta).map_err(|e| e.to_string())?;
        if source.join(CORE_BUNDLE_SUBDIR).is_dir() {
            copy_dir_all(&source.join(CORE_BUNDLE_SUBDIR), &dest.join(CORE_BUNDLE_SUBDIR))?;
            if source.join(ENCODER_SEAL_FILE).is_file() {
                fs::copy(source.join(ENCODER_SEAL_FILE), dest.join(ENCODER_SEAL_FILE)).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// Writes a package with tuned heads and a merged LoRA encoder.
    pub fn write_tuned_encoder(source: &Path, dest: &Path, heads: &[u8], encoder: &[u8]) -> Result<(), String> {
        let (mut manifest, _, _, _) = Self::read_checked(source)?;
        let encoder_meta = read(&source.join("encoder/deberta.json"), 65536)?;
        let mut encoder_manifest: PackageManifest = serde_json::from_slice(&encoder_meta).map_err(|e| e.to_string())?;
        encoder_manifest.weights_sha256 = digest(encoder);
        let encoder_meta = serde_json::to_vec_pretty(&encoder_manifest).map_err(|e| e.to_string())?;
        fs::create_dir(dest).map_err(|e| e.to_string())?;
        fs::create_dir(dest.join("encoder")).map_err(|e| e.to_string())?;
        fs::copy(source.join("spm.model"), dest.join("spm.model")).map_err(|e| e.to_string())?;
        fs::write(dest.join("encoder/deberta.json"), &encoder_meta).map_err(|e| e.to_string())?;
        fs::write(dest.join("encoder/weights.safetensors"), encoder).map_err(|e| e.to_string())?;
        fs::write(dest.join("heads.safetensors"), heads).map_err(|e| e.to_string())?;
        manifest.heads_sha256 = digest(heads);
        manifest.encoder_sha256 = digest(&encoder_meta);
        let meta = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
        fs::write(dest.join("gliner.json"), meta).map_err(|e| e.to_string())
    }

    pub fn load(dir: &Path) -> Result<Model, String> {
        let (m, meta, heads, tokenizer) = Self::read_checked(dir)?;
        let (e, encoder) = PackageManifest::load(&dir.join("encoder")).map_err(|e| e.message)?;
        let identity =
            turbo_analysis::ModelRef { id: e.source_repository, revision: e.source_revision, sha256: digest(&meta) };
        Model::new(encoder, m.config, &heads, &tokenizer, identity)
    }
}

fn copy_dir_all(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| e.to_string())?;
    for entry in fs::read_dir(src).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if entry.file_type().map_err(|e| e.to_string())?.is_dir() {
            copy_dir_all(&from, &to)?;
        } else {
            fs::copy(&from, &to).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}
