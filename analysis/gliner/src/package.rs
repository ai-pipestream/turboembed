use crate::{Config, Model};
use serde::{Deserialize, Serialize};
use std::{fs, io::Read, path::Path};
use turbo::bundle::{BundleSnapshot, VerifiedWeights};
use turbo::deberta::package::{
    CORE_BUNDLE_SUBDIR, ENCODER_SEAL_FILE, ENCODER_SUBDIR, PackageManifest, digest, prepare_core_bundle_from_manifest,
    verify_sealed_core_bundle_files,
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
struct Checked {
    manifest: Manifest,
    metadata: Vec<u8>,
    encoder_metadata: Vec<u8>,
    heads: Vec<u8>,
    tokenizer: Vec<u8>,
}

struct PreparedPackage {
    config: Config,
    heads: Vec<u8>,
    tokenizer: Vec<u8>,
    identity: turbo_analysis::ModelRef,
    core: BundleSnapshot,
    verified: Option<VerifiedWeights>,
}

impl PreparedPackage {
    fn open(self, options: &EncoderOptions) -> Result<Model, Error> {
        Model::open_from_snapshot(
            &self.core,
            options,
            self.config,
            &self.heads,
            &self.tokenizer,
            self.identity,
            self.verified,
        )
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
            prepare_core_bundle_from_manifest(&dir.join(ENCODER_SUBDIR), &encoder_metadata, bundle, seal)?;
        let identity = turbo_analysis::ModelRef {
            id: e.source_repository,
            revision: e.source_revision,
            sha256: digest(format!("{}:{}", digest(&meta), core.bundle().manifest_sha256).as_bytes()),
        };
        Ok(PreparedPackage { config: m.config, heads, tokenizer, identity, core, verified })
    }

    /// Read the package metadata, heads and tokenizer and check their digests.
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
        Ok(Checked { manifest: m, metadata: meta, encoder_metadata: enc_meta, heads, tokenizer })
    }

    /// Before publishing tuned heads in a new directory, verifies copied weights and any embedded bundle/seal pair.
    /// Both are required if either is present. On failure, attempts cleanup and reports removal errors.
    pub fn write_tuned(source: &Path, dest: &Path, heads: &[u8]) -> Result<(), String> {
        Self::write_tuned_checked(source, dest, heads, Self::read_checked(source)?)
    }

    fn write_tuned_checked(source: &Path, dest: &Path, heads: &[u8], checked: Checked) -> Result<(), String> {
        let Checked { mut manifest, encoder_metadata, tokenizer, .. } = checked;
        write_export(dest, || {
            fs::create_dir(dest.join("encoder")).map_err(|e| e.to_string())?;
            fs::write(dest.join("encoder/deberta.json"), encoder_metadata).map_err(|e| e.to_string())?;
            let weights = "encoder/weights.safetensors";
            fs::copy(source.join(weights), dest.join(weights)).map_err(|e| e.to_string())?;
            fs::write(dest.join("spm.model"), tokenizer).map_err(|e| e.to_string())?;
            fs::write(dest.join("heads.safetensors"), heads).map_err(|e| e.to_string())?;
            manifest.heads_sha256 = digest(heads);
            let encoder = dest.join(ENCODER_SUBDIR);
            let bundle = source.join(CORE_BUNDLE_SUBDIR);
            let seal = source.join(ENCODER_SEAL_FILE);
            if bundle.try_exists().map_err(|e| e.to_string())? || seal.try_exists().map_err(|e| e.to_string())? {
                let dest_bundle = dest.join(CORE_BUNDLE_SUBDIR);
                let dest_seal = dest.join(ENCODER_SEAL_FILE);
                copy_dir_all(&bundle, &dest_bundle)?;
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
    /// destination is absent.
    pub fn write_tuned_encoder(source: &Path, dest: &Path, heads: &[u8], encoder: &[u8]) -> Result<(), String> {
        Self::write_tuned_encoder_checked(dest, heads, encoder, Self::read_checked(source)?)
    }

    fn write_tuned_encoder_checked(dest: &Path, heads: &[u8], encoder: &[u8], checked: Checked) -> Result<(), String> {
        let Checked { mut manifest, encoder_metadata: encoder_meta, tokenizer, .. } = checked;
        let mut encoder_manifest: PackageManifest = serde_json::from_slice(&encoder_meta).map_err(|e| e.to_string())?;
        encoder_manifest.weights_sha256 = digest(encoder);
        let encoder_meta = serde_json::to_vec_pretty(&encoder_manifest).map_err(|e| e.to_string())?;
        write_export(dest, || {
            fs::create_dir(dest.join("encoder")).map_err(|e| e.to_string())?;
            fs::write(dest.join("spm.model"), tokenizer).map_err(|e| e.to_string())?;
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
        let (e, encoder) =
            PackageManifest::load_from_manifest(&dir.join(ENCODER_SUBDIR), &encoder_metadata).map_err(|e| e.message)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Decode, ExtractionSchema};
    use turbo_scratch::Scratch;

    fn fixture(tag: &str) -> Scratch {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let source = root.join("testdata/tiny-deberta-bundle");
        let pkg = Scratch::at(std::env::temp_dir().join(format!("turbo-gliner-{tag}-{}", std::process::id())));
        fs::create_dir_all(&pkg).unwrap();
        let weights = fs::read(source.join("weights/model.safetensors")).unwrap();
        let heads = include_bytes!("../tests/fixtures/heads.safetensors");
        let spm = fs::read(root.join("testdata/sentencepiece/unigram-identity.model")).unwrap();
        let config = turbo::deberta::Config {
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
        let provenance = ("turboembed/tiny-deberta", "0000000000000000000000000000000000000001", "Apache-2.0");
        turbo_bundle::deberta::write_package(config.clone(), &weights, "", provenance, &pkg.join(ENCODER_SUBDIR))
            .unwrap();
        turbo_bundle::deberta::write_core_bundle(&config, &weights, &spm, provenance, &pkg).unwrap();
        let manifest = Manifest {
            version: 1,
            config: Config {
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
            },
            encoder_sha256: digest(&fs::read(pkg.join(ENCODER_SUBDIR).join("deberta.json")).unwrap()),
            heads_sha256: digest(heads),
            tokenizer_sha256: digest(&spm),
        };
        fs::write(pkg.join("gliner.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
        fs::write(pkg.join("heads.safetensors"), heads).unwrap();
        fs::write(pkg.join("spm.model"), spm).unwrap();
        pkg
    }

    #[test]
    fn heads_export_can_retry_after_copy_error() {
        let source = fixture("retry-export");
        let dest = source.join("export");
        let weights = source.join("encoder/weights.safetensors");
        let backup = weights.with_extension("backup");
        let heads = fs::read(source.join("heads.safetensors")).unwrap();
        fs::rename(&weights, &backup).unwrap();

        assert!(Manifest::write_tuned(&source, &dest, &heads).is_err());
        assert!(!dest.exists());

        fs::rename(backup, weights).unwrap();
        Manifest::write_tuned(&source, &dest, &heads).unwrap();
        let marker = dest.join("keep");
        fs::write(&marker, b"existing").unwrap();
        assert!(Manifest::write_tuned(&source, &dest, &heads).is_err());
        assert_eq!(fs::read(marker).unwrap(), b"existing");
        Manifest::load(&dest).unwrap();
    }

    #[test]
    fn write_error_reports_failed_cleanup() {
        let source = fixture("cleanup-error");
        let dest = source.join("export");
        let error = write_export(&dest, || {
            fs::remove_dir(&dest).unwrap();
            fs::write(&dest, b"replacement").unwrap();
            Err("injected write failure".into())
        })
        .unwrap_err();

        assert!(error.contains("injected write failure"), "{error}");
        assert!(error.contains("cleanup failed"), "{error}");
        assert!(error.contains(&dest.display().to_string()), "{error}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn merged_export_can_retry_after_write_error() {
        const SOURCE: &str = "TURBO_TEST_GLINER_LIMITED_EXPORT_SOURCE";
        if let Some(source) = std::env::var_os(SOURCE) {
            let source = Path::new(&source);
            let heads = fs::read(source.join("heads.safetensors")).unwrap();
            let weights = fs::read(source.join("encoder/weights.safetensors")).unwrap();
            let error = Manifest::write_tuned_encoder(source, &source.join("export"), &heads, &weights).unwrap_err();
            let too_large = std::io::Error::from_raw_os_error(27); // Linux EFBIG.
            assert_eq!(error, too_large.to_string());
            return;
        }

        let source = fixture("retry-merged-export");
        let dest = source.join("export");
        let heads = fs::read(source.join("heads.safetensors")).unwrap();
        let weights = fs::read(source.join("encoder/weights.safetensors")).unwrap();
        // Cap file sizes only in the child. The tokenizer and manifest fit, but the weights do not.
        let limit = 64 * 1024;
        for small_file in ["spm.model", "encoder/deberta.json"] {
            assert!(fs::metadata(source.join(small_file)).unwrap().len() < limit);
        }
        assert!(weights.len() as u64 > limit);
        let child = std::process::Command::new("/bin/sh")
            .args(["-c", r#"trap '' XFSZ && ulimit -f 128 && exec "$@""#, "sh"])
            .arg(std::env::current_exe().unwrap())
            .args(["--exact", "package::tests::merged_export_can_retry_after_write_error"])
            .env(SOURCE, source.path())
            .output()
            .unwrap();
        assert!(
            child.status.success(),
            "{}{}",
            String::from_utf8_lossy(&child.stdout),
            String::from_utf8_lossy(&child.stderr)
        );
        assert!(String::from_utf8_lossy(&child.stdout).contains("1 passed"));
        assert!(!dest.exists());

        Manifest::write_tuned_encoder(&source, &dest, &heads, &weights).unwrap();
        let marker = dest.join("keep");
        fs::write(&marker, b"existing").unwrap();
        assert!(Manifest::write_tuned_encoder(&source, &dest, &heads, &weights).is_err());
        assert_eq!(fs::read(marker).unwrap(), b"existing");
        Manifest::load(&dest).unwrap();
    }

    #[test]
    fn heads_export_rejects_altered_encoder_files() {
        let source = fixture("altered-encoder");
        let weights = source.join("encoder/weights.safetensors");
        let original = fs::read(&weights).unwrap();
        let heads = fs::read(source.join("heads.safetensors")).unwrap();
        fs::write(&weights, b"altered weights").unwrap();

        let dest = source.join("bad-weights");
        let error = Manifest::write_tuned(&source, &dest, &heads).unwrap_err();
        assert!(!dest.exists());
        assert!(error.contains("weights SHA-256 mismatch"), "{error}");

        fs::remove_dir_all(source.join(CORE_BUNDLE_SUBDIR)).unwrap();
        let seal = source.join(ENCODER_SEAL_FILE);
        fs::remove_file(&seal).unwrap();
        let error = Manifest::write_tuned(&source, &source.join("bad-native"), &heads).unwrap_err();
        assert!(error.contains("weights SHA-256 mismatch"), "{error}");

        fs::write(weights, original).unwrap();
        Manifest::write_tuned(&source, &source.join("native"), &heads).unwrap();
        Manifest::load(&source.join("native")).unwrap();

        let source = fixture("altered-seal");
        fs::write(source.join(ENCODER_SEAL_FILE), b"invalid seal").unwrap();

        let error = Manifest::write_tuned(&source, &source.join("bad-seal"), &heads).unwrap_err();
        assert!(error.contains("encoder-seal.json"), "{error}");
    }

    #[test]
    fn heads_export_rejects_corrupt_embedded_tokenizer_and_can_retry() {
        let source = fixture("corrupt-bundle-tokenizer");
        let dest = source.join("export");
        let tokenizer = source.join(CORE_BUNDLE_SUBDIR).join("spm.model");
        let original = fs::read(&tokenizer).unwrap();
        let mut corrupt = original.clone();
        corrupt[0] ^= 1;
        fs::write(&tokenizer, corrupt).unwrap();
        let heads = fs::read(source.join("heads.safetensors")).unwrap();

        let error = Manifest::write_tuned(&source, &dest, &heads).unwrap_err();
        assert!(error.contains("spm.model: SHA-256"), "{error}");
        assert!(!dest.exists());

        fs::write(tokenizer, original).unwrap();
        Manifest::write_tuned(&source, &dest, &heads).unwrap();
        turbo_bundle::gliner::verify_package(&dest).unwrap();
    }

    #[test]
    fn heads_export_uses_checked_encoder_manifest_and_tokenizer() {
        let source = fixture("heads-export");
        let dest = source.join("export");
        let checked = Manifest::read_checked(&source).unwrap();
        let native = checked.encoder_metadata.clone();
        let tokenizer = checked.tokenizer.clone();
        let heads = checked.heads.clone();
        fs::write(source.join("encoder/deberta.json"), b"changed manifest").unwrap();
        fs::write(source.join("spm.model"), b"changed tokenizer").unwrap();

        Manifest::write_tuned_checked(&source, &dest, &heads, checked).unwrap();

        assert_eq!(fs::read(dest.join("encoder/deberta.json")).unwrap(), native);
        assert_eq!(fs::read(dest.join("spm.model")).unwrap(), tokenizer);
        Manifest::load(&dest).unwrap();
        Manifest::open_package_on(&dest, &EncoderOptions::default()).unwrap();
    }

    #[test]
    fn merged_encoder_export_uses_checked_tokenizer() {
        let source = fixture("merged-export");
        let dest = source.join("export");
        let checked = Manifest::read_checked(&source).unwrap();
        let tokenizer = checked.tokenizer.clone();
        let heads = checked.heads.clone();
        let weights = fs::read(source.join("encoder/weights.safetensors")).unwrap();
        fs::write(source.join("spm.model"), b"changed tokenizer").unwrap();

        Manifest::write_tuned_encoder_checked(&dest, &heads, &weights, checked).unwrap();

        assert_eq!(fs::read(dest.join("spm.model")).unwrap(), tokenizer);
        Manifest::load(&dest).unwrap();
    }

    #[test]
    fn checked_package_keeps_manifest_for_identity_and_model() {
        let pkg = fixture("snapshot");
        let options = EncoderOptions { device: turbo_analysis_embed::Device::Cpu, ..Default::default() };
        let reference = Manifest::open_package_on(&pkg, &options).unwrap();
        let native_reference = Manifest::load(&pkg).unwrap();
        let native_checked = Manifest::read_checked(&pkg).unwrap();
        let sealed_checked = Manifest::read_checked(&pkg).unwrap();
        let external_checked = Manifest::read_checked(&pkg).unwrap();
        let native_path = pkg.join(ENCODER_SUBDIR).join("deberta.json");
        let native_bytes = fs::read(&native_path).unwrap();
        let mut native: PackageManifest = serde_json::from_slice(&native_bytes).unwrap();
        native.source_revision = "2".repeat(40);
        fs::write(&native_path, serde_json::to_vec(&native).unwrap()).unwrap();

        let native = Manifest::load_checked(&pkg, native_checked).unwrap();
        assert_eq!(native.identity(), native_reference.identity());
        let core = pkg.join(CORE_BUNDLE_SUBDIR);
        let seal = pkg.join(ENCODER_SEAL_FILE);
        let sealed = Manifest::prepare_checked(&pkg, &core, Some(&seal), sealed_checked)
            .and_then(|package| package.open(&options))
            .unwrap();
        let external = Manifest::prepare_checked(&pkg, &core, None, external_checked)
            .and_then(|package| package.open(&options))
            .unwrap();
        assert_eq!(sealed.identity(), reference.identity());
        assert_eq!(external.identity(), reference.identity());
        assert!(Manifest::load(&pkg).is_err());
        assert!(Manifest::open_package_on(&pkg, &options).is_err());
        fs::write(&native_path, native_bytes).unwrap();
        let core = pkg.join(CORE_BUNDLE_SUBDIR);
        let prepared = Manifest::prepare(&pkg, &core, Some(&pkg.join(ENCODER_SEAL_FILE))).unwrap();
        let path = core.join("manifest.json");
        let mut replacement: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        replacement["artifacts"][0]["backends"] = serde_json::json!(["cuda"]);
        fs::write(path, serde_json::to_vec(&replacement).unwrap()).unwrap();
        let loaded = prepared.open(&options).unwrap();
        assert_eq!(loaded.identity(), reference.identity());

        let schema = ExtractionSchema::new(vec!["person".into(), "location".into()], 0.0, Decode::Flat).unwrap();
        let packed = reference.pack(&["Alice", "visited", "Paris"], &schema).unwrap();
        let expected = reference.states(&packed, &schema).unwrap();
        assert!(!expected.is_empty());
        assert_eq!(loaded.states(&packed, &schema).unwrap(), expected);
        assert_eq!(sealed.states(&packed, &schema).unwrap(), expected);
        assert_eq!(external.states(&packed, &schema).unwrap(), expected);
        assert_eq!(native.states(&packed, &schema).unwrap(), native_reference.states(&packed, &schema).unwrap());
    }
}
