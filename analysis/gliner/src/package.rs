mod source_file;

use crate::{Config, Model};
use serde::{Deserialize, Serialize};
use source_file::SourceFile;
use std::{fs, path::Path};
use turbo::bundle::{BundleSnapshot, VerifiedWeights};
use turbo::deberta::package::{
    CORE_BUNDLE_SUBDIR, ENCODER_SEAL_FILE, ENCODER_SUBDIR, PackageManifest, digest, prepare_core_bundle_from_manifest,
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
            prepare_core_bundle_from_manifest(&dir.join(ENCODER_SUBDIR), &encoder_metadata.bytes, bundle, seal)?;
        let identity = turbo_analysis::ModelRef {
            id: e.source_repository,
            revision: e.source_revision,
            sha256: digest(format!("{}:{}", digest(&meta), core.bundle().manifest_sha256).as_bytes()),
        };
        Ok(PreparedPackage { config: m.config, heads, tokenizer: tokenizer.bytes, identity, core, verified })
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

    /// Writes a package with the original encoder and tokenizer and tuned heads.
    ///
    /// On Unix, the exported tokenizer and encoder manifest keep their source access bits.
    /// If either mode lacks owner read permission, the export fails before creating the
    /// destination. Each copied file is owned by the exporting user.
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
        fs::create_dir(dest).map_err(|e| e.to_string())?;
        fs::create_dir(dest.join("encoder")).map_err(|e| e.to_string())?;
        encoder_metadata.write_copy(&dest.join("encoder/deberta.json")).map_err(|e| e.to_string())?;
        let weights = "encoder/weights.safetensors";
        fs::copy(source.join(weights), dest.join(weights)).map_err(|e| e.to_string())?;
        tokenizer.write_copy(&dest.join("spm.model")).map_err(|e| e.to_string())?;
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
    ///
    /// On Unix, the exported tokenizer keeps its source access bits. Its mode must grant
    /// owner read permission or the export fails before creating the destination. The
    /// encoder manifest is generated with the process's normal file creation permissions.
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
        fs::create_dir(dest).map_err(|e| e.to_string())?;
        fs::create_dir(dest.join("encoder")).map_err(|e| e.to_string())?;
        tokenizer.write_copy(&dest.join("spm.model")).map_err(|e| e.to_string())?;
        fs::write(dest.join("encoder/deberta.json"), &encoder_meta).map_err(|e| e.to_string())?;
        fs::write(dest.join("encoder/weights.safetensors"), encoder).map_err(|e| e.to_string())?;
        fs::write(dest.join("heads.safetensors"), heads).map_err(|e| e.to_string())?;
        manifest.heads_sha256 = digest(heads);
        manifest.encoder_sha256 = digest(&encoder_meta);
        let meta = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
        fs::write(dest.join("gliner.json"), meta).map_err(|e| e.to_string())
    }

    pub fn load(dir: &Path) -> Result<Model, String> {
        Self::load_checked(dir, Self::read_checked(dir)?)
    }

    fn load_checked(dir: &Path, checked: Checked) -> Result<Model, String> {
        let Checked { manifest: m, metadata: meta, encoder_metadata, heads, tokenizer } = checked;
        let (e, encoder) = PackageManifest::load_from_manifest(&dir.join(ENCODER_SUBDIR), &encoder_metadata.bytes)
            .map_err(|e| e.message)?;
        let identity =
            turbo_analysis::ModelRef { id: e.source_repository, revision: e.source_revision, sha256: digest(&meta) };
        Model::new(encoder, m.config, &heads, &tokenizer.bytes, identity)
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
    fn heads_export_uses_checked_encoder_manifest_and_tokenizer() {
        let source = fixture("heads-export");
        let dest = source.join("export");
        let checked = Manifest::read_checked(&source).unwrap();
        let native = checked.encoder_metadata.bytes.clone();
        let tokenizer = checked.tokenizer.bytes.clone();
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
        let tokenizer = checked.tokenizer.bytes.clone();
        let heads = checked.heads.clone();
        let weights = fs::read(source.join("encoder/weights.safetensors")).unwrap();
        fs::write(source.join("spm.model"), b"changed tokenizer").unwrap();

        Manifest::write_tuned_encoder_checked(&dest, &heads, &weights, checked).unwrap();

        assert_eq!(fs::read(dest.join("spm.model")).unwrap(), tokenizer);
        Manifest::load(&dest).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn tuned_exports_reject_modes_without_owner_read() {
        let source = fixture("export-owner-read");
        let dest = source.join("export");
        let mut checked = Manifest::read_checked(&source).unwrap();
        let heads = checked.heads.clone();
        let weights = fs::read(source.join("encoder/weights.safetensors")).unwrap();

        // Model a readable source owned by another user without requiring a second UID.
        checked.tokenizer.set_test_access_mode(0o040);
        let error = Manifest::write_tuned_checked(&source, &dest, &heads, checked).unwrap_err();
        assert!(error.contains("spm.model"), "{error}");
        assert!(!dest.exists());

        let mut checked = Manifest::read_checked(&source).unwrap();
        checked.tokenizer.set_test_access_mode(0o040);
        let error = Manifest::write_tuned_encoder_checked(&dest, &heads, &weights, checked).unwrap_err();
        assert!(error.contains("spm.model"), "{error}");
        assert!(!dest.exists());

        let mut checked = Manifest::read_checked(&source).unwrap();
        checked.encoder_metadata.set_test_access_mode(0o040);
        let error = Manifest::write_tuned_checked(&source, &dest, &heads, checked).unwrap_err();
        assert!(error.contains("encoder/deberta.json"), "{error}");
        assert!(!dest.exists());
    }

    #[cfg(unix)]
    #[test]
    fn tuned_exports_preserve_source_access_modes_and_bytes() {
        use std::os::unix::fs::PermissionsExt;

        let source = fixture("export-modes");
        let spm = "spm.model";
        let enc = "encoder/deberta.json";
        fs::set_permissions(source.join(spm), fs::Permissions::from_mode(0o400)).unwrap();
        fs::set_permissions(source.join(enc), fs::Permissions::from_mode(0o440)).unwrap();
        let heads = fs::read(source.join("heads.safetensors")).unwrap();
        let weights = fs::read(source.join("encoder/weights.safetensors")).unwrap();
        let tuned = source.join("heads-only");
        let merged = source.join("merged");
        Manifest::write_tuned(&source, &tuned, &heads).unwrap();
        Manifest::write_tuned_encoder(&source, &merged, &heads, &weights).unwrap();

        for (dest, file) in [(&tuned, enc), (&tuned, spm), (&merged, spm)] {
            let original = source.join(file);
            let exported = dest.join(file);
            assert_eq!(fs::read(&exported).unwrap(), fs::read(&original).unwrap());
            let mode = |p| fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(exported), mode(original), "{file} in {}", dest.display());
        }
        let cpu = EncoderOptions { device: turbo_analysis_embed::Device::Cpu, ..Default::default() };
        let sealed = Manifest::open_package_on(&tuned, &cpu).unwrap();
        let external = Manifest::open_on(&merged, &source.join(CORE_BUNDLE_SUBDIR), &cpu).unwrap();
        assert_eq!(sealed.execution().unwrap().backend, "cpu");
        assert_eq!(external.execution().unwrap().backend, "cpu");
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
