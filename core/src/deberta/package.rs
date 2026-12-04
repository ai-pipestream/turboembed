use super::{Config, Encoder};
use crate::status::{Result, invalid};
use serde::{Deserialize, Serialize};
use std::{fs, io::Read, path::Path};

pub use super::seal::{
    CORE_BUNDLE_SUBDIR, ENCODER_SEAL_FILE, ENCODER_SUBDIR, EncoderBundleSeal, SealedArtifact, build_seal,
    prepare_core_bundle, prepare_core_bundle_from_manifest, verify_core_bundle, verify_sealed_core_bundle_files,
    write_package_seal,
};

/// A separate, versioned encoder package for the Rust extraction API.
/// This is not a general libturbo session manifest.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackageManifest {
    pub version: u32,
    pub config: Config,
    pub source_repository: String,
    pub source_revision: String,
    pub source_license: String,
    pub weights_sha256: String,
}
impl PackageManifest {
    pub fn check(&self) -> Result<()> {
        self.config.check()?;
        if self.version != 1
            || self.source_repository.is_empty()
            || self.source_repository.len() > 512
            || self.source_license.is_empty()
            || self.source_license.len() > 128
            || !hex(&self.source_revision, 40)
            || !hex(&self.weights_sha256, 64)
        {
            return Err(invalid("deberta package version/source/digest invalid"));
        }
        Ok(())
    }
    pub fn load(directory: &Path) -> Result<(Self, Encoder)> {
        let manifest = read_limited(&directory.join("deberta.json"), MAX_MANIFEST_BYTES)?;
        Self::load_from_manifest(directory, &manifest)
    }

    /// Load the weights from `directory` using the supplied DeBERTa manifest bytes.
    /// Validate the manifest and the weights digest before constructing the encoder.
    pub fn load_from_manifest(directory: &Path, manifest: &[u8]) -> Result<(Self, Encoder)> {
        let meta = Self::parse(manifest)?;
        let weights = meta.read_verified_weights(directory)?;
        let encoder = Encoder::from_safetensors(meta.config.clone(), &weights)?;
        Ok((meta, encoder))
    }

    /// Verify the native weights against the manifest in the same directory.
    pub fn verify_weights(directory: &Path) -> Result<()> {
        let manifest = read_limited(&directory.join("deberta.json"), MAX_MANIFEST_BYTES)?;
        Self::parse(&manifest)?.read_verified_weights(directory).map(drop)
    }

    fn read_verified_weights(&self, directory: &Path) -> Result<Vec<u8>> {
        let weights = read_limited(&directory.join("weights.safetensors"), MAX_WEIGHT_BYTES)?;
        if digest(&weights) != self.weights_sha256 {
            return Err(invalid("deberta weights SHA-256 mismatch"));
        }
        Ok(weights)
    }

    pub(super) fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() as u64 > MAX_MANIFEST_BYTES {
            return Err(invalid("deberta package byte limit exceeded"));
        }
        let meta: Self = serde_json::from_slice(bytes).map_err(|e| invalid(format!("deberta manifest: {e}")))?;
        meta.check()?;
        Ok(meta)
    }
}

pub const MAX_MANIFEST_BYTES: u64 = 65536;
pub const MAX_WEIGHT_BYTES: u64 = 2_147_483_648;
pub fn digest(bytes: &[u8]) -> String {
    turbo_sha256::sha256(bytes).to_hex()
}
fn hex(s: &str, n: usize) -> bool {
    s.len() == n && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
pub(super) fn read_limited(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let f = fs::File::open(path).map_err(|e| invalid(format!("deberta package read: {e}")))?;
    let n = f.metadata().map_err(|e| invalid(e.to_string()))?.len();
    if n > limit {
        return Err(invalid("deberta package byte limit exceeded"));
    }
    let mut data = Vec::new();
    data.try_reserve_exact(n as usize).map_err(|_| invalid("deberta package allocation failed"))?;
    f.take(limit + 1).read_to_end(&mut data).map_err(|e| invalid(e.to_string()))?;
    if data.len() as u64 > limit {
        return Err(invalid("deberta package byte limit exceeded"));
    }
    Ok(data)
}

/// Whether `a` and `b` name the same file, as a hard link does. A sealed
/// package may keep one weights file for both `encoder/` and its bundle, and
/// loaders then read it once.
pub fn same_file(a: &Path, b: &Path) -> std::io::Result<bool> {
    Ok(one_file(&fs::metadata(a)?, &fs::metadata(b)?))
}

/// Whether two metadata records describe one file. Always false where the
/// platform cannot tell.
pub(super) fn one_file(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        a.dev() == b.dev() && a.ino() == b.ino()
    }
    #[cfg(not(unix))]
    {
        let _ = (a, b);
        false
    }
}
