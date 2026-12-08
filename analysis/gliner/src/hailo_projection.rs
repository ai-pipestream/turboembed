//! A calibration belongs to one compiled encoder and one set of source heads.
//! The sealed bundle lists the optional projection. Its digest contributes to
//! execution provenance while the original checkpoint remains the voter identity.
use turbo::bundle::{Bundle, sha256_hex};
use turbo::status::{Result, invalid};

pub(super) fn read(bundle: &Bundle, backend: &str, artifact: &str, heads: &[u8]) -> Result<Option<Vec<u8>>> {
    if backend != "hailo" {
        return Ok(None);
    }
    let prefix = format!("hailo/gliner-projections/{artifact}/");
    if !bundle.manifest.files.iter().any(|f| f.path.starts_with(&prefix)) {
        return Ok(None);
    }
    let path = format!("{prefix}{}.safetensors", sha256_hex(heads));
    let Some(entry) = bundle.manifest.files.iter().find(|f| f.path == path) else {
        return Ok(None);
    };
    if entry.size > 256 << 20 {
        return Err(invalid("GLiNER Hailo projection exceeds the head size limit"));
    }
    bundle.read_verified(&path).map(Some)
}
