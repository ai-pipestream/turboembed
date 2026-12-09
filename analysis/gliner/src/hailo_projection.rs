//! A calibration belongs to one compiled encoder and one set of source heads.
//! The sealed bundle lists the optional projection. Its digest contributes to
//! execution provenance while the original checkpoint remains the voter identity.
use turbo::bundle::{Bundle, sha256_hex};
use turbo::status::{Result, invalid};

pub(super) fn read(bundle: &Bundle, backend: &str, artifact: &str, heads: &[u8]) -> Result<Option<(Vec<u8>, bool)>> {
    if backend != "hailo" {
        return Ok(None);
    }
    if !bundle.manifest.files.iter().any(|f| f.path.starts_with("hailo/gliner-projections/")) {
        return Ok(None);
    }
    // The bundle carries calibrated projections, so running this encoder
    // without its own would silently use the uncalibrated projection.
    // Refuse instead of degrading.
    let prefix = format!("hailo/gliner-projections/{artifact}/");
    let stem = format!("{prefix}{}", sha256_hex(heads));
    let plain = format!("{stem}.safetensors");
    let centered = format!("{stem}.centered-v1.safetensors");
    let find = |path: &str| bundle.manifest.files.iter().find(|f| f.path == path);
    let (entry, use_centered) = match (find(&plain), find(&centered)) {
        (Some(f), None) => (f, false),
        (None, Some(f)) => (f, true),
        (Some(_), Some(_)) => {
            return Err(invalid("ambiguous GLiNER Hailo projection policies for this encoder and heads"));
        }
        (None, None) => {
            return Err(invalid("bundle carries GLiNER Hailo projections but none for this encoder and heads"));
        }
    };
    if entry.size > 256 << 20 {
        return Err(invalid("GLiNER Hailo projection exceeds the head size limit"));
    }
    bundle.read_verified(&entry.path).map(|bytes| Some((bytes, use_centered)))
}
