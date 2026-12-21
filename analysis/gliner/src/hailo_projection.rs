//! A calibration belongs to one compiled encoder and one set of source heads.
//! The sealed bundle lists the optional projection. Its digest contributes to
//! execution provenance while the original checkpoint remains the voter identity.
use turbo::bundle::{Bundle, sha256_hex};
use turbo::status::{Result, invalid};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WindowPolicy {
    Direct,
    Centered,
    ConfirmTies,
}

pub(super) fn read(
    bundle: &Bundle,
    backend: &str,
    artifact: &str,
    heads: &[u8],
) -> Result<Option<(Vec<u8>, WindowPolicy)>> {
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
    let confirm = format!("{stem}.centered-confirm-v2.safetensors");
    let mut matches =
        [(plain, WindowPolicy::Direct), (centered, WindowPolicy::Centered), (confirm, WindowPolicy::ConfirmTies)]
            .into_iter()
            .filter_map(|(p, policy)| find(&p).map(|f| (f, policy)));
    let Some((entry, policy)) = matches.next() else {
        return Err(invalid("bundle carries GLiNER Hailo projections but none for this encoder and heads"));
    };
    if matches.next().is_some() {
        return Err(invalid("ambiguous GLiNER Hailo projection policies for this encoder and heads"));
    }
    if entry.size > 256 << 20 {
        return Err(invalid("GLiNER Hailo projection exceeds the head size limit"));
    }
    bundle.read_verified(&entry.path).map(|bytes| Some((bytes, policy)))
}
