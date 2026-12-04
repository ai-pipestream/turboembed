//! The sealed-package fast path of `seal::check_weights`.

use std::fs;
use std::path::Path;

use super::package::{MAX_WEIGHT_BYTES, PackageManifest};
use super::seal::deberta_architecture;
use crate::bundle::{AlignedBytes, Bundle, VerifiedWeights};
use crate::manifest::Format;
use crate::model::bert_tensors;
use crate::safetensors::{Dtype, File};
use crate::status::{Result, invalid};

/// Read and hash in pieces this size.
const PIECE: usize = 1 << 20;

/// The native weights in aligned memory, hashed against `deberta.json`.
fn read_encoder_weights_aligned(encoder_dir: &Path, meta: &PackageManifest) -> Result<AlignedBytes> {
    use std::io::Read;
    let read_err = |e: std::io::Error| invalid(format!("deberta package read: {e}"));
    let mut f = fs::File::open(encoder_dir.join("weights.safetensors")).map_err(read_err)?;
    let n = f.metadata().map_err(read_err)?.len();
    if n > MAX_WEIGHT_BYTES {
        return Err(invalid("deberta package byte limit exceeded"));
    }
    let mut bytes = AlignedBytes::zeroed(n as usize).ok_or_else(|| invalid("deberta weights: no host memory"))?;
    // Hash each piece as it is read, while it is still in cache, rather than
    // streaming the whole file through memory a second time.
    let mut hash = turbo_sha256::Sha256::default();
    for piece in bytes.chunks_mut(PIECE) {
        f.read_exact(piece).map_err(read_err)?;
        hash.update(piece);
    }
    if hash.finish().to_hex() != meta.weights_sha256 {
        return Err(invalid("deberta weights SHA-256 mismatch"));
    }
    Ok(bytes)
}

/// A sole raw weights file that the bundle declares with the native file's
/// own digest and size, and whose tensor names are the native ones: one read
/// and hash of the native file verifies the bytes both manifests declare, and
/// the loader takes exactly those bytes. None for any other layout.
pub(super) fn sole_copy(
    meta: &PackageManifest,
    encoder_dir: &Path,
    bundle: &Bundle,
) -> Result<Option<VerifiedWeights>> {
    let [art] = bundle.manifest.artifacts.as_slice() else { return Ok(None) };
    let (Format::Safetensors, [file]) = (art.format, art.files.as_slice()) else { return Ok(None) };
    if bundle.manifest.file(file).sha256 != meta.weights_sha256 {
        return Ok(None);
    }
    let bytes = read_encoder_weights_aligned(encoder_dir, meta)?;
    let ours = File::parse("package encoder", &bytes)?;
    let (arch, _) = deberta_architecture(bundle)?;
    let roles = bert_tensors(0, art, arch, ours.len())?;
    for (name, shape) in meta.config.tensor_shapes()? {
        ours.get(&name, Dtype::F32, shape.len())?;
        let slot = super::weights::table_index(&name).expect("canonical DeBERTa tensor has a backend slot");
        if roles[slot].name != name {
            return Ok(None);
        }
    }
    drop(ours);
    bundle.verified_copy(file, bytes, &meta.weights_sha256).map(Some)
}
