//! The sealed-package fast path of `seal::check_weights`.

use std::fs;
use std::io::Read;
use std::path::Path;

use super::package::{MAX_WEIGHT_BYTES, PackageManifest, one_file};
use super::seal::deberta_architecture;
use crate::bundle::{AlignedBytes, Bundle, VerifiedWeights};
use crate::manifest::Format;
use crate::model::bert_tensors;
use crate::safetensors::{Dtype, File};
use crate::status::{BUNDLE_INTEGRITY, Error, Result, invalid};

/// Read, hash and compare in pieces this size.
const PIECE: usize = 1 << 20;

/// A short read of the bundle's file `rel` means it shrank while it was read;
/// any other failure is reported as the I/O error it is.
fn bundle_read_err(rel: &str, e: std::io::Error) -> Error {
    if e.kind() == std::io::ErrorKind::UnexpectedEof {
        Error::new(BUNDLE_INTEGRITY, format!("{rel}: changed size while it was read"))
    } else {
        invalid(format!("deberta package read: {e}"))
    }
}

/// The bundle's weights file `rel`, read in step with the native weights:
/// each native piece is hashed while it is in cache and the bundle's piece
/// must equal it byte for byte, so both files are read whole and checked,
/// with one hash. None when the two files differ anywhere; the caller then
/// compares them tensor by tensor.
fn read_both(encoder_dir: &Path, bundle: &Bundle, rel: &str, meta: &PackageManifest) -> Result<Option<AlignedBytes>> {
    let read_err = |e: std::io::Error| invalid(format!("deberta package read: {e}"));
    let mut native = fs::File::open(encoder_dir.join("weights.safetensors")).map_err(read_err)?;
    let n = native.metadata().map_err(read_err)?.len();
    if n > MAX_WEIGHT_BYTES {
        return Err(invalid("deberta package byte limit exceeded"));
    }
    let (mut theirs, size) = bundle.open_listed(rel)?;
    if size != n {
        return Ok(None);
    }
    if one_file(&native.metadata().map_err(read_err)?, &theirs.metadata().map_err(read_err)?) {
        return read_once(native, n, rel, meta).map(Some);
    }
    let mut bytes = AlignedBytes::zeroed(n as usize).ok_or_else(|| invalid("deberta weights: no host memory"))?;
    let mut ours = vec![0u8; PIECE.min(n as usize)];
    let mut hash = turbo_sha256::Sha256::default();
    let changed = || Error::new(BUNDLE_INTEGRITY, format!("{rel}: changed size while it was read"));
    for piece in bytes.chunks_mut(PIECE) {
        let ours = &mut ours[..piece.len()];
        native.read_exact(ours).map_err(read_err)?;
        hash.update(ours);
        theirs.read_exact(piece).map_err(|e| bundle_read_err(rel, e))?;
        if piece != &ours[..] {
            return Ok(None);
        }
    }
    let mut more = [0u8; 1];
    if theirs.read(&mut more).map_err(read_err)? != 0 {
        return Err(changed());
    }
    if native.read(&mut more).map_err(read_err)? != 0 {
        return Err(invalid("deberta package read: weights.safetensors changed size while it was read"));
    }
    if hash.finish().to_hex() != meta.weights_sha256 {
        return Err(invalid("deberta weights SHA-256 mismatch"));
    }
    Ok(Some(bytes))
}

/// The weights when the native file and the bundle's file are one file:
/// read once and hashed against `deberta.json`. The bytes read are both
/// copies, so the byte comparison of `read_both` has nothing left to check.
fn read_once(mut file: fs::File, n: u64, rel: &str, meta: &PackageManifest) -> Result<AlignedBytes> {
    let changed = || Error::new(BUNDLE_INTEGRITY, format!("{rel}: changed size while it was read"));
    let mut bytes = AlignedBytes::zeroed(n as usize).ok_or_else(|| invalid("deberta weights: no host memory"))?;
    let mut hash = turbo_sha256::Sha256::default();
    for piece in bytes.chunks_mut(PIECE) {
        file.read_exact(piece).map_err(|e| bundle_read_err(rel, e))?;
        hash.update(piece);
    }
    if file.read(&mut [0u8; 1]).map_err(|e| invalid(format!("deberta package read: {e}")))? != 0 {
        return Err(changed());
    }
    if hash.finish().to_hex() != meta.weights_sha256 {
        return Err(invalid("deberta weights SHA-256 mismatch"));
    }
    Ok(bytes)
}

/// A sole raw weights file that the bundle declares with the native file's
/// own digest and size, and whose tensor names are the native ones. Both
/// files are read whole: the native one is hashed against `deberta.json`
/// and the bundle's must match it byte for byte, which also proves the
/// bundle manifest's digest for it. The loader takes the bundle's bytes,
/// and no tensor-by-tensor comparison is needed. When the two paths are one
/// file, it is read once. None for any other layout
/// or when the files differ; the caller then checks them the full way.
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
    let Some(bytes) = read_both(encoder_dir, bundle, file, meta)? else { return Ok(None) };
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
