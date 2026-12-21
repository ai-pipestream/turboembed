//! Capture DeBERTa encoder states one frame at a time. Only the binary
//! links HailoRT, so the file and verification tests run on a CPU host.
mod npy;

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use turbo_sha256::{Sha256, sha256};

/// Parsed command-line arguments for single-HEF or paired-HEF capture.
#[derive(Debug, PartialEq, Eq)]
pub struct CliArgs {
    pub hef: PathBuf,
    pub suffix: Option<PathBuf>,
    pub rows: PathBuf,
    pub mask: PathBuf,
    pub output: PathBuf,
}

/// Parse `<MODEL.hef> <ROWS.npy> <MASK.npy> <STATES.npy> [--suffix <SUFFIX.hef>]`.
pub fn parse_args<I: IntoIterator<Item = OsString>>(args: I) -> Option<CliArgs> {
    let mut positional = Vec::with_capacity(4);
    let mut suffix = None;
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        if arg == "--suffix" {
            if suffix.is_some() {
                return None;
            }
            let value = iter.next()?;
            if value.is_empty() {
                return None;
            }
            suffix = Some(PathBuf::from(value));
        } else if arg.to_string_lossy().starts_with('-') {
            return None;
        } else {
            positional.push(PathBuf::from(arg));
        }
    }
    let [hef, rows, mask, output]: [PathBuf; 4] = positional.try_into().ok()?;
    Some(CliArgs { hef, suffix, rows, mask, output })
}

/// A fixed encoder. Each call returns only after successful completion.
pub trait Encoder {
    fn bias_width(&self) -> usize;
    fn finish(self) -> io::Result<()>;
    fn run(&mut self, words: &[f32], bias: &[f32], flags: &[f32], out: &mut [f32]) -> io::Result<()>;
}

struct DigestWriter<W>(W, Sha256);

impl<W: Write> Write for DigestWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let n = self.0.write(bytes)?;
        self.1.update(&bytes[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

fn frame<T: Default + Clone>(n: usize, width: usize) -> io::Result<Vec<T>> {
    let len = n.checked_mul(width).ok_or_else(|| io::Error::other("frame size overflow"))?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(io::Error::other)?;
    buf.resize(len, T::default());
    Ok(buf)
}

fn prepare_destination(destination: &Path) -> io::Result<PathBuf> {
    let mut receipt = destination.as_os_str().to_owned();
    receipt.push(".json");
    let receipt = PathBuf::from(receipt);
    for path in [destination, receipt.as_path()] {
        if path.try_exists()? {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, path.display().to_string()));
        }
    }
    Ok(receipt)
}

fn publish(metadata: &Path, states: &Path, receipt: &Path, destination: &Path) -> io::Result<()> {
    fs::hard_link(metadata, receipt)?;
    if let Err(e) = fs::hard_link(states, destination) {
        fs::remove_file(receipt)?;
        return Err(e);
    }
    Ok(())
}

fn run_stage<E: Encoder>(
    hef: &Path,
    rows: &Path,
    mask: &Path,
    states: &Path,
    open: impl FnOnce(Vec<u8>, usize, usize) -> io::Result<E>,
) -> io::Result<(String, String)> {
    let mut rows = npy::Array::open(rows)?;
    let mut mask = npy::Array::open(mask)?;
    let &[count, seq, hidden] = rows.shape.as_slice() else {
        return Err(io::Error::other("expected rows [frames, seq, hidden]"));
    };
    if rows.dtype != "<f4" || mask.shape != [count, seq] {
        return Err(io::Error::other("expected float32 rows and matching [frames, seq] mask"));
    }
    let mut writer = BufWriter::new(DigestWriter(File::create(states)?, Sha256::new()));
    npy::write_header(&mut writer, &rows.shape)?;
    let bytes = fs::read(hef)?;
    let hef_hash = sha256(&bytes).to_hex();
    let mut device = open(bytes, seq, hidden)?;
    let width = device.bias_width();
    if width == 0 || !width.is_multiple_of(seq) {
        return Err(io::Error::other("invalid attention width"));
    }
    let mut words = frame(seq, hidden)?;
    let mut live = frame(seq, 1)?;
    let mut bias = frame(seq, width)?;
    let mut flags = frame(seq, width.max(hidden))?;
    let mut first = frame(seq, hidden)?;
    let mut repeat = frame(seq, hidden)?;
    for index in 0..count {
        rows.rows(&mut words)?;
        mask.mask(&mut live)?;
        if !words.iter().all(|x| x.is_finite()) {
            return Err(io::Error::other(format!("nonfinite input in frame {index}")));
        }
        for (x, &key) in bias.iter_mut().zip(live.iter().cycle()) {
            *x = if key == 1 { 0. } else { -100. };
        }
        for (chunk, &query) in flags.chunks_exact_mut(width.max(hidden)).zip(&live) {
            chunk.fill(f32::from(query));
        }
        for out in [&mut first, &mut repeat] {
            out.fill(f32::NAN);
            device.run(&words, &bias, &flags, out).map_err(|e| io::Error::other(format!("frame {index}: {e}")))?;
            if !out.iter().all(|x| x.is_finite()) {
                return Err(io::Error::other(format!("incomplete or nonfinite output in frame {index}")));
            }
        }
        if first != repeat {
            return Err(io::Error::other(format!("Hailo output changed on repeated frame {index}")));
        }
        for x in &first {
            writer.write_all(&x.to_le_bytes())?;
        }
    }
    device.finish()?;
    let digest = writer.into_inner()?.1.finish().to_hex();
    Ok((hef_hash, digest))
}

/// Load one immutable HEF snapshot for both inference and the receipt.
/// Publish the receipt first, so a visible states file always has its digest.
pub fn capture<E: Encoder>(
    hef: &Path,
    rows: &Path,
    mask: &Path,
    destination: &Path,
    open: impl FnOnce(Vec<u8>, usize, usize) -> io::Result<E>,
) -> io::Result<()> {
    let receipt = prepare_destination(destination)?;
    let temp = tempfile::tempdir_in(destination.parent().unwrap_or(Path::new(".")))?;
    let states = temp.path().join("states.npy");
    let (hef_hash, digest) = run_stage(hef, rows, mask, &states, open)?;
    let metadata = temp.path().join("receipt.json");
    fs::write(&metadata, format!(r#"{{"hef_sha256": "{hef_hash}", "states_sha256": "{digest}"}}"#))?;
    publish(&metadata, &states, &receipt, destination)
}

/// Execute an ordered prefix/suffix HEF pair with verified replays on both stages,
/// feeding the prefix output into the suffix and recording component and intermediate digests.
pub fn capture_pair<E: Encoder>(
    prefix: &Path,
    suffix: &Path,
    rows: &Path,
    mask: &Path,
    destination: &Path,
    mut open: impl FnMut(Vec<u8>, usize, usize) -> io::Result<E>,
) -> io::Result<()> {
    let receipt = prepare_destination(destination)?;
    let temp = tempfile::tempdir_in(destination.parent().unwrap_or(Path::new(".")))?;
    let mid = temp.path().join("mid.npy");
    let end = temp.path().join("end.npy");
    let (prefix_hash, mid_digest) = run_stage(prefix, rows, mask, &mid, &mut open)?;
    let (suffix_hash, end_digest) = run_stage(suffix, &mid, mask, &end, &mut open)?;
    if prefix_hash == suffix_hash {
        return Err(io::Error::other("expected two distinct HEF digests"));
    }
    let mut pair = Sha256::new();
    pair.update(prefix_hash.as_bytes());
    pair.update(suffix_hash.as_bytes());
    let pair_hash = pair.finish().to_hex();
    let metadata = temp.path().join("pair.json");
    fs::write(
        &metadata,
        format!(
            r#"{{"component_hef_sha256": ["{prefix_hash}", "{suffix_hash}"], "hef_sha256": "{pair_hash}", "intermediate_states_sha256": "{mid_digest}", "states_sha256": "{end_digest}"}}"#
        ),
    )?;
    publish(&metadata, &end, &receipt, destination)
}

#[cfg(test)]
mod tests;
