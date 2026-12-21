//! Capture DeBERTa encoder states one frame at a time. Only the binary
//! links HailoRT, so the file and verification tests run on a CPU host.
mod npy;

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use turbo_sha256::{Sha256, sha256};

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

/// Load one immutable HEF snapshot for both inference and the receipt.
/// Publish the receipt first, so a visible states file always has its digest.
pub fn capture<E: Encoder>(
    hef: &Path,
    rows: &Path,
    mask: &Path,
    destination: &Path,
    open: impl FnOnce(Vec<u8>, usize, usize) -> io::Result<E>,
) -> io::Result<()> {
    let mut receipt = destination.as_os_str().to_owned();
    receipt.push(".json");
    let receipt = Path::new(&receipt);
    for path in [destination, receipt] {
        if path.try_exists()? {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, path.display().to_string()));
        }
    }
    let mut rows = npy::Array::open(rows)?;
    let mut mask = npy::Array::open(mask)?;
    let &[count, seq, hidden] = rows.shape.as_slice() else {
        return Err(io::Error::other("expected rows [frames, seq, hidden]"));
    };
    if rows.dtype != "<f4" || mask.shape != [count, seq] {
        return Err(io::Error::other("expected float32 rows and matching [frames, seq] mask"));
    }
    let temp = tempfile::tempdir_in(destination.parent().unwrap_or(Path::new(".")))?;
    let states = temp.path().join("states.npy");
    let mut writer = BufWriter::new(DigestWriter(File::create(&states)?, Sha256::new()));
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
    let metadata = temp.path().join("receipt.json");
    fs::write(&metadata, format!(r#"{{"hef_sha256": "{hef_hash}", "states_sha256": "{digest}"}}"#))?;
    fs::hard_link(&metadata, receipt)?;
    if let Err(e) = fs::hard_link(states, destination) {
        fs::remove_file(receipt)?;
        return Err(e);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
