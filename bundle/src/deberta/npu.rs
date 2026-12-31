//! An Intel NPU encoder in a GLiNER or GLiNER2 package: a copy of the
//! package whose `encoder-bundle/` carries, beside the weights, the OpenVINO
//! IR that `bundle/reference/deberta_stream.py` exported from them.
//!
//! The IR is not the package's weights in another order, so the two are held
//! together by the export's cases: the package's own encoder must give the
//! rows the export was checked against.

use std::fs;
use std::path::Path;

use serde::Deserialize;
use serde_json::{Value, json};
use turbo::deberta::Encoder;
use turbo::deberta::package::{
    CORE_BUNDLE_SUBDIR, ENCODER_SUBDIR, PackageManifest, digest, same_file, write_package_seal,
};

use crate::Result;
use crate::torch::stored_entries;

/// GLiNER's limits on a live row, as analysis/gliner/tests/real_device.rs and
/// bundle/reference/deberta_rows.py have them.
const MAX_ABS: f32 = 0.025;
const MIN_COSINE: f64 = 0.99999;
/// The largest difference between two F32 encoders of the same weights, a
/// tenth of what the NPU's F16 is given.
const SAME_WEIGHTS: f32 = MAX_ABS / 10.0;

const RECEIPT_BYTES: u64 = 1 << 20;
const XML_BYTES: u64 = 64 << 20;
const CASES_BYTES: u64 = 256 << 20;
const WEIGHTS: &str = "weights/model.safetensors";

/// The fields of an export's `cpu.json` that say whether it may be served.
#[derive(Deserialize)]
struct Receipt {
    openvino: String,
    fixed_batch: u32,
    fixed_seq: u32,
    xml_sha256: String,
    bin_sha256: String,
    cases_sha256: String,
    cases: Vec<Measured>,
    /// What the graph gives when its unmarked layers are rounded to F16, as
    /// the NPU rounds them. Only the last step of an export records it.
    #[serde(default)]
    f16_cases: Vec<Measured>,
}

#[derive(Deserialize)]
struct Measured {
    length: usize,
    max_abs: f32,
    min_cosine: f64,
}

impl Measured {
    fn within_limits(&self) -> bool {
        self.max_abs < MAX_ABS && self.min_cosine >= MIN_COSINE
    }
}

fn read(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let named = |e: std::io::Error| format!("{}: {e}", path.display());
    let bytes = fs::metadata(path).map_err(named)?.len();
    if bytes > limit {
        return Err(format!("{}: {bytes} bytes, over {limit}", path.display()));
    }
    fs::read(path).map_err(named)
}

impl Receipt {
    fn read(export: &Path) -> Result<(Receipt, String)> {
        let bytes = read(&export.join("cpu.json"), RECEIPT_BYTES)?;
        let r: Receipt = serde_json::from_slice(&bytes).map_err(|e| format!("cpu.json: {e}"))?;
        if r.fixed_batch != 1 || r.fixed_seq < 2 {
            return Err(format!("cpu.json: a batch of {} frames of {} tokens", r.fixed_batch, r.fixed_seq));
        }
        if r.f16_cases.is_empty() || r.f16_cases.len() != r.cases.len() {
            return Err("cpu.json: no F16 check of every case; export the encoder with deberta_stream.py \
                        (docs/npu.md)"
                .into());
        }
        if let Some(m) = r.cases.iter().chain(&r.f16_cases).find(|m| !m.within_limits()) {
            return Err(format!(
                "cpu.json: a case of {} tokens is outside the limits: difference {}, cosine {}",
                m.length, m.max_abs, m.min_cosine
            ));
        }
        Ok((r, digest(&bytes)))
    }
}

/// The values of the array `name` in the archive `numpy.savez` wrote, as the
/// four bytes of each. `dtype` is what the array's header must say.
fn array<'a>(archive: &'a [u8], name: &str, dtype: &str) -> Result<&'a [[u8; 4]]> {
    let bad = |what: &str| format!("cases.npz: {name}: {what}");
    let entries = stored_entries(archive)?;
    let npy = entries.iter().find(|e| e.name == name).ok_or_else(|| bad("missing"))?.data;
    let body = match npy {
        [0x93, b'N', b'U', b'M', b'P', b'Y', 1, 0, a, b, ..] => 10 + usize::from(u16::from_le_bytes([*a, *b])),
        _ => return Err(bad("not a version 1 array")),
    };
    let header = npy.get(10..body).and_then(|h| std::str::from_utf8(h).ok()).ok_or_else(|| bad("a cut header"))?;
    if !header.contains(&format!("'descr': '{dtype}'")) || !header.contains("'fortran_order': False") {
        return Err(bad("another element type or order"));
    }
    match npy[body..].as_chunks::<4>() {
        (values, []) => Ok(values),
        _ => Err(bad("a cut value")),
    }
}

/// Runs the package's encoder over the export's cases and gives the largest
/// difference from the rows the export was held to, which must be one that
/// two F32 encoders of the same weights have.
fn check_same_weights(encoder: &Encoder, receipt: &Receipt, archive: &[u8]) -> Result<f32> {
    let hidden = encoder.config().hidden;
    let ids = array(archive, "ids.npy", "<i4")?;
    let rows = array(archive, "expected.npy", "<f4")?;
    let tokens: usize = receipt.cases.iter().map(|c| c.length).sum();
    if tokens != ids.len() || tokens * hidden != rows.len() {
        return Err(format!(
            "cases.npz: {} tokens and {} values, not {tokens} tokens of {hidden} values",
            ids.len(),
            rows.len()
        ));
    }
    let (mut from, mut largest) = (0, 0f32);
    for (k, case) in receipt.cases.iter().enumerate() {
        let to = from + case.length;
        let ids: Vec<u32> = ids[from..to].iter().map(|b| u32::from_le_bytes(*b)).collect();
        let got = encoder.encode(&ids, &vec![true; ids.len()]).map_err(|e| format!("case {k}: {}", e.message))?;
        let want = rows[from * hidden..to * hidden].iter().map(|b| f32::from_le_bytes(*b));
        let worst = got.data().iter().zip(want).fold(0f32, |worst, (a, b)| {
            // Not f32::max, which drops a NaN.
            let d = (a - b).abs();
            if d.is_finite() { worst.max(d) } else { f32::INFINITY }
        });
        if worst >= SAME_WEIGHTS {
            return Err(format!(
                "the export is not of this package's encoder: case {k} differs by {worst}, over {SAME_WEIGHTS}"
            ));
        }
        (from, largest) = (to, largest.max(worst));
    }
    Ok(largest)
}

/// The check of the package's own kind. GLiREL is refused: about one token
/// row in a thousand amplifies the F16 rounding past the limits
/// (docs/npu.md).
fn verifier(package: &Path) -> Result<fn(&Path) -> Result<()>> {
    let has = |name: &str| package.join(name).is_file();
    if has("glirel.json") {
        return Err("a GLiREL encoder misses the accuracy limits on the NPU (docs/npu.md); \
                    serve the package on cpu, cuda, levelzero or metal"
            .into());
    }
    if has("gliner.json") {
        return Ok(crate::gliner::verify_package);
    }
    if has("added_tokens.json") {
        return Ok(crate::gliner2::verify_package);
    }
    Err(format!("{}: not a GLiNER or GLiNER2 package", package.display()))
}

/// Copies `src` to the new directory `dst`. A core bundle that shares its
/// weights file with `encoder/` still does in the copy, where the filesystem
/// has hard links.
fn copy_package(src: &Path, dst: &Path) -> Result<()> {
    fn walk(src: &Path, dst: &Path, shared: &dyn Fn(&Path, &Path) -> bool) -> std::io::Result<()> {
        fs::create_dir(dst)?;
        // By name, so that encoder/ is there before the bundle that may share it.
        let mut entries = fs::read_dir(src)?.collect::<std::io::Result<Vec<_>>>()?;
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            let (from, to) = (e.path(), dst.join(e.file_name()));
            if fs::metadata(&from)?.is_dir() {
                walk(&from, &to, shared)?;
            } else if !shared(&from, &to) {
                fs::copy(&from, &to)?;
            }
        }
        Ok(())
    }
    let native = Path::new(ENCODER_SUBDIR).join("weights.safetensors");
    let bundled = src.join(CORE_BUNDLE_SUBDIR).join(WEIGHTS);
    let one = same_file(&src.join(&native), &bundled).unwrap_or(false);
    let shared = |from: &Path, to: &Path| one && from == bundled && fs::hard_link(dst.join(&native), to).is_ok();
    walk(src, dst, &shared).map_err(|e| format!("copy {} to {}: {e}", src.display(), dst.display()))
}

/// Where an encoder of `seq` tokens for `arch` goes among `artifacts`, longest
/// first: a load takes the first that fits the device, which gives the model
/// its length, and the shorter ones after it for the rows that fit them.
fn place(artifacts: &[Value], arch: &str, seq: u32) -> Result<usize> {
    let mut at = artifacts.len();
    for (i, a) in artifacts.iter().enumerate().rev() {
        let target = a["target"].as_str().unwrap_or_default();
        if !a["backends"].as_array().is_some_and(|b| b.iter().any(|b| b == "npu")) || !["", arch].contains(&target) {
            continue;
        }
        // One that no length of this tool's would stand beside.
        if target.is_empty() || a["fixed_seq"].as_u64() == Some(seq.into()) {
            return Err(format!("the package already has an encoder of {seq} tokens for {arch}: {}", a["name"]));
        }
        if a["fixed_seq"].as_u64() < Some(seq.into()) {
            at = i;
        }
    }
    Ok(at)
}

/// Writes `out`, a new directory: the package at `package` with the export at
/// `export` as its encoder on the Intel NPUs of the architecture `arch` (the
/// `arch` label the device lists, such as `arl-npu`), and seals it again. The
/// other artifacts and every other file stay as they are, and a package may
/// be given an encoder of each length. Gives the largest difference between
/// the package's encoder and the rows the export was checked against.
pub fn write_npu_package(package: &Path, export: &Path, arch: &str, out: &Path) -> Result<f32> {
    // It names a directory of the package, so nothing but the label's own
    // characters.
    let label = arch.strip_suffix("-npu").or_else(|| arch.strip_prefix("intel-npu-")).unwrap_or_default();
    if label.is_empty() || !label.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()) {
        return Err(format!("{arch:?} is not an arch label of the npu backend, such as arl-npu"));
    }
    let verify = verifier(package)?;
    verify(package)?;
    let (receipt, receipt_sha256) = Receipt::read(export)?;
    let xml = read(&export.join("model.xml"), XML_BYTES)?;
    let bin = read(&export.join("model.bin"), turbo::deberta::package::MAX_WEIGHT_BYTES)?;
    let cases = read(&export.join("cases.npz"), CASES_BYTES)?;
    for (name, bytes, want) in [
        ("model.xml", &xml, &receipt.xml_sha256),
        ("model.bin", &bin, &receipt.bin_sha256),
        ("cases.npz", &cases, &receipt.cases_sha256),
    ] {
        if digest(bytes) != *want {
            return Err(format!("{name}: not the file cpu.json names"));
        }
    }
    let (_, encoder) = PackageManifest::load(&package.join(ENCODER_SUBDIR)).map_err(|e| e.message)?;
    if receipt.fixed_seq as usize > encoder.config().max_sequence {
        return Err(format!(
            "a frame of {} tokens, and the package's encoder takes {}",
            receipt.fixed_seq,
            encoder.config().max_sequence
        ));
    }
    let difference = check_same_weights(&encoder, &receipt, &cases)?;
    drop(encoder);

    let mut manifest: Value =
        serde_json::from_slice(&read(&package.join(CORE_BUNDLE_SUBDIR).join("manifest.json"), RECEIPT_BYTES)?)
            .map_err(|e| format!("encoder-bundle/manifest.json: {e}"))?;
    manifest.as_object_mut().ok_or("encoder-bundle/manifest.json: not an object")?.remove("files");
    let artifacts = manifest["artifacts"].as_array_mut().ok_or("encoder-bundle/manifest.json: no artifacts")?;
    let at = place(artifacts, arch, receipt.fixed_seq)?;
    let weights = artifacts
        .iter()
        .find(|a| a["format"] == "FORMAT_SAFETENSORS")
        .ok_or("encoder-bundle/manifest.json: no raw weights")?["name"]
        .clone();
    let dir = format!("npu/{arch}-s{}", receipt.fixed_seq);
    let encoder = json!({
        "name": format!("openvino-{arch}-s{}", receipt.fixed_seq),
        "format": "FORMAT_OPENVINO_IR",
        "files": [format!("{dir}/model.xml"), format!("{dir}/model.bin")],
        "backends": ["npu"],
        "target": arch,
        "fixed_seq": receipt.fixed_seq,
        "fixed_batch": receipt.fixed_batch,
        "compute_dtype": "DTYPE_F16",
        "graph_input": "INPUT_TOKEN_IDS",
        "graph_output": "OUTPUT_HIDDEN_STATES",
        "produced_by": {
            "tool": "bundle.reference.deberta_stream",
            "tool_version": format!("openvino {}", receipt.openvino),
            "container": "host",
            "from": weights,
            "args": [format!("cpu.json sha256 {receipt_sha256}")],
            "reproducible": false
        }
    });
    artifacts.insert(at, encoder);

    if out.exists() {
        return Err(format!("{}: exists; the output directory must be new", out.display()));
    }
    let write = || -> Result<()> {
        copy_package(package, out)?;
        let core = out.join(CORE_BUNDLE_SUBDIR);
        for (name, bytes) in [("model.xml", &xml), ("model.bin", &bin)] {
            crate::fetch::write_atomic(&core.join(&dir).join(name), bytes)?;
        }
        crate::seal::seal_manifest(manifest, &core)?;
        write_package_seal(out).map_err(|e| e.message)?;
        verify(out)
    };
    // Nothing that failed a check stays behind under the package's name.
    write().inspect_err(|_| drop(fs::remove_dir_all(out)))?;
    Ok(difference)
}

#[cfg(test)]
#[path = "npu_tests.rs"]
mod tests;
