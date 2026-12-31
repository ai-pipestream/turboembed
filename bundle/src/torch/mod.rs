//! A PyTorch checkpoint (`torch.save`'s zip form) read as data and written
//! out as safetensors. The archive's entries are stored (`zip`), and its
//! `data.pkl` is read by a stack machine that runs no code (`pickle`): it
//! knows only the opcodes and five globals a state dict of F32, F16, or
//! BF16 tensors uses. The legacy (pre-zip) format, other dtypes,
//! non-contiguous tensors and anything else are refused by name.
//! Sharded checkpoints (`*.index.json`) are merged by `sharded`.

mod pickle;
mod sharded;
mod zip;

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::Result;

pub use pickle::TensorRef;
pub use sharded::{Merged, merge_shards, read_sharded_to_safetensors};
pub use turbo::safetensors::Dtype;
pub(crate) use zip::entries as stored_entries;

/// One tensor of a checkpoint, its values still in the archive.
pub struct Tensor<'a> {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Little-endian element values, row-major.
    pub data: &'a [u8],
}

/// Every tensor of the checkpoint, by name.
pub fn read(bytes: &[u8]) -> Result<BTreeMap<String, Tensor<'_>>> {
    Ok(read_storages(bytes)?.0)
}

/// [`read`], and the bytes of the storages the tensors read, each storage
/// once at its full size, however many keys read it or however little of
/// it one reads.
fn read_storages(bytes: &[u8]) -> Result<(BTreeMap<String, Tensor<'_>>, u64)> {
    if !bytes.starts_with(b"PK\x03\x04") {
        return Err("torch: not a zip archive; the legacy torch.save format is not read".into());
    }
    let entries = zip::entries(bytes)?;
    let pkl = entries
        .iter()
        .filter(|e| e.name.ends_with("/data.pkl") && e.name.matches('/').count() == 1)
        .collect::<Vec<_>>();
    let [pkl] = pkl.as_slice() else { return Err("torch: the archive holds no single data.pkl".into()) };
    let root = &pkl.name[..pkl.name.len() - "data.pkl".len()];
    let by_name: std::collections::HashMap<&str, &[u8]> = entries.iter().map(|e| (e.name, e.data)).collect();
    let file = |name: &str| by_name.get(format!("{root}{name}").as_str()).copied();
    if file("byteorder").is_some_and(|b| b != b"little") {
        return Err("torch: only little-endian checkpoints are read".into());
    }
    let mut out = BTreeMap::new();
    let mut storages = BTreeMap::new();
    for (name, t) in pickle::state_dict(pkl.data)? {
        let storage = file(&format!("data/{}", t.key)).ok_or_else(|| format!("torch: {name}: no storage {}", t.key))?;
        let elem =
            t.dtype.size().ok_or_else(|| format!("torch: {name}: dtype {} has no element width", t.dtype.name()))?;
        if Some(storage.len() as u64) != t.numel.checked_mul(elem as u64) {
            return Err(format!("torch: {name}: storage {} is not {} {} values", t.key, t.numel, t.dtype.name()));
        }
        if t.size.len() != t.stride.len() {
            return Err(format!("torch: {name}: size and stride differ in rank"));
        }
        let mut expect = 1u64;
        for (&n, &s) in t.size.iter().zip(&t.stride).rev() {
            if n > 1 && s != expect {
                return Err(format!("torch: {name}: not contiguous"));
            }
            expect = expect.checked_mul(n).ok_or_else(|| format!("torch: {name}: size overflows"))?;
        }
        let end = t.offset.checked_add(expect).filter(|&e| e <= t.numel);
        let end = end.ok_or_else(|| format!("torch: {name}: lies outside its storage"))?;
        let data = &storage[t.offset as usize * elem..end as usize * elem];
        let shape = t.size.iter().map(|&n| n as usize).collect();
        if out.insert(name.clone(), Tensor { dtype: t.dtype, shape, data }).is_some() {
            return Err(format!("torch: {name} listed twice"));
        }
        storages.insert(t.key, storage.len() as u64);
    }
    Ok((out, storages.values().sum()))
}

/// The keys that are one tensor, each group sorted and the groups in
/// order: tied weights, as `torch.save` writes an input embedding and the
/// output layer tied to it, two keys over one storage. Keys are tied when
/// they read the same bytes as the same dtype and shape; a key over the
/// same bytes reshaped or read as another dtype is a tensor of its own.
/// [`read`] takes only row-major tensors, so the shape fixes the stride of
/// every dimension longer than one, and a dimension of one element steps
/// nowhere: keys tied here read the same elements in the same order, the
/// rule bin_to_safetensors.py ties by.
/// Safetensors refuses overlapping tensors, so [`to_safetensors`] writes a
/// tie once per key; a caller that knows which key it reads may leave the
/// others out.
pub fn ties(tensors: &BTreeMap<String, Tensor<'_>>) -> Vec<Vec<String>> {
    let mut by_bytes = BTreeMap::<(usize, usize, &str, &[usize]), Vec<String>>::new();
    for (name, t) in tensors.iter().filter(|(_, t)| !t.data.is_empty()) {
        let key = (t.data.as_ptr() as usize, t.data.len(), t.dtype.name(), t.shape.as_slice());
        by_bytes.entry(key).or_default().push(name.clone());
    }
    let mut groups: Vec<Vec<String>> = by_bytes.into_values().filter(|g| g.len() > 1).collect();
    groups.sort();
    groups
}

/// The tensors `keep` selects, renamed by it, as canonical sorted
/// safetensors preserving each tensor's dtype (`F32`, `F16`, or `BF16`).
pub fn to_safetensors(tensors: &BTreeMap<String, Tensor<'_>>, keep: impl Fn(&str) -> Option<String>) -> Vec<u8> {
    let mut header = BTreeMap::<String, Value>::new();
    let mut picked: Vec<(String, &Tensor<'_>)> = tensors.iter().filter_map(|(k, t)| keep(k).map(|n| (n, t))).collect();
    picked.sort_by(|a, b| a.0.cmp(&b.0));
    let mut values = Vec::new();
    for (name, t) in picked {
        let start = values.len();
        values.extend_from_slice(t.data);
        header.insert(name, json!({"dtype": t.dtype.name(), "shape": t.shape, "data_offsets": [start, values.len()]}));
    }
    let mut h = serde_json::to_vec(&header).expect("a JSON map of strings and numbers");
    h.resize(h.len().next_multiple_of(8), b' ');
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(values);
    out
}

#[cfg(test)]
pub(crate) mod tests;
