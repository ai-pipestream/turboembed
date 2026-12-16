//! Reads sharded checkpoints described by a Hugging Face `*.index.json`
//! file (`model.safetensors.index.json` or `pytorch_model.bin.index.json`)
//! and merges every tensor into one canonical sorted safetensors buffer.
//! Each shard path is a relative name inside the index directory
//! (`check_rel`). Symlinks are followed: the Hugging Face cache keeps every
//! file of a snapshot as a symlink into the repository's `blobs/`
//! directory, outside the snapshot directory the index sits in.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::Deserialize;

use super::Tensor;
use crate::{Result, check_rel};

#[derive(Deserialize)]
struct ShardIndex {
    #[serde(deserialize_with = "de_weight_map")]
    weight_map: BTreeMap<String, String>,
    #[serde(default)]
    metadata: Option<IndexMetadata>,
}

#[derive(Deserialize)]
struct IndexMetadata {
    #[serde(default)]
    total_size: Option<u64>,
}

/// Deserializes the weight map refusing a repeated tensor key instead of
/// silently keeping the last shard named for it (serde's map would).
fn de_weight_map<'de, D>(deserializer: D) -> std::result::Result<BTreeMap<String, String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct Visitor;

    impl<'de> serde::de::Visitor<'de> for Visitor {
        type Value = BTreeMap<String, String>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a map of tensor names to shard files")
        }

        fn visit_map<A>(self, mut access: A) -> std::result::Result<BTreeMap<String, String>, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            let mut map = BTreeMap::new();
            while let Some((name, shard)) = access.next_entry::<String, String>()? {
                if map.insert(name.clone(), shard).is_some() {
                    return Err(serde::de::Error::custom(format!("duplicate weight_map key {name:?}")));
                }
            }
            Ok(map)
        }
    }

    deserializer.deserialize_map(Visitor)
}

/// Reads a sharded checkpoint index at `index_path`, validates every
/// shard path relative to the index directory, loads each shard once
/// (safetensors or PyTorch zip), and writes all tensors into one canonical
/// sorted safetensors byte buffer with each tensor's dtype and bytes as the
/// shard holds them.
pub fn read_sharded_to_safetensors(index_path: &Path) -> Result<Vec<u8>> {
    let dir = index_path.parent().ok_or_else(|| format!("{}: no parent directory", index_path.display()))?;
    let raw = fs::read(index_path).map_err(|e| format!("{}: {e}", index_path.display()))?;
    Ok(merge_shards(&index_path.display().to_string(), &raw, |shard_rel| read_shard_bytes(dir, shard_rel))?.bytes)
}

/// A sharded checkpoint merged into one file.
pub struct Merged {
    /// Every tensor as canonical sorted safetensors, a tie once per key.
    pub bytes: Vec<u8>,
    /// The keys that shared one storage in a shard ([`super::ties`]).
    pub tied: Vec<Vec<String>>,
}

/// `read_sharded_to_safetensors` for an index already read (`raw`, named
/// `index_name` in messages), each shard's bytes from `read`, which is
/// given every shard path once, after `check_rel` has passed it: a caller
/// that must hash what it converts reads each file exactly once.
pub fn merge_shards(index_name: &str, raw: &[u8], mut read: impl FnMut(&str) -> Result<Vec<u8>>) -> Result<Merged> {
    let index: ShardIndex = serde_json::from_slice(raw).map_err(|e| format!("{index_name}: {e}"))?;
    if index.weight_map.is_empty() {
        return Err(format!("{index_name}: weight_map is empty"));
    }

    let mut by_shard: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (tensor_name, shard_rel) in &index.weight_map {
        check_rel(shard_rel).map_err(|e| format!("sharded index {tensor_name}: {e}"))?;
        by_shard.entry(shard_rel.as_str()).or_default().insert(tensor_name.as_str());
    }
    // Every shard stays in memory until the merged file is written, so the
    // tensors borrow their bytes instead of copying them.
    let shards = by_shard.keys().map(|shard_rel| read(shard_rel)).collect::<Result<Vec<_>>>()?;

    let mut merged: BTreeMap<String, Tensor<'_>> = BTreeMap::new();
    for ((shard_rel, wanted), bytes) in by_shard.iter().zip(&shards) {
        let tensors = load_shard(shard_rel, bytes)?;
        // A stale index paired with newer shards must not silently drop or
        // invent tensors: the shard holds exactly the names the index gives it.
        let unmapped: Vec<&String> = tensors.keys().filter(|name| !wanted.contains(name.as_str())).collect();
        if !unmapped.is_empty() {
            return Err(format!("{shard_rel}: tensors not in the sharded index: {unmapped:?}"));
        }
        if let Some(name) = wanted.iter().find(|name| !tensors.contains_key(**name)) {
            return Err(format!("sharded index: tensor {name:?} missing from shard {shard_rel}"));
        }
        merged.extend(tensors);
    }

    if let Some(total) = index.metadata.and_then(|m| m.total_size) {
        let (distinct, every) = counted_bytes(&merged);
        if total != distinct && total != every {
            let shared =
                if distinct == every { String::new() } else { format!(" ({every} counting shared storage twice)") };
            return Err(format!(
                "{index_name}: metadata total_size {total} does not match merged tensor bytes {distinct}{shared}"
            ));
        }
    }

    Ok(Merged { bytes: super::to_safetensors(&merged, |k| Some(k.to_owned())), tied: super::ties(&merged) })
}

/// The merged tensors' bytes counted two ways: each distinct slice once,
/// as `huggingface_hub` and `transformers` write `total_size` (tied
/// weights, two keys over one torch storage, borrow the same bytes and
/// count once), and every tensor's own bytes, as older writers did.
/// Safetensors shards never share bytes, so for them both agree.
fn counted_bytes(merged: &BTreeMap<String, Tensor<'_>>) -> (u64, u64) {
    let slices: BTreeSet<(usize, usize)> = merged.values().map(|t| (t.data.as_ptr() as usize, t.data.len())).collect();
    let distinct = slices.iter().map(|&(_, len)| len as u64).sum();
    (distinct, merged.values().map(|t| t.data.len() as u64).sum())
}

/// Reads `shard_rel` from `dir`. `check_rel` has already rejected `..`,
/// absolute paths and Windows drive prefixes.
fn read_shard_bytes(dir: &Path, shard_rel: &str) -> Result<Vec<u8>> {
    let path = dir.join(shard_rel);
    let meta = fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("sharded index: {shard_rel} is not a regular file"));
    }
    fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Every tensor of one shard, a PyTorch zip or a safetensors file.
fn load_shard<'a>(shard_rel: &str, bytes: &'a [u8]) -> Result<BTreeMap<String, Tensor<'a>>> {
    if bytes.starts_with(b"PK\x03\x04") {
        return super::read(bytes).map_err(|e| format!("{shard_rel}: {e}"));
    }
    if !shard_rel.ends_with(".safetensors") {
        return Err(format!("{shard_rel}: unsupported shard format (expected .safetensors or PyTorch zip)"));
    }
    let file = turbo::safetensors::File::parse(shard_rel, bytes).map_err(|e| format!("{shard_rel}: {}", e.message))?;
    let mut out = BTreeMap::new();
    for (name, entry) in file.iter() {
        // The parser checks a tensor's byte length against its shape only for
        // a dtype whose width it knows; any other dtype is refused here.
        if entry.dtype.size().is_none() {
            return Err(format!("{shard_rel}: tensor {name:?} has unsupported dtype {}", entry.dtype_name));
        }
        let shape = entry.shape.iter().map(|&d| usize::try_from(d)).collect::<std::result::Result<_, _>>();
        let shape = shape.map_err(|_| format!("{shard_rel}: tensor {name:?} has a dimension past usize"))?;
        out.insert(name.to_owned(), Tensor { dtype: entry.dtype, shape, data: entry.data });
    }
    Ok(out)
}
