//! Reads sharded checkpoints described by a Hugging Face `*.index.json`
//! file (`model.safetensors.index.json` or `pytorch_model.bin.index.json`)
//! and merges every tensor into one canonical sorted safetensors buffer.
//! Each shard path is a relative name inside the index directory. The
//! opened file's real path has to stay under that directory, so a symlink
//! cannot point the read at another directory.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::Deserialize;
use serde_json::{Value, json};

use super::Dtype;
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

struct OwnedTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

/// Reads a sharded checkpoint index at `index_path`, validates every
/// shard path relative to the index directory, loads each shard once
/// (safetensors or PyTorch zip, F32/F16/BF16), and writes all tensors
/// into one canonical sorted safetensors byte buffer.
pub fn read_sharded_to_safetensors(index_path: &Path) -> Result<Vec<u8>> {
    let dir = index_path.parent().ok_or_else(|| format!("{}: no parent directory", index_path.display()))?;
    let raw = fs::read(index_path).map_err(|e| format!("{}: {e}", index_path.display()))?;
    let index: ShardIndex = serde_json::from_slice(&raw).map_err(|e| format!("{}: {e}", index_path.display()))?;
    if index.weight_map.is_empty() {
        return Err(format!("{}: weight_map is empty", index_path.display()));
    }

    let mut by_shard: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (tensor_name, shard_rel) in &index.weight_map {
        check_rel(shard_rel).map_err(|e| format!("sharded index {tensor_name}: {e}"))?;
        by_shard.entry(shard_rel.clone()).or_default().push(tensor_name.clone());
    }

    let mut merged: BTreeMap<String, OwnedTensor> = BTreeMap::new();
    for (shard_rel, expected_names) in by_shard {
        let shard_bytes = read_shard_bytes(dir, &shard_rel)?;
        let wanted: BTreeSet<&str> = expected_names.iter().map(String::as_str).collect();
        let shard_tensors = load_shard(&shard_rel, &shard_bytes, &wanted)?;
        for name in expected_names {
            let Some(tensor) = shard_tensors.get(&name) else {
                return Err(format!("sharded index: tensor {name:?} missing from shard {shard_rel}"));
            };
            if merged
                .insert(
                    name.clone(),
                    OwnedTensor { dtype: tensor.dtype, shape: tensor.shape.clone(), data: tensor.data.clone() },
                )
                .is_some()
            {
                return Err(format!("sharded index: duplicate tensor {name:?}"));
            }
        }
    }

    if let Some(total) = index.metadata.and_then(|m| m.total_size) {
        let actual: u64 = merged.values().map(|t| t.data.len() as u64).sum();
        if actual != total {
            return Err(format!(
                "{}: metadata total_size {total} does not match merged tensor bytes {actual}",
                index_path.display()
            ));
        }
    }

    Ok(encode_safetensors(&merged))
}

/// Reads `shard_rel` from `dir` only when the file's real path stays inside
/// that directory. `check_rel` has already rejected `..`, absolute paths,
/// and Windows drive prefixes. This still resolves symlinks: a name that
/// looks local can point at another directory.
fn read_shard_bytes(dir: &Path, shard_rel: &str) -> Result<Vec<u8>> {
    let root = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
    let root = root.canonicalize().map_err(|e| format!("{}: {e}", root.display()))?;
    let joined = root.join(shard_rel);
    let canon = joined.canonicalize().map_err(|e| format!("{}: {e}", joined.display()))?;
    if !canon.starts_with(&root) {
        return Err(format!("sharded index: {shard_rel} resolves outside the checkpoint directory"));
    }
    if !canon.is_file() {
        return Err(format!("sharded index: {shard_rel} is not a regular file"));
    }
    fs::read(&canon).map_err(|e| format!("{}: {e}", canon.display()))
}

/// Refuses a shard whose tensor set is not exactly the set the index
/// assigns to it: stale-index/newer-shard pairings must not silently drop
/// or invent tensors.
fn check_shard_set(shard_rel: &str, present: impl Iterator<Item = String>, wanted: &BTreeSet<&str>) -> Result<()> {
    let unmapped: Vec<String> = present.filter(|name| !wanted.contains(name.as_str())).collect();
    if !unmapped.is_empty() {
        return Err(format!("{shard_rel}: tensors not in the sharded index: {unmapped:?}"));
    }
    Ok(())
}

fn load_shard(shard_rel: &str, bytes: &[u8], wanted: &BTreeSet<&str>) -> Result<BTreeMap<String, OwnedTensor>> {
    if bytes.starts_with(b"PK\x03\x04") {
        let tensors = super::read(bytes).map_err(|e| format!("{shard_rel}: {e}"))?;
        check_shard_set(shard_rel, tensors.keys().cloned(), wanted)?;
        let mut out = BTreeMap::new();
        for (k, t) in tensors {
            if wanted.contains(k.as_str()) {
                out.insert(k, OwnedTensor { dtype: t.dtype, shape: t.shape, data: t.data.to_vec() });
            }
        }
        return Ok(out);
    }
    if shard_rel.ends_with(".safetensors") {
        return read_safetensors_shard(shard_rel, bytes, wanted);
    }
    Err(format!("{shard_rel}: unsupported shard format (expected .safetensors or PyTorch zip)"))
}

fn read_safetensors_shard(
    shard_rel: &str,
    bytes: &[u8],
    wanted: &BTreeSet<&str>,
) -> Result<BTreeMap<String, OwnedTensor>> {
    let file = turbo::safetensors::File::parse(shard_rel, bytes).map_err(|e| format!("{shard_rel}: {}", e.message))?;
    check_shard_set(shard_rel, file.iter().map(|(name, _)| name.to_owned()), wanted)?;
    let mut out = BTreeMap::new();
    for name in wanted {
        let Some(entry) = file.tensor(name) else {
            continue;
        };
        let dtype = match entry.dtype {
            turbo::safetensors::Dtype::F32 => Dtype::F32,
            turbo::safetensors::Dtype::F16 => Dtype::F16,
            turbo::safetensors::Dtype::Bf16 => Dtype::Bf16,
            other => return Err(format!("{shard_rel}: tensor {name:?} has unsupported dtype {other:?}")),
        };
        let shape = entry.shape.iter().map(|&d| d as usize).collect();
        out.insert((*name).to_owned(), OwnedTensor { dtype, shape, data: entry.data.to_vec() });
    }
    Ok(out)
}

fn encode_safetensors(tensors: &BTreeMap<String, OwnedTensor>) -> Vec<u8> {
    let mut header = BTreeMap::<String, Value>::new();
    let mut values = Vec::new();
    for (name, t) in tensors {
        let start = values.len();
        values.extend_from_slice(&t.data);
        header.insert(
            name.clone(),
            json!({
                "dtype": t.dtype.safetensors_name(),
                "shape": t.shape,
                "data_offsets": [start, values.len()],
            }),
        );
    }
    let mut h = serde_json::to_vec(&header).expect("a JSON map of strings and numbers");
    h.resize(h.len().next_multiple_of(8), b' ');
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(values);
    out
}
