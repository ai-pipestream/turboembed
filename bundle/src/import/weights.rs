//! The checkpoint's weights: found, read as data (safetensors, or a
//! `torch.save` zip through torch/, sharded or not), written as one F32
//! safetensors file, and named role by role for the family.
//!
//! A single safetensors file of F32 tensors is carried as it is, the way a
//! recipe's `to` carries it. Anything else is written again: every F16
//! and BF16 tensor widened to F32, which is exact, the rest as stored, in
//! the canonical sorted form torch-convert writes.
//!
//! Tied weights, two keys of a `torch.save` checkpoint over one storage
//! (an input embedding and the output layer tied to it), are written once:
//! [`untied`] leaves out each alias the bundle's tensor names never read,
//! once they are known. Safetensors refuses overlapping tensors, so the
//! alias would otherwise take the tie's bytes a second time.

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};
use turbo::safetensors::{self, Dtype};

use super::Dir;
use crate::Result;
use crate::torch::{self, Tensor};

/// Each tensor's dtype and shape, by name.
pub type Tensors = BTreeMap<String, (Dtype, Vec<u64>)>;

/// Where the weights are, best first.
const SOURCES: [&str; 4] =
    ["model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json"];

/// The weights as the bundle carries them.
pub struct Weights {
    /// The checkpoint file they came from.
    pub source: String,
    /// The bytes of `weights/model.safetensors`.
    pub bytes: Vec<u8>,
    /// They are the source file's bytes, carried unchanged.
    pub carried: bool,
    /// An F16 or BF16 tensor was widened to F32.
    pub widened: bool,
    pub tensors: Tensors,
    /// The keys that shared one storage in the checkpoint (`torch::ties`).
    pub tied: Vec<Vec<String>>,
}

/// Find, read and write the checkpoint's weights.
pub fn load(dir: &Dir) -> Result<Weights> {
    let source = SOURCES
        .iter()
        .find(|s| dir.has(s))
        .ok_or_else(|| format!("the checkpoint has no weights: none of {}", SOURCES.join(", ")))?;
    let source = (*source).to_owned();
    let raw = dir.bytes(&source)?.expect("found above");
    if source == "model.safetensors" {
        // The core reads a header padded to 8 bytes, as safetensors writes
        // it; an older writer's unpadded header (xlm-roberta-base's) is
        // padded here and the file written again, as its recipe converts it.
        let padded = padded_header(&source, &raw)?;
        let bytes = padded.as_deref().unwrap_or(&raw);
        let file = safetensors::File::parse(&source, bytes).map_err(|e| e.message)?;
        let tensors = listing(file.iter().map(|(n, t)| (n, t.dtype, t.shape.clone())));
        if padded.is_none() && !tensors.values().any(|(d, _)| narrow(*d)) {
            drop(file);
            return Ok(Weights { source, bytes: raw, carried: true, widened: false, tensors, tied: Vec::new() });
        }
        let all = file
            .iter()
            .map(|(n, t)| {
                let shape = t.shape.iter().map(|&d| d as usize).collect();
                (n.to_owned(), Tensor { dtype: t.dtype, shape, data: t.data })
            })
            .collect();
        return written(source, &all, Vec::new());
    }
    if source.ends_with(".index.json") {
        // Each shard is read once, through `dir`, so the provenance names
        // the digest of exactly the bytes merged.
        let merged = torch::merge_shards(&source, &raw, |s| {
            dir.bytes(s)?.ok_or_else(|| format!("{source}: shard {s} is missing"))
        })?;
        let file = safetensors::File::parse(&source, &merged.bytes).map_err(|e| e.message)?;
        let all = file
            .iter()
            .map(|(n, t)| {
                let shape = t.shape.iter().map(|&d| d as usize).collect();
                (n.to_owned(), Tensor { dtype: t.dtype, shape, data: t.data })
            })
            .collect();
        return written(source, &all, merged.tied);
    }
    let all = torch::read(&raw).map_err(|e| format!("{source}: {e}"))?;
    let tied = torch::ties(&all);
    written(source, &all, tied)
}

/// `w` with each tied alias `names` (the bundle's tensor names) never
/// reads left out, and the aliases left out, each with the key kept. A
/// tie none of whose keys is read keeps every key.
pub fn untied(w: Weights, names: &Value) -> Result<(Weights, Vec<(String, String)>)> {
    let read = |k: &str| names.as_object().is_some_and(|n| n.values().any(|v| super::covers(v, k)));
    let mut left_out = Vec::new();
    for group in &w.tied {
        let Some(kept) = group.iter().find(|k| read(k)) else { continue };
        left_out.extend(group.iter().filter(|k| !read(k)).map(|k| (k.clone(), kept.clone())));
    }
    if left_out.is_empty() {
        return Ok((w, left_out));
    }
    let file = safetensors::File::parse(&w.source, &w.bytes).map_err(|e| e.message)?;
    let all = file
        .iter()
        .filter(|(n, _)| !left_out.iter().any(|(k, _)| k == n))
        .map(|(n, t)| {
            let shape = t.shape.iter().map(|&d| d as usize).collect();
            (n.to_owned(), Tensor { dtype: t.dtype, shape, data: t.data })
        })
        .collect();
    let again = written(w.source.clone(), &all, Vec::new())?;
    Ok((Weights { widened: w.widened, ..again }, left_out))
}

/// `raw` with its header padded with spaces to a multiple of 8 bytes, or
/// `None` when it already is.
fn padded_header(source: &str, raw: &[u8]) -> Result<Option<Vec<u8>>> {
    let n = raw.get(..8).map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")));
    let n = n.filter(|&n| n <= (raw.len() - 8) as u64).ok_or_else(|| format!("{source}: no safetensors header"))?;
    if n.is_multiple_of(8) {
        return Ok(None);
    }
    let (header, data) = raw[8..].split_at(n as usize);
    let mut out = n.next_multiple_of(8).to_le_bytes().to_vec();
    out.extend_from_slice(header);
    out.resize(8 + n.next_multiple_of(8) as usize, b' ');
    out.extend_from_slice(data);
    Ok(Some(out))
}

/// A float type widened to F32 when the weights are written.
fn narrow(d: Dtype) -> bool {
    matches!(d, Dtype::F16 | Dtype::Bf16)
}

fn listing<'a>(it: impl Iterator<Item = (&'a str, Dtype, Vec<u64>)>) -> Tensors {
    it.map(|(n, d, s)| (n.to_owned(), (d, s))).collect()
}

/// The tensors as one canonical sorted safetensors file, F16 and BF16
/// widened to F32.
fn written(source: String, all: &BTreeMap<String, Tensor<'_>>, tied: Vec<Vec<String>>) -> Result<Weights> {
    let mut header = BTreeMap::<String, Value>::new();
    let mut values = Vec::new();
    let mut widened = false;
    let mut tensors = Tensors::new();
    for (name, t) in all {
        let start = values.len();
        let dtype = match t.dtype {
            Dtype::F16 => {
                values.extend(
                    t.data.as_chunks::<2>().0.iter().flat_map(|c| half::f16::from_le_bytes(*c).to_f32().to_le_bytes()),
                );
                Dtype::F32
            }
            Dtype::Bf16 => {
                values.extend(
                    t.data.as_chunks::<2>().0.iter().flat_map(|c| half::bf16::from_le_bytes(*c).to_f32().to_le_bytes()),
                );
                Dtype::F32
            }
            d => {
                values.extend_from_slice(t.data);
                d
            }
        };
        widened |= dtype != t.dtype;
        let shape: Vec<u64> = t.shape.iter().map(|&n| n as u64).collect();
        header.insert(
            name.clone(),
            json!({"dtype": dtype.name(), "shape": shape, "data_offsets": [start, values.len()]}),
        );
        tensors.insert(name.clone(), (dtype, shape));
    }
    let mut h = serde_json::to_vec(&header).expect("a JSON map of strings and numbers");
    h.resize(h.len().next_multiple_of(8), b' ');
    let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
    bytes.extend(h);
    bytes.extend(values);
    Ok(Weights { source, bytes, carried: false, widened, tensors, tied })
}

/// Each family's tensor roles and the names upstream gives them, after
/// the prefix a task class adds (`bert.`, `roberta.`, `model.`,
/// `deberta.`). The first is the word embedding table, which finds the
/// prefix.
const BERT: &[(&str, &str)] = &[
    ("word_embeddings", "embeddings.word_embeddings.weight"),
    ("position_embeddings", "embeddings.position_embeddings.weight"),
    ("token_type_embeddings", "embeddings.token_type_embeddings.weight"),
    ("embeddings_ln_weight", "embeddings.LayerNorm.weight"),
    ("embeddings_ln_bias", "embeddings.LayerNorm.bias"),
    ("q_weight", "encoder.layer.{layer}.attention.self.query.weight"),
    ("q_bias", "encoder.layer.{layer}.attention.self.query.bias"),
    ("k_weight", "encoder.layer.{layer}.attention.self.key.weight"),
    ("k_bias", "encoder.layer.{layer}.attention.self.key.bias"),
    ("v_weight", "encoder.layer.{layer}.attention.self.value.weight"),
    ("v_bias", "encoder.layer.{layer}.attention.self.value.bias"),
    ("attn_out_weight", "encoder.layer.{layer}.attention.output.dense.weight"),
    ("attn_out_bias", "encoder.layer.{layer}.attention.output.dense.bias"),
    ("attn_ln_weight", "encoder.layer.{layer}.attention.output.LayerNorm.weight"),
    ("attn_ln_bias", "encoder.layer.{layer}.attention.output.LayerNorm.bias"),
    ("ffn_in_weight", "encoder.layer.{layer}.intermediate.dense.weight"),
    ("ffn_in_bias", "encoder.layer.{layer}.intermediate.dense.bias"),
    ("ffn_out_weight", "encoder.layer.{layer}.output.dense.weight"),
    ("ffn_out_bias", "encoder.layer.{layer}.output.dense.bias"),
    ("ffn_ln_weight", "encoder.layer.{layer}.output.LayerNorm.weight"),
    ("ffn_ln_bias", "encoder.layer.{layer}.output.LayerNorm.bias"),
];

const MODERNBERT: &[(&str, &str)] = &[
    ("word_embeddings", "embeddings.tok_embeddings.weight"),
    ("embeddings_ln_weight", "embeddings.norm.weight"),
    ("final_norm_weight", "final_norm.weight"),
    ("attn_ln_weight", "layers.{layer}.attn_norm.weight"),
    ("qkv_weight", "layers.{layer}.attn.Wqkv.weight"),
    ("attn_out_weight", "layers.{layer}.attn.Wo.weight"),
    ("ffn_ln_weight", "layers.{layer}.mlp_norm.weight"),
    ("ffn_in_weight", "layers.{layer}.mlp.Wi.weight"),
    ("ffn_out_weight", "layers.{layer}.mlp.Wo.weight"),
];

const NOMIC: &[(&str, &str)] = &[
    ("word_embeddings", "embeddings.word_embeddings.weight"),
    ("token_type_embeddings", "embeddings.token_type_embeddings.weight"),
    ("embeddings_ln_weight", "emb_ln.weight"),
    ("embeddings_ln_bias", "emb_ln.bias"),
    ("qkv_weight", "encoder.layers.{layer}.attn.Wqkv.weight"),
    ("attn_out_weight", "encoder.layers.{layer}.attn.out_proj.weight"),
    ("attn_ln_weight", "encoder.layers.{layer}.norm1.weight"),
    ("attn_ln_bias", "encoder.layers.{layer}.norm1.bias"),
    ("ffn_gate_weight", "encoder.layers.{layer}.mlp.fc12.weight"),
    ("ffn_up_weight", "encoder.layers.{layer}.mlp.fc11.weight"),
    ("ffn_out_weight", "encoder.layers.{layer}.mlp.fc2.weight"),
    ("ffn_ln_weight", "encoder.layers.{layer}.norm2.weight"),
    ("ffn_ln_bias", "encoder.layers.{layer}.norm2.bias"),
];

/// The artifact's `tensor_names` for `arch`'s family: every role whose
/// tensor the weights hold (in some layer, for a per-layer role), under
/// the one prefix the word embeddings have. The loader then requires each
/// role the family needs and checks every shape.
pub fn tensor_names(arch: &Value, tensors: &Tensors) -> Result<Value> {
    let family = arch["family"].as_str().unwrap_or_default();
    let roles = match family {
        "FAMILY_BERT" | "FAMILY_ROBERTA" => BERT,
        "FAMILY_MODERNBERT" => MODERNBERT,
        "FAMILY_NOMIC_BERT" => NOMIC,
        "FAMILY_DEBERTA_V2" => crate::deberta::TENSOR_ROLES,
        f => return Err(format!("no tensor names are known for {f}")),
    };
    let layers = arch["layers"].as_u64().ok_or("architecture.layers: missing")?;
    let anchor = roles[0].1;
    let prefixes: Vec<&str> =
        tensors.keys().filter_map(|k| k.strip_suffix(anchor)).filter(|p| p.is_empty() || p.ends_with('.')).collect();
    let prefix = match prefixes.as_slice() {
        [p] => *p,
        [] => return Err(format!("the weights have no {anchor} (the {family} word embeddings)")),
        many => return Err(format!("the weights hold {anchor} under several prefixes {many:?}; import one encoder")),
    };
    let mut names = Map::new();
    for (role, suffix) in roles {
        let name = format!("{prefix}{suffix}");
        let present = if name.contains("{layer}") {
            (0..layers).any(|l| tensors.contains_key(&name.replace("{layer}", &l.to_string())))
        } else {
            tensors.contains_key(&name)
        };
        if present {
            names.insert((*role).to_owned(), name.into());
        }
    }
    Ok(Value::Object(names))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bert_tensors(prefix: &str) -> Tensors {
        let mut t = Tensors::new();
        for (_, suffix) in BERT {
            for l in 0..2 {
                t.insert(format!("{prefix}{}", suffix.replace("{layer}", &l.to_string())), (Dtype::F32, vec![1]));
            }
        }
        t.insert(format!("{prefix}pooler.dense.weight"), (Dtype::F32, vec![1]));
        t
    }

    #[test]
    fn the_prefix_comes_from_the_word_embeddings_and_absent_roles_are_left_out() {
        let arch = json!({ "family": "FAMILY_BERT", "layers": 2 });
        let names = tensor_names(&arch, &bert_tensors("bert.")).unwrap();
        assert_eq!(names["word_embeddings"], "bert.embeddings.word_embeddings.weight");
        assert_eq!(names["q_weight"], "bert.encoder.layer.{layer}.attention.self.query.weight");
        assert_eq!(names.as_object().unwrap().len(), BERT.len());
        let mut t = bert_tensors("");
        t.retain(|k, _| !k.ends_with("query.bias"));
        let names = tensor_names(&arch, &t).unwrap();
        assert!(names.get("q_bias").is_none() && names.get("k_bias").is_some());
    }

    #[test]
    fn no_or_several_encoders_are_refused() {
        let arch = json!({ "family": "FAMILY_BERT", "layers": 2 });
        assert!(tensor_names(&arch, &Tensors::new()).unwrap_err().contains("word embeddings"));
        let mut t = bert_tensors("a.");
        t.extend(bert_tensors("b."));
        assert!(tensor_names(&arch, &t).unwrap_err().contains("several prefixes"));
        // A name that only ends the same way is not a prefix.
        let mut t = bert_tensors("");
        t.insert("xembeddings.word_embeddings.weight".into(), (Dtype::F32, vec![1]));
        assert!(tensor_names(&arch, &t).is_ok());
    }

    #[test]
    fn f16_and_bf16_are_widened_exactly_and_the_rest_kept() {
        let h: Vec<u8> = [1.5f32, -2.25].iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect();
        let b: Vec<u8> = [0.5f32, 3.0].iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect();
        let i: Vec<u8> = [7i64, 9].iter().flat_map(|v| v.to_le_bytes()).collect();
        let all = BTreeMap::from([
            ("a".to_owned(), Tensor { dtype: Dtype::F16, shape: vec![2], data: &h }),
            ("b".to_owned(), Tensor { dtype: Dtype::Bf16, shape: vec![2], data: &b }),
            ("c".to_owned(), Tensor { dtype: Dtype::I64, shape: vec![2], data: &i }),
        ]);
        let w = written("x".into(), &all, Vec::new()).unwrap();
        assert!(w.widened && !w.carried);
        let f = safetensors::File::parse("w", &w.bytes).unwrap();
        assert_eq!(f.get("a", Dtype::F32, 1).unwrap().f32s(), vec![1.5, -2.25]);
        assert_eq!(f.get("b", Dtype::F32, 1).unwrap().f32s(), vec![0.5, 3.0]);
        assert_eq!(f.tensor("c").unwrap().data, &i[..]);
        assert_eq!(w.tensors["c"], (Dtype::I64, vec![2]));
    }
}
