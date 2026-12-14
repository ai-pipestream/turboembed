//! Every form a checkpoint's weights come in gives the same bundle: a
//! single F32 safetensors file is carried unchanged; an unpadded header,
//! F16 or BF16 tensors, a `torch.save` zip and sharded indexes are
//! written again as one F32 file, and the weights artifact says how, in
//! the form the registered recipes use for the same case.

use std::fs;
use std::path::PathBuf;

use serde_json::{Value, json};
use turbo::safetensors::Dtype;
use turbo_bundle::import::{self, Options};

use crate::support::{Reference, json, reference, root, safetensors, scratch, tensors, tiny_bert, torch_zip};

type Tensor = (String, Dtype, Vec<u64>, Vec<u8>);

struct Imported {
    out: PathBuf,
    manifest: Value,
    recipe: Value,
    reference: Reference,
}

/// The small BERT's checkpoint with its weights replaced by `files`.
fn imported(name: &str, files: &[(&str, Vec<u8>)]) -> Imported {
    let d = scratch(&format!("form-{name}")).until_exit();
    let ckpt = tiny_bert(&d);
    if !files.is_empty() {
        fs::remove_file(ckpt.join("model.safetensors")).unwrap();
    }
    for (path, bytes) in files {
        fs::write(ckpt.join(path), bytes).unwrap();
    }
    let out = d.join("bundle");
    import::import(&ckpt, &out, &Options::default()).unwrap_or_else(|e| panic!("{name}: {e}"));
    let manifest = json(&out.join("manifest.json"));
    let recipe = json(&import::recipe_path(&out));
    let reference = reference(&out.join("reference/reference.safetensors"));
    Imported { out, manifest, recipe, reference }
}

/// The small BERT's weights, as testdata keeps them.
fn original() -> Vec<Tensor> {
    tensors(&fs::read(root().join("testdata/tiny-bert-bundle/weights/model.safetensors")).unwrap())
}

/// The bundle's weights, by name, as F32 values.
fn weights(i: &Imported) -> Vec<(String, Vec<u64>, Vec<u8>)> {
    let bytes = fs::read(i.out.join("weights/model.safetensors")).unwrap();
    tensors(&bytes)
        .into_iter()
        .map(|(n, d, s, b)| {
            assert!(matches!(d, Dtype::F32 | Dtype::I64), "{n}: {}", d.name());
            (n, s, b)
        })
        .collect()
}

fn values_of(ts: &[Tensor]) -> Vec<(String, Vec<u64>, Vec<u8>)> {
    let mut v: Vec<_> = ts.iter().map(|(n, _, s, b)| (n.clone(), s.clone(), b.clone())).collect();
    v.sort();
    v
}

/// The weights artifact's `produced_by` in the bundle and in the recipe.
fn made(i: &Imported) -> (Value, Value) {
    (i.manifest["artifacts"][0]["produced_by"].clone(), i.recipe["manifest"]["artifacts"][0]["produced_by"].clone())
}

/// `ts` with every F32 tensor rounded through `narrow` and back, and the
/// same tensors stored narrow under `dtype`.
fn rounded(
    ts: &[Tensor],
    dtype: Dtype,
    narrow: fn(f32) -> [u8; 2],
    widen: fn([u8; 2]) -> f32,
) -> (Vec<Tensor>, Vec<Tensor>) {
    let (mut wide, mut thin) = (Vec::new(), Vec::new());
    for (n, d, s, b) in ts {
        if *d != Dtype::F32 {
            wide.push((n.clone(), *d, s.clone(), b.clone()));
            thin.push((n.clone(), *d, s.clone(), b.clone()));
            continue;
        }
        let halves: Vec<[u8; 2]> = b.as_chunks::<4>().0.iter().map(|c| narrow(f32::from_le_bytes(*c))).collect();
        wide.push((n.clone(), Dtype::F32, s.clone(), halves.iter().flat_map(|h| widen(*h).to_le_bytes()).collect()));
        thin.push((n.clone(), dtype, s.clone(), halves.concat()));
    }
    (wide, thin)
}

#[test]
fn a_padded_f32_safetensors_file_is_carried_and_an_unpadded_one_written_again() {
    let carried = imported("carried", &[]);
    assert_eq!(made(&carried), (Value::Null, Value::Null));
    let model =
        carried.recipe["upstream"].as_array().unwrap().iter().find(|u| u["path"] == "model.safetensors").unwrap();
    assert_eq!(model["to"], "weights/model.safetensors");

    // xlm-roberta-base's header is 24532 bytes: the core refuses an
    // unpadded header, so its recipe converts the file.
    let mut unpadded = safetensors(&original());
    let n = u64::from_le_bytes(unpadded[..8].try_into().unwrap());
    unpadded.splice(8 + n as usize..8 + n as usize, *b"    ");
    unpadded[..8].copy_from_slice(&(n + 4).to_le_bytes());
    assert_ne!((n + 4) % 8, 0);
    let written = imported("unpadded", &[("model.safetensors", unpadded)]);
    let (sealed, recipe) = made(&written);
    assert_eq!(recipe, json!({ "upstream": "model.safetensors" }));
    assert_eq!(sealed["args"], json!(["import", "model.safetensors", "weights/model.safetensors"]));
    assert_eq!(sealed["reproducible"], true);
    let model =
        written.recipe["upstream"].as_array().unwrap().iter().find(|u| u["path"] == "model.safetensors").unwrap();
    assert!(model.get("to").is_none(), "a written file is not carried: {model}");
    assert_eq!(weights(&written), values_of(&original()));
    assert_eq!(written.reference.vectors, carried.reference.vectors);
}

#[test]
fn f16_and_bf16_weights_are_widened_exactly() {
    let f16 = |x: f32| half::f16::from_f32(x).to_le_bytes();
    let f16w = |b: [u8; 2]| half::f16::from_le_bytes(b).to_f32();
    let bf16 = |x: f32| half::bf16::from_f32(x).to_le_bytes();
    let bf16w = |b: [u8; 2]| half::bf16::from_le_bytes(b).to_f32();
    for (name, dtype, narrow, widen) in
        [("f16", Dtype::F16, f16 as fn(f32) -> [u8; 2], f16w as fn([u8; 2]) -> f32), ("bf16", Dtype::Bf16, bf16, bf16w)]
    {
        let (wide, thin) = rounded(&original(), dtype, narrow, widen);
        let carried = imported(&format!("{name}-as-f32"), &[("model.safetensors", safetensors(&wide))]);
        let widened = imported(name, &[("model.safetensors", safetensors(&thin))]);
        // granite-embedding-30m-english ships BF16; its recipe widens it.
        let (sealed, recipe) = made(&widened);
        assert_eq!(recipe, json!({ "upstream": "model.safetensors", "dtype": "DTYPE_F32" }), "{name}");
        assert_eq!(
            sealed["args"],
            json!(["import", "model.safetensors", "weights/model.safetensors", "dtype=float32"])
        );
        assert_eq!(weights(&widened), values_of(&wide), "{name}");
        assert_eq!(widened.reference.vectors, carried.reference.vectors, "{name}");
    }
}

#[test]
fn torch_zips_and_sharded_indexes_give_the_carried_bundle() {
    let all = original();
    let carried = imported("baseline", &[]);
    let f32_only: Vec<Tensor> = all.iter().filter(|t| t.1 == Dtype::F32).cloned().collect();
    assert_eq!(f32_only.len(), all.len(), "the small BERT holds only F32 tensors");

    // bge-m3 ships pytorch_model.bin; its recipe converts it.
    let bin = imported("bin", &[("pytorch_model.bin", torch_zip(&all))]);
    assert_eq!(made(&bin).1, json!({ "upstream": "pytorch_model.bin" }));
    assert_eq!(weights(&bin), values_of(&all));
    assert_eq!(bin.reference.vectors, carried.reference.vectors);

    let (first, second) = all.split_at(all.len() / 2);
    let total: usize = all.iter().map(|t| t.3.len()).sum();
    let index = |a: &str, b: &str| {
        let mut map = serde_json::Map::new();
        for (n, ..) in first {
            map.insert(n.clone(), a.into());
        }
        for (n, ..) in second {
            map.insert(n.clone(), b.into());
        }
        serde_json::to_vec(&json!({ "metadata": { "total_size": total }, "weight_map": map })).unwrap()
    };
    for (kind, a, b, shard) in [
        (
            "bin",
            "pytorch_model-00001-of-00002.bin",
            "pytorch_model-00002-of-00002.bin",
            torch_zip as fn(&[Tensor]) -> Vec<u8>,
        ),
        ("safetensors", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", safetensors),
    ] {
        let index_name = if kind == "bin" { "pytorch_model.bin.index.json" } else { "model.safetensors.index.json" };
        let sharded =
            imported(&format!("sharded-{kind}"), &[(index_name, index(a, b)), (a, shard(first)), (b, shard(second))]);
        let (sealed, recipe) = made(&sharded);
        assert_eq!(recipe, json!({ "upstream": index_name }), "{kind}");
        assert_eq!(sealed["args"][1], index_name);
        // The provenance names every shard the weights came from.
        let read: Vec<&str> =
            sharded.recipe["upstream"].as_array().unwrap().iter().map(|u| u["path"].as_str().unwrap()).collect();
        assert!(read.contains(&a) && read.contains(&b), "{read:?}");
        assert_eq!(weights(&sharded), values_of(&all), "{kind}");
        assert_eq!(sharded.reference.vectors, carried.reference.vectors, "{kind}");
    }
}
