//! Tied weights (two keys of a `torch.save` checkpoint over one storage,
//! as an MLM head's decoder is tied to the word embeddings) are written
//! once: the alias the bundle's tensor names never read is left out, and
//! the weights artifact says so, as does the derived recipe, whose
//! conversion leaves the same alias out, from a sharded checkpoint's index
//! too. A tie none of whose keys is read keeps every key.
//! `bundle/reference/test_import_round_trip.py` runs that conversion on an
//! import's derived recipe and compares the tensors.

use std::fs;
use std::path::Path;

use serde_json::{Value, json};
use turbo::safetensors::Dtype;
use turbo_bundle::convert;
use turbo_bundle::import::{self, Options};
use turbo_bundle::recipe::Recipe;

use crate::support::{json, reference, root, scratch, tensors, tiny_bert, torch_zip_tied};

type Tensor = (String, Dtype, Vec<u64>, Vec<u8>);

/// The decoder alias sorts before the word embeddings it is tied to, as
/// RoBERTa's `lm_head.decoder.weight` sorts before `roberta.embeddings.`:
/// the key kept is the one read, not the first.
const DECODER: (&str, &str) = ("cls.predictions.decoder.weight", "embeddings.word_embeddings.weight");

/// An unread head tied to another unread head.
const HEAD: (&str, &str) = ("head.decoder.weight", "head.dense.weight");

/// The small BERT's weights, and an unread head of its own.
fn checkpoint() -> Vec<Tensor> {
    let path = root().join("testdata/tiny-bert-bundle/weights/model.safetensors");
    let mut all = tensors(&fs::read(path).unwrap());
    let head: Vec<u8> = [0.25f32, -0.5, 1.0, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    all.push((HEAD.1.to_owned(), Dtype::F32, vec![2, 2], head));
    all
}

/// The import of the small BERT with its weights as `files`: the bundle's
/// weights file and its manifest.
fn imported(d: &Path, name: &str, files: &[(&str, Vec<u8>)]) -> (Vec<u8>, Value) {
    let ckpt = tiny_bert(&d.join(name));
    fs::remove_file(ckpt.join("model.safetensors")).unwrap();
    for (path, bytes) in files {
        fs::write(ckpt.join(path), bytes).unwrap();
    }
    let out = d.join(format!("{name}-bundle"));
    import::import(&ckpt, &out, &Options::default()).unwrap_or_else(|e| panic!("{name}: {e}"));
    (fs::read(out.join("weights/model.safetensors")).unwrap(), json(&out.join("manifest.json")))
}

/// The weights artifact's `produced_by` in the recipe the import of
/// `name` derived.
fn recipe_made(d: &Path, name: &str) -> Value {
    json(&import::recipe_path(&d.join(format!("{name}-bundle"))))["manifest"]["artifacts"][0]["produced_by"].clone()
}

fn names(weights: &[u8]) -> Vec<String> {
    tensors(weights).into_iter().map(|t| t.0).collect()
}

#[test]
fn a_tied_alias_the_bundle_never_reads_is_written_once() {
    let d = scratch("tied").until_exit();
    let all = checkpoint();
    let (untied, plain) = imported(&d, "untied", &[("pytorch_model.bin", torch_zip_tied(&all, &[HEAD]))]);
    let (tied, m) = imported(&d, "tied", &[("pytorch_model.bin", torch_zip_tied(&all, &[DECODER, HEAD]))]);

    // The same bytes as the checkpoint without the alias: the word
    // embeddings once, under the key the tensor names read.
    assert_eq!(tied.len(), untied.len(), "the decoder alias takes no bytes");
    assert!(tied == untied, "the weights are the untied checkpoint's");
    let kept = names(&tied);
    assert!(!kept.contains(&DECODER.0.to_owned()), "{kept:?}");
    assert!(kept.contains(&DECODER.1.to_owned()));
    assert_eq!(m["artifacts"][0]["tensor_names"]["word_embeddings"], DECODER.1);
    // Neither head key is read, so that tie keeps both, each with its bytes.
    assert!(kept.contains(&HEAD.0.to_owned()) && kept.contains(&HEAD.1.to_owned()), "{kept:?}");

    let args = m["artifacts"][0]["produced_by"]["args"].as_array().unwrap();
    let said = format!("tied: {} left out, {} kept", DECODER.0, DECODER.1);
    assert!(args.iter().any(|a| a == &json!(said)), "{args:?}");
    assert!(!plain["artifacts"][0]["produced_by"]["args"].to_string().contains("tied:"));
    let refs = |name: &str| reference(&d.join(format!("{name}-bundle/reference/reference.safetensors")));
    assert_eq!(refs("tied").vectors, refs("untied").vectors);

    // The derived recipe leaves the same alias out when the bundle is
    // made again (bin_to_safetensors.py), and the tie no key of which is
    // read is written per key there too.
    assert_eq!(recipe_made(&d, "tied"), json!({ "upstream": "pytorch_model.bin", "tied_left_out": [DECODER.0] }));
    assert_eq!(recipe_made(&d, "untied"), json!({ "upstream": "pytorch_model.bin" }));
    let recipe = Recipe::load(&import::recipe_path(&d.join("tied-bundle"))).unwrap();
    let conversions = convert::conversions(&recipe).unwrap();
    let [c] = conversions.as_slice() else { panic!("{conversions:?}") };
    assert_eq!((c.script, c.from_file.as_str()), (convert::BIN_TO_SAFETENSORS, "pytorch_model.bin"));
    assert_eq!(c.args, [format!("tied_left_out={}", DECODER.0)]);
}

#[test]
fn a_tie_inside_a_shard_is_written_once_too() {
    let d = scratch("tied-sharded").until_exit();
    let all = checkpoint();
    let shard = "pytorch_model-00001-of-00001.bin";
    let mut map = serde_json::Map::new();
    for name in all.iter().map(|t| t.0.as_str()).chain([DECODER.0, HEAD.0]) {
        map.insert(name.to_owned(), shard.into());
    }
    let index = serde_json::to_vec(&json!({ "weight_map": map })).unwrap();
    let (sharded, m) = imported(
        &d,
        "sharded",
        &[("pytorch_model.bin.index.json", index), (shard, torch_zip_tied(&all, &[DECODER, HEAD]))],
    );
    let (single, _) = imported(&d, "single", &[("pytorch_model.bin", torch_zip_tied(&all, &[HEAD]))]);
    assert_eq!(sharded.len(), single.len());
    assert!(sharded == single, "the shard's tie is written as the single file's");
    assert!(m["artifacts"][0]["produced_by"]["args"].to_string().contains(&format!("tied: {} left out", DECODER.0)));
    assert_eq!(
        recipe_made(&d, "sharded"),
        json!({ "upstream": "pytorch_model.bin.index.json", "tied_left_out": [DECODER.0] })
    );
    // Made again, the weights come from the index: bin_to_safetensors.py
    // reads the shards it maps, the shard next to it among the upstream
    // files the recipe fetches.
    let recipe = Recipe::load(&import::recipe_path(&d.join("sharded-bundle"))).unwrap();
    assert!(recipe.upstream.iter().any(|u| u.path == shard && u.to.is_none()), "{:?}", recipe.upstream);
    let conversions = convert::conversions(&recipe).unwrap();
    let [c] = conversions.as_slice() else { panic!("{conversions:?}") };
    assert_eq!((c.script, c.from_file.as_str()), (convert::BIN_TO_SAFETENSORS, "pytorch_model.bin.index.json"));
    assert_eq!(c.args, [format!("tied_left_out={}", DECODER.0)]);
}
