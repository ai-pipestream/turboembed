//! Each registered encoder's checkpoint files derive the manifest its
//! hand-written recipe states, field by field: the model block, task,
//! embed, tokenizer, architecture and the weights artifact (all but
//! `produced_by`, which depends on the weights file's bytes; forms.rs
//! holds the import to each recipe's form of it). The fixtures under
//! bundle/tests/data/import/ are the upstream files at each recipe's
//! commit, with tokenizer.json's vocabulary, merges and charsmap cut and
//! the weights listed by name, dtype and shape (README.md there).

use std::path::Path;

use serde_json::{Value, json};
use turbo::safetensors::Dtype;
use turbo_bundle::import::{self, Dir, Options, Tensors};

use crate::support::{json, root};

/// The weights a fixture's tensors.json lists.
fn listed(dir: &Path) -> Tensors {
    let all = [Dtype::I8, Dtype::I32, Dtype::I64, Dtype::F16, Dtype::Bf16, Dtype::F32, Dtype::F64];
    let t = json(&dir.join("tensors.json"));
    t.as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| {
            let dtype = *all.iter().find(|d| d.name() == v[0]).unwrap_or_else(|| panic!("{k}: dtype {}", v[0]));
            (k.clone(), (dtype, v[1].as_array().unwrap().iter().map(|n| n.as_u64().unwrap()).collect()))
        })
        .collect()
}

/// The fields a recipe states that the import derives.
fn stated(m: &Value) -> Value {
    let mut weights = m["artifacts"].as_array().unwrap().iter().find(|a| a["name"] == "weights-f32").unwrap().clone();
    let w = weights.as_object_mut().unwrap();
    w.remove("produced_by");
    w["backends"].as_array_mut().unwrap().sort_by_key(|b| b.as_str().unwrap().to_owned());
    json!({
        "bundle_version": m["bundle_version"],
        "model": m["model"],
        "task": m["task"],
        "embed": m["embed"],
        "tokenizer": m["tokenizer"],
        "architecture": m["architecture"],
        "artifacts": [weights],
        "reference_file": m["reference"]["file"],
    })
}

/// `recipe`'s checkpoint, in fixture `fixture`, with `edit` making the
/// command line its files leave unstated.
fn derives(recipe: &str, fixture: &str, edit: impl FnOnce(&mut Options)) {
    let want = json(&root().join(format!("bundle/recipes/{recipe}.json")))["manifest"].clone();
    let src = &want["model"]["source"];
    let mut opts = Options {
        id: want["model"]["id"].as_str().map(str::to_owned),
        revision: want["model"]["revision"].as_str().map(str::to_owned),
        source: Some((src["repository"].as_str().unwrap().to_owned(), src["commit"].as_str().unwrap().to_owned())),
        license: want["model"]["license"].as_str().map(str::to_owned),
        ..Options::default()
    };
    edit(&mut opts);
    let dir = root().join("bundle/tests/data/import").join(fixture);
    let got = import::derive(&Dir::new(&dir), &listed(&dir), &opts).unwrap_or_else(|e| panic!("{recipe}: {e}"));
    let (got, want) = (stated(&got), stated(&want));
    for key in want.as_object().unwrap().keys() {
        assert_eq!(got[key], want[key], "{recipe}: {key}");
    }
}

fn some(s: &str) -> Option<String> {
    Some(s.to_owned())
}

const BGE_QUERY: &str = "Represent this sentence for searching relevant passages: ";

#[test]
fn all_minilm_l6_v2() {
    derives("all-minilm-l6-v2", "all-minilm-l6-v2", |_| {});
}

#[test]
fn bge_small_base_and_large_en_v1_5() {
    for name in ["bge-small-en-v1.5", "bge-base-en-v1.5", "bge-large-en-v1.5"] {
        derives(name, name, |o| o.prefix_query = some(BGE_QUERY));
    }
}

#[test]
fn bge_m3_at_512_and_8192() {
    // sentence_bert_config.json says 8192; the 512 recipe cuts it.
    derives("bge-m3", "bge-m3", |o| o.max_seq = Some(512));
    derives("bge-m3-8192", "bge-m3", |_| {});
}

#[test]
fn granite_embedding_30m_english() {
    derives("granite-embedding-30m-english", "granite-embedding-30m-english", |_| {});
}

#[test]
fn granite_embedding_small_english_r2() {
    // No Normalize module: the vectors are not normalized, as the card says.
    derives("granite-embedding-small-english-r2", "granite-embedding-small-english-r2", |_| {});
}

#[test]
fn granite_embedding_97m_multilingual_r2() {
    // A SiLU gate, GPT-OSS's o200k Split before ByteLevel, no unknown
    // token, CLS pooling with include_prompt false, and a Normalize
    // module; max_batch from the importer's token budget at 32768.
    derives("granite-embedding-97m-multilingual-r2", "granite-embedding-97m-multilingual-r2", |_| {});
}

#[test]
fn modernbert_base() {
    // No sentence-transformers files: pooling and normalization are given.
    derives("modernbert-base", "modernbert-base", |o| {
        o.pooling = some("mean");
        o.normalize = some("none");
    });
}

#[test]
fn nomic_embed_text_v1_5() {
    derives("nomic-embed-text-v1.5", "nomic-embed-text-v1.5", |o| {
        o.prefix_query = some("search_query: ");
        o.prefix_document = some("search_document: ");
    });
}

#[test]
fn xlm_roberta_base() {
    // Saved before special_tokens_map.json: config.json names the padding
    // token, and nothing names the mask token.
    derives("xlm-roberta-base", "xlm-roberta-base", |o| {
        o.pooling = some("mean");
        o.normalize = some("none");
        o.max_batch = Some(32);
        o.mask_token = some("<mask>");
    });
}
