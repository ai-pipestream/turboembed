//! The small BERT in testdata with seeded heads, as the tagger crate's
//! tests build it: a part-of-speech head, an entity head, a dependency
//! parser head and a lemmatizer head reading the part-of-speech tags,
//! and on request a relation classifier, span classifier, morphology,
//! language-specific tag, sentence boundary, token split or coreference
//! head.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use turbo::bundle::sha256_hex;
use turbo::head::{boundary, coref, lemmatizer, parser, relation, span, split, tagger};
use turbo::manifest::{HeadKind, HeadSpec};
use turbo_scratch::Scratch;

pub const TEXT: &str = "Ann met Bob in Paris , and the quiet old dog slept by the river .";

pub fn tiny() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/tiny-bert-bundle")
}

/// The lemmatizer head's trees: keep the word, drop a final s, drop a
/// final ed, and met to meet.
pub const LEMMA_TREES: [&str; 4] =
    ["(m 0 0 () ())", "(m 0 1 () (s 's' ''))", "(m 0 2 () (s 'ed' ''))", "(s 'met' 'meet')"];

pub fn heads() -> Value {
    json!([
        {
            "name": "pos", "layer": "turboembed:pos", "kind": "HEAD_TOKEN_TAGGER",
            "labels": ["NOUN", "VERB", "DET", "ADJ", "PUNCT"], "scheme": "SCHEME_TAGS",
            "word_pooling": "WORD_POOLING_MEAN", "decode": "DECODE_ARGMAX", "artifact": "weights-f32", "tensor_prefix": "heads.pos"
        },
        {
            "name": "ner", "layer": "turboembed:entities", "kind": "HEAD_TOKEN_TAGGER",
            "labels": ["O", "B-PER", "I-PER", "B-LOC", "I-LOC"], "scheme": "SCHEME_BIO",
            "word_pooling": "WORD_POOLING_FIRST", "adapter": {"bilstm": {"hidden": 4, "layers": 1}},
            "decode": "DECODE_CRF", "artifact": "weights-f32", "tensor_prefix": "heads.ner"
        },
        {
            "name": "deps", "layer": "turboembed:dependencies", "kind": "HEAD_BIAFFINE_PARSER",
            "labels": ["root", "nsubj", "obj", "det", "amod", "punct"], "scheme": "SCHEME_TAGS",
            "word_pooling": "WORD_POOLING_FIRST", "decode": "DECODE_MST", "biaffine": {"arc": 6, "rel": 4},
            "artifact": "weights-f32", "tensor_prefix": "heads.deps"
        },
        {
            "name": "lemma", "layer": "turboembed:lemmas", "kind": "HEAD_EDIT_TREE_LEMMATIZER",
            "labels": LEMMA_TREES, "scheme": "SCHEME_TAGS", "word_pooling": "WORD_POOLING_FIRST",
            "decode": "DECODE_EDIT_TREE", "pos_input": {"head": "pos", "labels": 5, "dim": 3},
            "artifact": "weights-f32", "tensor_prefix": "heads.lemma"
        }
    ])
}

/// Deterministic values in [-scale, scale).
pub fn values(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            (((s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

/// The tiny bundle with `edit` applied to its manifest and the tensors
/// of every head the edited manifest names, seeded.
pub fn bundle(name: &str, edit: impl FnOnce(&mut Value)) -> Scratch {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-kserve-heads-{}-{name}", std::process::id())));
    for f in ["tokenizer.json", "reference/reference.safetensors"] {
        fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
        fs::copy(tiny().join(f), dir.join(f)).unwrap();
    }
    let src = fs::read(tiny().join("weights/model.safetensors")).unwrap();
    let n = u64::from_le_bytes(src[..8].try_into().unwrap()) as usize;
    let mut header: serde_json::Map<String, Value> = serde_json::from_slice(&src[8..8 + n]).unwrap();
    header.remove("__metadata__");
    let mut data = src[8 + n..].to_vec();
    let mut m: Value = serde_json::from_slice(&fs::read(tiny().join("manifest.json")).unwrap()).unwrap();
    m["heads"] = heads();
    edit(&mut m);
    let mut seed = 1;
    for h in m["heads"].as_array().unwrap() {
        let spec: HeadSpec = serde_json::from_value(h.clone()).unwrap();
        let shapes = match spec.kind {
            HeadKind::BiaffineParser => parser::tensors(&spec, 32),
            HeadKind::EditTreeLemmatizer => lemmatizer::tensors(&spec, 32),
            HeadKind::SpanClassifier => span::tensors(&spec, 32),
            HeadKind::RelationClassifier => relation::tensors(&spec, 32),
            HeadKind::SentenceBoundary | HeadKind::SourceSentenceBoundaryV1 => boundary::tensors(&spec, 32),
            HeadKind::TokenSplit => split::tensors(&spec, 32),
            HeadKind::CorefRanker => coref::tensors(&spec, 32),
            _ => tagger::tensors(&spec, 32),
        };
        for (suffix, shape) in shapes {
            let count = shape.iter().product::<u64>() as usize;
            let start = data.len();
            data.extend(values(seed, count, 0.8).iter().flat_map(|v| v.to_le_bytes()));
            seed += 1;
            let name = format!("{}.{suffix}", spec.tensor_prefix);
            if header.contains_key(&name) {
                // A head sharing another's tensors.
                data.truncate(start);
                continue;
            }
            header.insert(name, json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}));
        }
    }
    let mut head = serde_json::to_vec(&header).unwrap();
    head.resize(head.len().next_multiple_of(8), b' ');
    let mut weights = (head.len() as u64).to_le_bytes().to_vec();
    weights.extend(head);
    weights.extend(data);
    fs::create_dir_all(dir.join("weights")).unwrap();
    fs::write(dir.join("weights/model.safetensors"), &weights).unwrap();
    let files = m["files"].as_array_mut().unwrap();
    let w = files.iter_mut().find(|f| f["path"] == "weights/model.safetensors").unwrap();
    w["size"] = json!(weights.len());
    w["sha256"] = json!(sha256_hex(&weights));
    fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    dir
}

/// Overwrites the tensors `{prefix}.{name}` of a bundle [`bundle`] built
/// with the values in `tensors` (a head trained in the test in place of
/// its seeded values), and the manifest's size and digest of the file.
pub fn set_tensors(dir: &Path, prefix: &str, tensors: &[(String, Vec<f32>)]) {
    let path = dir.join("weights/model.safetensors");
    let mut weights = fs::read(&path).unwrap();
    let n = u64::from_le_bytes(weights[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, Value> = serde_json::from_slice(&weights[8..8 + n]).unwrap();
    for (name, values) in tensors {
        let at = &header[&format!("{prefix}.{name}")]["data_offsets"];
        let (start, end) = (at[0].as_u64().unwrap() as usize, at[1].as_u64().unwrap() as usize);
        assert_eq!(end - start, values.len() * 4, "{prefix}.{name}");
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        weights[8 + n + start..8 + n + end].copy_from_slice(&bytes);
    }
    fs::write(&path, &weights).unwrap();
    let mut m: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let w = m["files"].as_array_mut().unwrap().iter_mut().find(|f| f["path"] == "weights/model.safetensors").unwrap();
    w["sha256"] = json!(sha256_hex(&weights));
    fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&m).unwrap()).unwrap();
}

/// A relation classifier head over entities of `types` (every type when
/// empty), as the tagger crate's tests spell it.
pub fn relation_head(types: &[&str]) -> Value {
    let dim = if types.is_empty() { 0 } else { 3 };
    json!({
        "name": "rels", "layer": "turboembed:relations", "kind": "HEAD_RELATION_CLASSIFIER",
        "labels": ["none", "met", "located_in"], "scheme": "SCHEME_TAGS", "word_pooling": "WORD_POOLING_FIRST",
        "decode": "DECODE_RELATIONS", "relation": {"mlp": 6, "entity_labels": types, "type_dim": dim},
        "artifact": "weights-f32", "tensor_prefix": "heads.rels"
    })
}

/// A span classifier head writing the entity layer.
pub fn span_head() -> Value {
    json!({
        "name": "mentions", "layer": "turboembed:entities", "kind": "HEAD_SPAN_CLASSIFIER",
        "labels": ["O", "PER", "LOC"], "scheme": "SCHEME_TAGS", "word_pooling": "WORD_POOLING_FIRST",
        "decode": "DECODE_SPANS_FLAT", "span": {"max_words": 3, "width_dim": 4},
        "artifact": "weights-f32", "tensor_prefix": "heads.mentions"
    })
}

/// A morphology head of feature-string tags.
pub fn morph_head() -> Value {
    json!({
        "name": "feats", "layer": "turboembed:feats", "kind": "HEAD_TOKEN_TAGGER",
        "labels": ["_", "Number=Sing", "Number=Plur", "Tense=Past"], "scheme": "SCHEME_TAGS",
        "word_pooling": "WORD_POOLING_MEAN", "decode": "DECODE_ARGMAX", "artifact": "weights-f32",
        "tensor_prefix": "heads.feats"
    })
}

/// A second tag head beside the universal one: a language's own tags
/// (the CoNLL-U XPOS column), as the English syntax bundle carries them.
pub fn xpos_head() -> Value {
    json!({
        "name": "xpos", "layer": "turboembed:xpos", "kind": "HEAD_TOKEN_TAGGER",
        "labels": ["NNP", "VBD", "IN", "DT", "JJ", "NN", "CC", ","], "scheme": "SCHEME_TAGS",
        "word_pooling": "WORD_POOLING_MEAN", "decode": "DECODE_ARGMAX", "artifact": "weights-f32",
        "tensor_prefix": "heads.xpos"
    })
}

/// A sentence boundary head.
pub fn sentence_head() -> Value {
    json!({
        "name": "sents", "layer": "turboembed:sentences", "kind": "HEAD_SENTENCE_BOUNDARY",
        "labels": ["inside", "last"], "scheme": "SCHEME_TAGS", "word_pooling": "WORD_POOLING_FIRST",
        "decode": "DECODE_ARGMAX", "artifact": "weights-f32", "tensor_prefix": "heads.sents"
    })
}

/// A token split head: keep a token, or split `and` and `del`.
pub fn split_head() -> Value {
    use turbo::head::edit_tree::EditTree;
    let label = |form: &str, words: &[&str]| {
        words.iter().map(|w| EditTree::mine(form, w).label()).collect::<Vec<_>>().join(" ")
    };
    json!({
        "name": "words", "layer": "turboembed:words", "kind": "HEAD_TOKEN_SPLIT",
        "labels": ["_", label("del", &["de", "el"]), label("and", &["an", "d"])], "scheme": "SCHEME_TAGS",
        "word_pooling": "WORD_POOLING_FIRST", "decode": "DECODE_EDIT_TREE", "artifact": "weights-f32",
        "tensor_prefix": "heads.words"
    })
}

/// A coreference ranker head over mentions of up to three words.
pub fn coref_head() -> Value {
    json!({
        "name": "coref", "layer": "turboembed:coref", "kind": "HEAD_COREF_RANKER",
        "labels": ["coref"], "scheme": "SCHEME_TAGS", "word_pooling": "WORD_POOLING_FIRST",
        "decode": "DECODE_ANTECEDENT", "span": {"max_words": 3, "width_dim": 3},
        "coref": {"dim": 6, "antecedents": 4}, "artifact": "weights-f32", "tensor_prefix": "heads.coref"
    })
}

/// A token split head that keeps every token but `didn't`, which its
/// seen lookup splits into `did` and `n't` whatever the seeded scorer
/// says: the contraction a UD treebank writes as two words (#4476).
pub fn contraction_head() -> Value {
    use turbo::head::edit_tree::EditTree;
    let split = ["did", "n't"].map(|w| EditTree::mine("didn't", w).label()).join(" ");
    json!({
        "name": "words", "layer": "turboembed:words", "kind": "HEAD_TOKEN_SPLIT",
        "labels": ["_", split], "scheme": "SCHEME_TAGS", "word_pooling": "WORD_POOLING_FIRST",
        "decode": "DECODE_EDIT_TREE", "seen": {"min_count": 1, "tokens": [{"token": "didn't", "label": split}]},
        "artifact": "weights-f32", "tensor_prefix": "heads.words"
    })
}
