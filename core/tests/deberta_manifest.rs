//! The manifest's rules for FAMILY_DEBERTA_V2's architecture, on the tiny
//! BERT bundle's manifest made into a DeBERTa-v2 one.

use serde_json::{Value, json};
use turbo::manifest::Manifest;

fn bert() -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/tiny-bert-bundle/manifest.json");
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn deberta() -> Value {
    let mut m = bert();
    let a = &mut m["architecture"];
    a["family"] = "FAMILY_DEBERTA_V2".into();
    a["position_embedding"] = "POSITION_RELATIVE".into();
    a["token_types"] = 0.into();
    a["relative"] = json!({ "position_buckets": 256, "max_relative_positions": 512 });
    let names = m["artifacts"][0]["tensor_names"].as_object_mut().unwrap();
    names.remove("position_embeddings");
    names.remove("token_type_embeddings");
    names.insert("relative_embeddings".into(), "encoder.rel_embeddings.weight".into());
    names.insert("relative_ln_weight".into(), "encoder.LayerNorm.weight".into());
    names.insert("relative_ln_bias".into(), "encoder.LayerNorm.bias".into());
    m
}

fn refusal(m: &Value) -> String {
    match Manifest::parse(&serde_json::to_vec(m).unwrap()) {
        Ok(_) => panic!("accepted {}", m["architecture"]),
        Err(e) => e.message,
    }
}

#[test]
fn a_deberta_architecture_parses() {
    let m = Manifest::parse(&serde_json::to_vec(&deberta()).unwrap()).unwrap();
    let r = m.architecture.unwrap().relative.unwrap();
    assert_eq!((r.position_buckets, r.max_relative_positions), (256, 512));
}

#[test]
fn a_bert_architecture_takes_no_relative_positions() {
    let mut m = bert();
    m["architecture"]["relative"] = json!({ "position_buckets": 256, "max_relative_positions": 512 });
    assert!(refusal(&m).contains("POSITION_ABSOLUTE"));
    let mut m = bert();
    m["architecture"]["position_embedding"] = "POSITION_RELATIVE".into();
    assert!(refusal(&m).contains("POSITION_ABSOLUTE"));
}

#[test]
fn a_deberta_architecture_needs_its_relative_geometry() {
    let mut m = deberta();
    m["architecture"].as_object_mut().unwrap().remove("relative");
    assert!(refusal(&m).contains("architecture.relative"));
    let mut m = deberta();
    m["architecture"]["position_embedding"] = "POSITION_ABSOLUTE".into();
    assert!(refusal(&m).contains("POSITION_RELATIVE"));
    let mut m = deberta();
    m["architecture"]["token_types"] = 2.into();
    assert!(refusal(&m).contains("no token types"));
    for buckets in [0, 2, 7, 8192] {
        let mut m = deberta();
        m["architecture"]["relative"]["position_buckets"] = buckets.into();
        assert!(refusal(&m).contains("position_buckets"), "{buckets}");
    }
    for max in [129, 65537] {
        let mut m = deberta();
        m["architecture"]["relative"]["max_relative_positions"] = max.into();
        assert!(refusal(&m).contains("max_relative_positions"), "{max}");
    }
}

#[test]
fn a_deberta_model_rejects_unsupported_graphs() {
    let mut m = deberta();
    m["artifacts"][0]["format"] = "FORMAT_ONNX".into();
    let e = refusal(&m);
    assert!(e.contains("FAMILY_DEBERTA_V2 requires raw weights"), "{e}");
}

#[test]
fn a_deberta_encoder_accepts_a_hidden_state_hef() {
    let mut m = deberta();
    let mut file = m["files"][0].clone();
    file["path"] = "hailo/encoder.hef".into();
    m["files"].as_array_mut().unwrap().push(file);
    m["artifacts"].as_array_mut().unwrap().push(json!({
        "name": "encoder-hailo8", "format": "FORMAT_HEF", "target": "hailo8",
        "backends": ["hailo"], "files": ["hailo/encoder.hef"], "fixed_seq": 16, "fixed_batch": 1,
        "compute_dtype": "DTYPE_I8", "graph_input": "INPUT_EMBEDDINGS",
        "graph_output": "OUTPUT_HIDDEN_STATES", "host_weights": "weights-f32"
    }));
    Manifest::parse(&serde_json::to_vec(&m).unwrap()).unwrap();
    m["artifacts"][1]["graph_input"] = "INPUT_TOKEN_IDS".into();
    assert!(refusal(&m).contains("embeddings-to-hidden-states HEF"));
}

#[test]
fn a_deberta_artifact_names_no_absolute_tables() {
    for role in ["position_embeddings", "token_type_embeddings"] {
        let mut m = deberta();
        m["artifacts"][0]["tensor_names"][role] = "embeddings.unused.weight".into();
        let e = refusal(&m);
        assert!(e.contains(&format!("FAMILY_DEBERTA_V2 has no {role}")), "{e}");
    }
}

#[test]
fn a_deberta_architecture_is_at_most_the_encoders_longest_sequence() {
    let mut m = deberta();
    m["architecture"]["max_positions"] = 8192.into();
    assert!(refusal(&m).contains("architecture.max_positions: 8192"));
}

#[test]
fn two_hailo_files_are_an_ordered_s32_multilingual_encoder() {
    let mut m = deberta();
    let a = &mut m["architecture"];
    a["layers"] = 12.into();
    a["hidden"] = 768.into();
    a["heads"] = 12.into();
    a["intermediate"] = 3072.into();
    m["embed"]["dim"] = 768.into();
    for (name, digit) in [("prefix.hef", "a"), ("suffix.hef", "b")] {
        let mut file = m["files"][0].clone();
        file["path"] = name.into();
        file["sha256"] = digit.repeat(64).into();
        m["files"].as_array_mut().unwrap().push(file);
    }
    m["artifacts"].as_array_mut().unwrap().push(json!({
        "name": "multilingual-s32", "format": "FORMAT_HEF_PAIR", "target": "hailo8",
        "backends": ["hailo"], "files": ["prefix.hef", "suffix.hef"], "fixed_seq": 32, "fixed_batch": 1,
        "compute_dtype": "DTYPE_I8", "graph_input": "INPUT_EMBEDDINGS",
        "graph_output": "OUTPUT_HIDDEN_STATES", "host_weights": "weights-f32"
    }));
    Manifest::parse(&serde_json::to_vec(&m).unwrap()).unwrap();
    let mut duplicate = m.clone();
    let suffix = duplicate["files"].as_array_mut().unwrap().last_mut().unwrap();
    suffix["sha256"] = "a".repeat(64).into();
    assert!(refusal(&duplicate).contains("two distinct ordered Hailo-8 HEFs"));
    for (key, value) in [
        ("files", json!(["prefix.hef"])),
        ("files", json!(["prefix.hef", "prefix.hef"])),
        ("target", json!("hailo10h")),
        ("fixed_seq", json!(64)),
        ("fixed_batch", json!(2)),
        ("compute_dtype", json!("DTYPE_F32")),
        ("backends", json!(["cpu"])),
    ] {
        let mut changed = m.clone();
        changed["artifacts"][1][key] = value;
        assert!(refusal(&changed).contains("two distinct ordered Hailo-8 HEFs"), "{key}");
    }
    m["architecture"]["layers"] = 6.into();
    assert!(refusal(&m).contains("two distinct ordered Hailo-8 HEFs"));
}
