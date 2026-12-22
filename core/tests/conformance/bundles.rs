//! The bundles the encoder output checks in tasks.rs run on. The small
//! testdata bundle carries only FORMAT_SAFETENSORS weights, which a backend
//! that loads compiled artifacts alone (npu, hailo) cannot load. There the
//! checks run on the BERT bundle TURBO_TEST_BUNDLE names: the device loads
//! the artifact it takes, and the f64 reference encoder reads the same
//! bundle's FORMAT_SAFETENSORS weights. Where both can run, both do.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};
use turbo::backend;

use super::{device_backend, named_bundle};
use crate::common::*;

static SERIAL: AtomicUsize = AtomicUsize::new(0);

/// Whether the device's backend loads FORMAT_SAFETENSORS.
fn loads_raw_weights(backend: &str) -> bool {
    let raw = backend::format_bit(backend::TURBO_FORMAT_SAFETENSORS);
    backend::linked().iter().find(|b| b.name() == backend).is_none_or(|b| b.formats() & raw != 0)
}

fn manifest_of(dir: &Path) -> Value {
    serde_json::from_slice(&fs::read(dir.join("manifest.json")).unwrap()).unwrap()
}

/// The index of the manifest's FORMAT_SAFETENSORS artifact.
pub fn raw_artifact(m: &Value) -> Option<usize> {
    m["artifacts"].as_array()?.iter().position(|a| a["format"] == "FORMAT_SAFETENSORS")
}

/// Why the f64 reference encoder cannot read `dir`, if it cannot.
fn unreadable(dir: &Path) -> Option<String> {
    let m = manifest_of(dir);
    if m["architecture"]["family"] != "FAMILY_BERT" {
        return Some(format!("the reference encoder is a BERT, and this is {}", m["architecture"]["family"]));
    }
    raw_artifact(&m).is_none().then(|| "it carries no FORMAT_SAFETENSORS weights for the reference encoder".into())
}

/// The small testdata bundle where the device loads it, and the bundle
/// TURBO_TEST_BUNDLE names where the reference encoder reads it.
pub fn encoder_bundles(check: &str) -> Vec<PathBuf> {
    let backend = device_backend();
    select(check, &backend, loads_raw_weights(&backend), named_bundle())
}

fn select(check: &str, backend: &str, raw: bool, named: Option<PathBuf>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if raw {
        dirs.push(tiny_bundle());
    } else {
        println!("{check}: skipped tiny-bert-bundle: the {backend} backend does not load FORMAT_SAFETENSORS");
    }
    if let Some(dir) = named {
        match unreadable(&dir) {
            None => dirs.push(dir),
            Some(why) => println!("{check}: {} is not checked here: {why}", dir.display()),
        }
    }
    // Hailo can check a HEF without raw weights through the pooled
    // reference cases. The NPU run requires the token and sparse checks.
    assert!(
        backend == "hailo" || !dirs.is_empty(),
        "{check}: the {backend} backend does not load the FORMAT_SAFETENSORS weights of testdata/tiny-bert-bundle; \
         set TURBO_TEST_BUNDLE to a BERT bundle with an artifact for it and FORMAT_SAFETENSORS weights \
         for the reference encoder"
    );
    dirs
}

#[test]
fn hailo_without_a_reference_bundle_skips_the_raw_fixture() {
    assert!(select("tokens", "hailo", false, None).is_empty());
    let rotary = testdata().join("tiny-modernbert-bundle");
    assert!(select("tokens", "hailo", false, Some(rotary)).is_empty());
}

#[test]
fn compiled_backends_select_only_the_named_bert_bundle() {
    let named = testdata().join("tiny-bert-segment-bundle");
    for backend in ["npu", "hailo"] {
        assert_eq!(select("tokens", backend, false, Some(named.clone())), std::slice::from_ref(&named));
    }
    assert_eq!(select("tokens", "cpu", true, None), [tiny_bundle()]);
}

#[test]
#[should_panic(expected = "set TURBO_TEST_BUNDLE")]
fn npu_must_have_a_reference_bundle() {
    select("tokens", "npu", false, None);
}

#[test]
#[should_panic(expected = "set TURBO_TEST_BUNDLE")]
fn npu_must_have_bert_weights_for_the_reference_encoder() {
    select("tokens", "npu", false, Some(testdata().join("tiny-modernbert-bundle")));
}

/// Derive the QA fixture from the sealed encoder. Preserve the source
/// ONNX and the IR's conversion receipt together. An embeddings-input
/// graph cannot represent the context segment's token type.
fn qa_artifacts(m: &Value) -> Vec<Value> {
    let all = m["artifacts"].as_array().unwrap();
    let mut artifacts = vec![all[raw_artifact(m).unwrap()].clone()];
    if let Some(ir) = all.iter().find(|a| {
        a["format"] == "FORMAT_OPENVINO_IR"
            && a["graph_input"] == "INPUT_TOKEN_IDS"
            && a["graph_output"] == "OUTPUT_HIDDEN_STATES"
            && a["backends"] == json!(["npu"])
    }) {
        if let Some(source) = ir["produced_by"]["from"].as_str() {
            let export = all.iter().find(|a| a["name"] == source).expect("the IR's source export");
            artifacts.push(export.clone());
        }
        artifacts.push(ir.clone());
    }
    artifacts
}

#[test]
fn qa_keeps_the_token_id_ir_and_its_source_export() {
    let raw = json!({"format": "FORMAT_SAFETENSORS"});
    let export = json!({"name": "onnx-f32", "format": "FORMAT_ONNX"});
    let ir = json!({
        "format": "FORMAT_OPENVINO_IR", "backends": ["npu"], "graph_input": "INPUT_TOKEN_IDS",
        "graph_output": "OUTPUT_HIDDEN_STATES", "produced_by": {"from": "onnx-f32"},
        "fixed_seq": 128, "fixed_batch": 1, "files": ["model.xml", "model.bin"]
    });
    let mut embeddings = ir.clone();
    embeddings["graph_input"] = "INPUT_EMBEDDINGS".into();
    let source = json!({"artifacts": [embeddings, export, ir, raw]});
    assert_eq!(qa_artifacts(&source), [raw, export, ir]);
}

/// An extractive QA bundle made from the BERT bundle `from`: its tokenizer,
/// its raw encoder with a seeded token head, its NPU IR if present, and
/// testdata/tiny-qa-reference's windowing and cases. Its reference file
/// holds every window of every case and the head's start and end logits
/// over the f64 encoder's states (common::PlainBert), which `lengths` and
/// `logits` repeat. It checks the device's encoder under the QA path, not
/// answers.
pub struct QaBundle {
    pub dir: PathBuf,
    /// Tokens in each window, in case order.
    pub lengths: Vec<usize>,
    /// Start and end logit of every token of every window, in turn.
    pub logits: Vec<f32>,
}

impl QaBundle {
    pub fn from(from: &Path, root: &Path) -> QaBundle {
        let m = manifest_of(from);
        let hidden = m["architecture"]["hidden"].as_u64().unwrap() as usize;
        let mut artifacts = qa_artifacts(&m);
        let tokenizer = m["tokenizer"]["file"].as_str().unwrap_or_else(|| panic!("{}: tokenizer.file", from.display()));
        let keep = |path: &Value| {
            artifacts.iter().any(|a| {
                a["files"].as_array().unwrap().contains(path)
                    || a["produced_by"]["inputs"].as_array().is_some_and(|files| files.contains(path))
            })
        };
        let dir = root.join("target/qa-tests").join(format!(
            "named-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut files: Vec<Value> = m["files"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|f| f["path"] == tokenizer || keep(&f["path"]))
            .cloned()
            .collect();
        for f in &files {
            let p = f["path"].as_str().unwrap();
            fs::create_dir_all(dir.join(p).parent().unwrap()).unwrap();
            fs::copy(from.join(p), dir.join(p)).unwrap();
        }
        let mut add = |path: &str, bytes: &[u8]| {
            fs::create_dir_all(dir.join(path).parent().unwrap()).unwrap();
            fs::write(dir.join(path), bytes).unwrap();
            files.push(json!({"path": path, "size": bytes.len(), "sha256": sha256_hex(bytes)}));
        };

        // Small, distinct values, so every hidden unit bears on both logits.
        let weight: Vec<f32> = (0..2 * hidden).map(|i| ((i * 37 % 101) as f32 / 101.0 - 0.5) * 0.2).collect();
        let bias = [0.01f32, -0.02];
        add(
            "weights/head.safetensors",
            &safetensors_file(&[
                f32_tensor("qa_outputs.weight", vec![2, hidden as u64], &weight),
                f32_tensor("qa_outputs.bias", vec![2], &bias),
            ]),
        );

        let spec: Value =
            serde_json::from_slice(&fs::read(root.join("testdata/tiny-qa-reference/cases.json")).unwrap()).unwrap();
        let qa: turbo::manifest::Qa = serde_json::from_value(spec["qa"].clone()).unwrap();
        let source = turbo::bundle::Bundle::open(from).unwrap();
        let family = source.manifest.architecture.as_ref().unwrap().family;
        let tok = turbo::tokenizer::Tokenizer::load(&source).unwrap();
        let plain = PlainBert::new(from);
        let width = qa.max_seq as usize;
        let (mut ids, mut types, mut lengths, mut logits) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for c in spec["cases"].as_array().unwrap() {
            let (question, context) = (c["text"].as_str().unwrap(), c["context"].as_str().unwrap());
            for w in turbo::qa::windows(&tok, family, &qa, question, context).unwrap() {
                let n = w.ids.len();
                for state in plain.hidden_states(&w.ids, &vec![1; n], &w.types) {
                    for r in 0..2 {
                        let row = &weight[r * hidden..(r + 1) * hidden];
                        let v: f64 = row.iter().zip(&state).map(|(&w, &s)| w as f64 * s).sum::<f64>();
                        logits.push((v + bias[r] as f64) as f32);
                    }
                }
                ids.extend(w.ids.iter().copied().chain(std::iter::repeat_n(tok.fill_id(), width - n)));
                types.extend(w.types.iter().copied().chain(std::iter::repeat_n(0, width - n)));
                lengths.push(n);
            }
        }
        let rows = lengths.len() as u64;
        let i32s = |name: &str, shape: Vec<u64>, v: &[i32]| Tensor {
            name: name.into(),
            dtype: "I32",
            shape,
            data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        let n32: Vec<i32> = lengths.iter().map(|&n| n as i32).collect();
        add(
            "reference/reference.safetensors",
            &safetensors_file(&[
                i32s("ids", vec![rows, width as u64], &ids),
                i32s("types", vec![rows, width as u64], &types),
                i32s("lengths", vec![rows], &n32),
                f32_tensor("logits", vec![logits.len() as u64 / 2, 2], &logits),
            ]),
        );

        let mut q = m.clone();
        q.as_object_mut().unwrap().remove("embed");
        q["model"]["id"] = format!("{}-qa-test", m["model"]["id"].as_str().unwrap()).into();
        q["task"] = "TASK_EXTRACTIVE_QA".into();
        q["qa"] = spec["qa"].clone();
        q["classifier"] = json!({"kind": "CLASSIFIER_TOKEN", "labels": ["start", "end"]});
        let weights = &mut artifacts[0];
        weights["files"].as_array_mut().unwrap().push("weights/head.safetensors".into());
        weights["tensor_names"]["classifier_weight"] = "qa_outputs.weight".into();
        weights["tensor_names"]["classifier_bias"] = "qa_outputs.bias".into();
        q["artifacts"] = artifacts.into();
        let mut cases = spec["cases"].clone();
        for c in cases.as_array_mut().unwrap() {
            c["prompt_role"] = "PROMPT_NONE".into();
        }
        q["reference"] = json!({
            "file": "reference/reference.safetensors",
            "cases": cases,
            "produced_by": {
                "tool": "turbo conformance (core/tests/conformance/bundles.rs)",
                "tool_version": env!("CARGO_PKG_VERSION"),
                "container": "none: the test process",
                "reproducible": true,
            },
        });
        q["files"] = files.into();
        fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&q).unwrap()).unwrap();
        QaBundle { dir, lengths, logits }
    }
}

fn f32_tensor(name: &str, shape: Vec<u64>, v: &[f32]) -> Tensor {
    Tensor { name: name.into(), dtype: "F32", shape, data: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
}

impl Drop for QaBundle {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}
