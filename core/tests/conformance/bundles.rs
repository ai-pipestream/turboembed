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
pub fn loads_raw_weights() -> bool {
    let backend = device_backend();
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
/// TURBO_TEST_BUNDLE names where the reference encoder reads it. A device
/// left with neither is a failure that says what to set.
pub fn encoder_bundles(check: &str) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if loads_raw_weights() {
        dirs.push(tiny_bundle());
    }
    if let Some(dir) = named_bundle() {
        match unreadable(&dir) {
            None => dirs.push(dir),
            Some(why) => println!("{check}: {} is not checked here: {why}", dir.display()),
        }
    }
    assert!(
        !dirs.is_empty(),
        "{check}: the {} backend does not load the FORMAT_SAFETENSORS weights of testdata/tiny-bert-bundle; \
         set TURBO_TEST_BUNDLE to a BERT bundle with an artifact for it and FORMAT_SAFETENSORS weights \
         for the reference encoder",
        device_backend()
    );
    dirs
}

/// An extractive QA bundle made from the BERT bundle `from`: its tokenizer,
/// its FORMAT_SAFETENSORS weights and the artifacts the device's backend
/// takes, with a seeded token head in place of a trained one, and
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
        let backend = device_backend();
        let raw = raw_artifact(&m).unwrap();
        let mut artifacts = Vec::new();
        let tokenizer = m["tokenizer"]["file"].as_str().unwrap_or_else(|| panic!("{}: tokenizer.file", from.display()));
        let mut keep = vec![tokenizer.to_string()];
        for (i, a) in m["artifacts"].as_array().unwrap().iter().enumerate() {
            let takes = a["backends"].as_array().is_some_and(|b| b.iter().any(|n| n == backend.as_str()));
            if i == raw || takes {
                keep.extend(a["files"].as_array().unwrap().iter().map(|f| f.as_str().unwrap().to_string()));
                artifacts.push(a.clone());
            }
        }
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
            .filter(|f| keep.iter().any(|k| f["path"] == k.as_str()))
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
        let raw_kept = artifacts.iter().position(|a| a["format"] == "FORMAT_SAFETENSORS").unwrap();
        artifacts[raw_kept]["files"].as_array_mut().unwrap().push("weights/head.safetensors".into());
        artifacts[raw_kept]["tensor_names"]["classifier_weight"] = "qa_outputs.weight".into();
        artifacts[raw_kept]["tensor_names"]["classifier_bias"] = "qa_outputs.bias".into();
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
