#[path = "qa/common.rs"]
mod common;
use std::{collections::BTreeMap, path::Path};
use turbo::{
    bundle::Bundle,
    qa::{Answer, DecodeOptions, ExtractiveQa, QaOptions, windows},
    safetensors::{Dtype, File},
    tokenizer::Tokenizer,
};
fn fixture() -> common::Fixture {
    common::Fixture::new(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())
}

#[test]
fn qa_device_ordinal_is_explicit() {
    let f = fixture();
    let open =
        |name: &str| ExtractiveQa::open_with(&f.dir, &QaOptions { backend: Some(name.into()), ..Default::default() });
    for name in ["cpu", "cpu:0"] {
        let info = open(name).unwrap().device_info().unwrap();
        assert_eq!(info.kind, turbo::TURBO_DEVICE_CPU);
        assert_eq!(info.ordinal, 0);
    }
    assert_eq!(open("cpu:1").err().unwrap().code, turbo::status::DEVICE_NOT_FOUND);
    for name in [":0", "cpu:", "cpu:+0", "cpu:-1", "cpu: 0", "cpu:0:1", "cpu:4294967296"] {
        assert_eq!(open(name).err().unwrap().code, turbo::status::INVALID_ARGUMENT, "{name}");
    }
}

#[test]
fn joint_inputs_and_token_logits_match_transformers_reference() {
    let f = fixture();
    let bundle = Bundle::open(&f.dir).unwrap();
    let mut qa = ExtractiveQa::open(&f.dir, 1).unwrap();
    let bytes = bundle.read_verified(&bundle.manifest.reference.file).unwrap();
    let reference = File::parse("qa", &bytes).unwrap().get("logits", Dtype::F32, 2).unwrap().f32s();
    let mut actual = Vec::new();
    for case in &bundle.manifest.reference.cases {
        let context = case.context.as_deref().unwrap();
        for w in qa.logits(&case.text, context).unwrap() {
            for span in w.context.iter().flatten() {
                assert!(context.get(span.clone()).is_some());
            }
            for (start, end) in w.start.into_iter().zip(w.end) {
                actual.extend([start, end]);
            }
        }
        assert!(matches!(
            qa.answer(&case.text, context, DecodeOptions { null_threshold: 1e6, ..Default::default() }).unwrap(),
            Answer::None { .. }
        ));
        let answer =
            qa.answer(&case.text, context, DecodeOptions { null_threshold: -1e6, ..Default::default() }).unwrap();
        if let Answer::Spans { answers, null_probability, .. } = answer {
            for a in &answers {
                assert!(context.get(a.bytes.clone()).is_some());
            }
            assert!((answers.iter().map(|a| a.probability).sum::<f64>() + null_probability - 1.0).abs() < 1e-9);
        } else {
            assert!(context.is_empty());
        }
    }
    assert_eq!(actual.len(), reference.len());
    for (i, (&a, &b)) in actual.iter().zip(&reference).enumerate() {
        assert!((a - b).abs() < 1e-4, "logit {i}: {a} vs {b}");
    }
}

#[test]
fn windows_cover_all_context_and_own_each_start_once() {
    let f = fixture();
    let bundle = Bundle::open(&f.dir).unwrap();
    let tok = Tokenizer::load(&bundle).unwrap();
    let text = "alpha ".repeat(40);
    let q = bundle.manifest.qa.as_ref().unwrap();
    let ws = windows(&tok, turbo::manifest::Family::Bert, q, &"question ".repeat(30), &text).unwrap();
    assert!(ws.len() > 2);
    let mut counts = BTreeMap::new();
    for w in ws {
        assert!(w.ids.len() <= q.max_seq as usize);
        assert_eq!(w.types[..8], [0; 8]);
        for (span, owns) in w.context.iter().zip(w.max_context) {
            if let Some(s) = span {
                *counts.entry((s.start, s.end)).or_insert(0) += usize::from(owns);
            }
        }
    }
    assert_eq!(counts.len(), 40);
    assert!(counts.values().all(|&v| v == 1));
    let mut bad = q.clone();
    bad.doc_stride = u32::MAX;
    assert!(windows(&tok, turbo::manifest::Family::Bert, &bad, "q", &text).is_err());
}

#[test]
fn malformed_task_heads_and_budgets_are_rejected() {
    let mut f = fixture();
    let valid = f.manifest.clone();
    for (path, value) in [
        ("/classifier/labels", serde_json::json!(["end", "start"])),
        ("/classifier/kind", serde_json::json!("CLASSIFIER_SEQUENCE")),
        ("/qa/doc_stride", serde_json::json!(u32::MAX)),
        ("/qa/max_query_tokens", serde_json::json!(0)),
        ("/qa/max_seq", serde_json::json!(3)),
    ] {
        f.manifest = valid.clone();
        *f.manifest.pointer_mut(path).unwrap() = value;
        f.save();
        assert!(Bundle::open(&f.dir).is_err(), "{path}");
    }
}

#[test]
fn long_window_length_cannot_override_interior_context() {
    let f = fixture();
    let bundle = Bundle::open(&f.dir).unwrap();
    let mut tok = Tokenizer::load(&bundle).unwrap();
    tok.max_seq = 512;
    let mut q = bundle.manifest.qa.as_ref().unwrap().clone();
    q.max_seq = 321;
    q.max_query_tokens = 1;
    q.doc_stride = 128;
    let text = std::iter::repeat_n("alpha", 318).collect::<Vec<_>>().join(" ");
    let ws = windows(&tok, turbo::manifest::Family::Bert, &q, "alpha", &text).unwrap();
    assert_eq!(ws.len(), 2);
    assert_eq!(ws[0].context.iter().flatten().count(), 317);
    let answer_start = 316 * 6;
    let mut logits = Vec::new();
    for w in ws {
        let mut start = vec![-10.; w.ids.len()];
        let mut end = start.clone();
        start[0] = 0.;
        end[0] = 0.;
        for (i, span) in w.context.iter().enumerate() {
            if let Some(span) = span {
                if span.start == answer_start {
                    start[i] = 10.;
                }
                if span.end == text.len() {
                    end[i] = 10.;
                }
            }
        }
        logits.push(turbo::qa::WindowLogits { start, end, context: w.context, max_context: w.max_context, cls: 0 });
    }
    let Answer::Spans { answers, .. } = turbo::qa::decode(&text, &logits, DecodeOptions::default()).unwrap() else {
        panic!("the final two tokens must remain extractable");
    };
    assert_eq!(answers[0].bytes, answer_start..text.len());
}

/// The files here exercise manifest validation and artifact selection only.
/// Device conformance runs the sealed IR with the same host head path.
fn with_ir() -> common::Fixture {
    use serde_json::json;
    let mut f = fixture();
    for path in ["encoder.xml", "encoder.bin"] {
        let bytes = b"fixture";
        std::fs::write(f.dir.join(path), bytes).unwrap();
        f.manifest["files"].as_array_mut().unwrap().push(json!({
            "path": path, "size": bytes.len(), "sha256": turbo::bundle::sha256_hex(bytes)
        }));
    }
    f.manifest["artifacts"].as_array_mut().unwrap().insert(
        0,
        json!({
            "name": "encoder", "format": "FORMAT_OPENVINO_IR", "files": ["encoder.xml", "encoder.bin"],
            "backends": ["npu"], "compute_dtype": "DTYPE_F16", "fixed_batch": 1, "fixed_seq": 128,
            "graph_input": "INPUT_TOKEN_IDS", "graph_output": "OUTPUT_HIDDEN_STATES"
        }),
    );
    f.save();
    f
}

#[test]
fn qa_ir_uses_the_raw_span_head_and_does_not_replace_cpu_weights() {
    use turbo::backend::{TURBO_FORMAT_OPENVINO_IR, TURBO_FORMAT_SAFETENSORS, format_bit};
    let mut f = with_ir();
    let bundle = Bundle::open(&f.dir).unwrap();
    let choose = |b: &Bundle, backend, format| turbo::model::choose(&b.manifest, backend, format_bit(format), "");
    assert_eq!(choose(&bundle, "npu", TURBO_FORMAT_OPENVINO_IR).unwrap(), 0);
    assert_eq!(choose(&bundle, "cpu", TURBO_FORMAT_SAFETENSORS).unwrap(), 1);
    let mut qa = ExtractiveQa::open(&f.dir, 1).unwrap();
    assert!(!qa.logits("Where?", "A café in Montréal.").unwrap().is_empty());
    f.manifest["artifacts"].as_array_mut().unwrap().remove(0);
    f.save();
    let raw = Bundle::open(&f.dir).unwrap();
    assert_eq!(choose(&raw, "npu", TURBO_FORMAT_OPENVINO_IR).unwrap_err().code, turbo::status::BUNDLE_NO_ARTIFACT);
}

#[test]
fn qa_ir_needs_token_states_room_for_the_window_and_one_raw_head() {
    use serde_json::json;
    let mut f = with_ir();
    let valid = f.manifest.clone();
    for (field, value) in [
        ("fixed_seq", json!(23)),
        ("graph_input", json!("INPUT_EMBEDDINGS")),
        ("graph_output", json!("OUTPUT_EMBEDDINGS")),
        ("backends", json!(["hailo"])),
        ("format", json!("FORMAT_ONNX")),
    ] {
        f.manifest = valid.clone();
        f.manifest["artifacts"][0][field] = value;
        f.save();
        assert!(Bundle::open(&f.dir).is_err(), "{field}");
    }
    let mut other = valid["artifacts"][1].clone();
    other["name"] = json!("another-head");
    for artifacts in [json!([valid["artifacts"][0]]), json!([valid["artifacts"][0], valid["artifacts"][1], other])] {
        f.manifest["artifacts"] = artifacts;
        f.save();
        assert!(Bundle::open(&f.dir).is_err());
    }
}

#[test]
fn qa_accepts_only_the_ir_source_as_a_non_executable_onnx_export() {
    use serde_json::json;
    let mut f = with_ir();
    let bytes = b"export";
    std::fs::write(f.dir.join("encoder.onnx"), bytes).unwrap();
    f.manifest["files"].as_array_mut().unwrap().push(json!({
        "path": "encoder.onnx", "size": bytes.len(), "sha256": turbo::bundle::sha256_hex(bytes)
    }));
    f.manifest["artifacts"][0]["produced_by"] = json!({
        "tool": "openvino.save_model", "tool_version": "2026.3", "container": "test",
        "from": "source", "inputs": ["encoder.onnx"], "reproducible": false
    });
    f.manifest["artifacts"].as_array_mut().unwrap().push(json!({
        "name": "source", "format": "FORMAT_ONNX", "files": ["encoder.onnx"], "backends": [],
        "graph_input": "INPUT_TOKEN_IDS", "graph_output": "OUTPUT_HIDDEN_STATES"
    }));
    f.save();
    Bundle::open(&f.dir).unwrap();
    let valid = f.manifest.clone();
    let reject = |f: &common::Fixture| {
        f.save();
        let err = Bundle::open(&f.dir).err().expect("invalid QA source");
        assert_eq!(err.code, turbo::status::BUNDLE_INVALID);
        assert!(err.message.contains("ONNX source"), "{err}");
    };
    f.manifest["artifacts"][2]["backends"] = json!(["npu"]);
    reject(&f);
    f.manifest = valid;
    f.manifest["artifacts"][0].as_object_mut().unwrap().remove("produced_by");
    reject(&f);
}

#[cfg(feature = "npu")]
#[test]
fn bert_qa_checks_the_selected_ir_for_segment_ids_before_loading_the_driver() {
    use turbo::model::Weights;
    let mut f = with_ir();
    for has_types in [false, true] {
        let mut xml = String::from("<net><layers>");
        for name in ["input_ids", "attention_mask", "token_type_ids"] {
            if name == "token_type_ids" && !has_types {
                continue;
            }
            xml.push_str(&format!(
                r#"<layer name="{name}" type="Parameter"><data shape="1,128" element_type="i64"/></layer>"#
            ));
        }
        xml.push_str(r#"<layer name="states" type="Result"><input><port precision="FP16"><dim>1</dim><dim>128</dim><dim>32</dim></port></input></layer></layers></net>"#);
        std::fs::write(f.dir.join("encoder.xml"), &xml).unwrap();
        let file = f.manifest["files"].as_array_mut().unwrap().iter_mut().find(|x| x["path"] == "encoder.xml").unwrap();
        file["size"] = xml.len().into();
        file["sha256"] = turbo::bundle::sha256_hex(xml.as_bytes()).into();
        f.save();
        let bundle = Bundle::open(&f.dir).unwrap();
        if has_types {
            Weights::load(&bundle, 0).unwrap();
        } else {
            let err = Weights::load(&bundle, 0).err().expect("BERT QA requires segment IDs");
            assert_eq!(err.code, turbo::status::BUNDLE_INVALID);
            assert!(err.message.contains("qa:") && err.message.contains("token_type_ids"), "{err}");
            ExtractiveQa::open(&f.dir, 1).unwrap();
        }
    }
}
