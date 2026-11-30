//! `SparseAnnotator` on the device `TURBO_TEST_DEVICE` names (`cuda`, `cpu`)
//! against the CPU reference (`#2612`): proves `mlm_device()` and
//! `mlm_precision()` place the MLM head on CUDA (`Model` and `Fastest`) when
//! the encoder runs on CUDA, and checks multi-document and multi-window
//! term IDs, spans and weights against the CPU annotator.

#[path = "heads_support/device.rs"]
mod support;

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use turbo::device::{Device as CoreDevice, Precision as CorePrecision};
use turbo_analysis::*;
use turbo_analysis_embed::{Device, EncoderOptions, Precision, SparseAnnotator, SparseOptions, SubwordAnnotator};
use turbo_analysis_layers::SparseTerms;
use turbo_scratch::Scratch;

fn bert() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle")
}

fn sparse_bundle(name: &str) -> Scratch {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-sparse-dev-{}-{name}", std::process::id())));
    for f in ["tokenizer.json", "reference/reference.safetensors"] {
        fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
        fs::copy(bert().join(f), dir.join(f)).unwrap();
    }
    let src = fs::read(bert().join("weights/model.safetensors")).unwrap();
    let n = u64::from_le_bytes(src[..8].try_into().unwrap()) as usize;
    let mut header: serde_json::Map<String, Value> = serde_json::from_slice(&src[8..8 + n]).unwrap();
    let mut data = src[8 + n..].to_vec();
    let lin = |start: f32, end: f32, count: usize| {
        (0..count)
            .flat_map(|i| {
                let t = i as f32 / (count - 1) as f32;
                (start + (end - start) * t).to_le_bytes()
            })
            .collect::<Vec<u8>>()
    };
    for (name, shape, bytes) in [
        ("mlm.transform.weight", vec![32, 32], lin(-0.2, 0.3, 1024)),
        ("mlm.transform.bias", vec![32], lin(-0.1, 0.1, 32)),
        ("mlm.transform.LayerNorm.weight", vec![32], lin(0.8, 1.2, 32)),
        ("mlm.transform.LayerNorm.bias", vec![32], lin(-0.05, 0.05, 32)),
        ("mlm.decoder.bias", vec![30522], lin(-0.06, 0.06, 30522)),
    ] {
        let at = data.len();
        data.extend(bytes);
        header.insert(name.into(), json!({ "dtype": "F32", "shape": shape, "data_offsets": [at, data.len()] }));
    }
    let mut h = serde_json::to_vec(&header).unwrap();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut weights = (h.len() as u64).to_le_bytes().to_vec();
    weights.extend(h);
    weights.extend(data);
    fs::create_dir_all(dir.join("weights")).unwrap();
    fs::write(dir.join("weights/model.safetensors"), &weights).unwrap();

    let mut m: Value = serde_json::from_slice(&fs::read(bert().join("manifest.json")).unwrap()).unwrap();
    m["embed"]["sparse"] = json!({ "pooling": "SPARSE_POOLING_MAXLOG" });
    let tn = m["artifacts"][0]["tensor_names"].as_object_mut().unwrap();
    tn.insert("mlm_transform_weight".into(), json!("mlm.transform.weight"));
    tn.insert("mlm_transform_bias".into(), json!("mlm.transform.bias"));
    tn.insert("mlm_transform_ln_weight".into(), json!("mlm.transform.LayerNorm.weight"));
    tn.insert("mlm_transform_ln_bias".into(), json!("mlm.transform.LayerNorm.bias"));
    tn.insert("mlm_decoder_bias".into(), json!("mlm.decoder.bias"));
    let w = m["files"].as_array_mut().unwrap().iter_mut().find(|f| f["path"] == "weights/model.safetensors").unwrap();
    w["size"] = json!(weights.len());
    w["sha256"] = json!(turbo::bundle::sha256_hex(&weights));
    fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    dir
}

fn check_terms_close(got: &SparseTerms<View>, want: &SparseTerms<View>, bound: f32) {
    assert_eq!(got.check(), Ok(()));
    let (g_ids, g_w) = got.entries(Ix::new(0));
    let (w_ids, w_w) = want.entries(Ix::new(0));
    assert_eq!(g_ids, w_ids, "sparse term IDs diverged");
    assert_eq!(got.spans(Ix::new(0)), want.spans(Ix::new(0)), "sparse term spans diverged");
    for (i, (&gw, &ww)) in g_w.iter().zip(w_w).enumerate() {
        assert!((gw - ww).abs() <= bound, "term {}: got {gw}, want {ww} (bound {bound})", g_ids[i]);
    }
}

#[test]
fn sparse_annotator_places_mlm_on_cuda_and_matches_cpu() {
    let dir = sparse_bundle("parity");
    let cpu_opts = SparseOptions {
        top_k: 64,
        floor: 0.01,
        encoder: EncoderOptions { device: Device::Cpu, max_seq: 24, max_batch: 4, ..EncoderOptions::default() },
        ..SparseOptions::default()
    };
    let cpu_ann = SparseAnnotator::open(&dir, &cpu_opts).unwrap();
    assert_eq!(cpu_ann.mlm_device(), CoreDevice::Cpu);
    assert_eq!(cpu_ann.mlm_precision(), CorePrecision::Model);

    let Some((want_name, dev)) = support::named_device() else {
        println!("skipped: TURBO_TEST_DEVICE names no device");
        return;
    };

    let sub_ann = SubwordAnnotator::open(&dir).unwrap();
    let texts = [
        "Embedding models map passages into dense and learned sparse representations.",
        "",
        &"Retrieval systems combine BM25 lexical matching with learned SPLADE expansion. ".repeat(5),
        "Short query terms.",
    ];
    let docs: Vec<Document> = texts.iter().map(|t| Document::new(*t)).collect();
    let subs: Vec<_> = docs.iter().map(|d| sub_ann.pieces(d.get::<View>().unwrap()).unwrap()).collect();
    let inputs: Vec<_> = docs.iter().zip(&subs).map(|(d, s)| (d.get::<View>().unwrap(), s)).collect();
    let cpu_out = cpu_ann.encode("turbo:sparse", &inputs);

    let dev_opts = SparseOptions {
        encoder: EncoderOptions { device: dev.clone(), precision: Precision::Model, ..cpu_opts.encoder.clone() },
        ..cpu_opts.clone()
    };
    let dev_ann =
        SparseAnnotator::open(&dir, &dev_opts).unwrap_or_else(|e| panic!("TURBO_TEST_DEVICE={want_name}: {e}"));
    if dev_ann.execution().backend == "cuda" {
        assert!(
            matches!(dev_ann.mlm_device(), CoreDevice::Cuda(_)),
            "expected CUDA MLM head, got {:?}",
            dev_ann.mlm_device()
        );
        assert_eq!(dev_ann.mlm_precision(), CorePrecision::Model);
    }

    // Run twice to exercise warm Run / Work buffer reuse.
    for _ in 0..2 {
        let dev_out = dev_ann.encode("turbo:sparse", &inputs);
        for (got, want) in dev_out.iter().zip(&cpu_out) {
            check_terms_close(got.as_ref().unwrap(), want.as_ref().unwrap(), 1e-4);
        }
    }

    if dev_ann.execution().backend == "cuda" {
        let fast_opts = SparseOptions {
            top_k: 16,
            floor: 0.05,
            encoder: EncoderOptions {
                device: dev,
                precision: Precision::Fastest,
                max_seq: 24,
                max_batch: 4,
                ..EncoderOptions::default()
            },
            ..SparseOptions::default()
        };
        let fast_cpu_opts = SparseOptions {
            top_k: 16,
            floor: 0.05,
            encoder: EncoderOptions { device: Device::Cpu, max_seq: 24, max_batch: 4, ..EncoderOptions::default() },
            ..SparseOptions::default()
        };
        let fast_ann = SparseAnnotator::open(&dir, &fast_opts).unwrap();
        let fast_cpu = SparseAnnotator::open(&dir, &fast_cpu_opts).unwrap();
        assert!(matches!(fast_ann.mlm_device(), CoreDevice::Cuda(_)));
        assert_eq!(fast_ann.mlm_precision(), CorePrecision::Fastest);
        let fast_out = fast_ann.encode("turbo:sparse", &inputs);
        let want_fast = fast_cpu.encode("turbo:sparse", &inputs);
        for (got, want) in fast_out.iter().zip(&want_fast) {
            let (g_ids, g_w) = got.as_ref().unwrap().entries(Ix::new(0));
            let (_, w_w) = want.as_ref().unwrap().entries(Ix::new(0));
            assert_eq!(g_ids.len(), w_w.len());
            for (&gw, &ww) in g_w.iter().zip(w_w) {
                assert!((gw - ww).abs() <= 1e-2, "FASTEST weight {gw} vs {ww}");
            }
        }
    }
}
