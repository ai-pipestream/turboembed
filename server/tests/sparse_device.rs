//! CUDA vs CPU parity for `ANALYZE_OUTPUT_SPARSE_TERMS` on `AnalyzeStream`
//! and `splade_targets` on `AnalyzeQuery` (`#2612`).

#![cfg(feature = "cuda")]

use crate::common;

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::*;
use serde_json::{Value, json};
use turbo::bundle::sha256_hex;
use turbo::{TURBO_PRECISION_FASTEST, TURBO_PRECISION_MODEL};
use turbo_kserve::api::{Runtime, field};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_stream_request::Kind;
use turbo_kserve::proto::result::analyze_stream_response::Outcome;
use turbo_kserve::proto::result::{
    AnalyzeDocument, AnalyzeOptions, AnalyzeOutput, AnalyzeQueryRequest, AnalyzeStreamRequest,
    OffsetMode as ProtoOffsetMode, QuerySpladeTargetProto, SparseTermsResult,
};
use turbo_kserve::{Serve, Server};

struct TempBundle(PathBuf);

impl Drop for TempBundle {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn splade_bundle(tag: &str) -> TempBundle {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("turbo-kserve-2612-{}-{tag}-{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let src_dir = tiny();
    for f in ["tokenizer.json", "reference/reference.safetensors"] {
        fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
        fs::copy(src_dir.join(f), dir.join(f)).unwrap();
    }
    let src = fs::read(src_dir.join("weights/model.safetensors")).unwrap();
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
        data.extend_from_slice(&bytes);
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

    let mut m: Value = serde_json::from_slice(&fs::read(src_dir.join("manifest.json")).unwrap()).unwrap();
    m["embed"]["sparse"] = json!({ "pooling": "SPARSE_POOLING_MAXLOG" });
    let tn = m["artifacts"][0]["tensor_names"].as_object_mut().unwrap();
    tn.insert("mlm_transform_weight".into(), json!("mlm.transform.weight"));
    tn.insert("mlm_transform_bias".into(), json!("mlm.transform.bias"));
    tn.insert("mlm_transform_ln_weight".into(), json!("mlm.transform.LayerNorm.weight"));
    tn.insert("mlm_transform_ln_bias".into(), json!("mlm.transform.LayerNorm.bias"));
    tn.insert("mlm_decoder_bias".into(), json!("mlm.decoder.bias"));
    let w = m["files"].as_array_mut().unwrap().iter_mut().find(|f| f["path"] == "weights/model.safetensors").unwrap();
    w["size"] = json!(weights.len());
    w["sha256"] = json!(sha256_hex(&weights));
    fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    TempBundle(dir)
}

fn find_cuda_device() -> Option<u32> {
    let rt = Runtime::create().unwrap();
    (0..16).find(|&i| rt.device_info(i).is_ok_and(|d| field(&d.backend) == "cuda"))
}

async fn collect_sparse_stream(
    client: &mut Analysis,
    model: &str,
    docs: &[(&str, &str)],
) -> HashMap<String, SparseTermsResult> {
    let mut stream = open_stream(client, 0, 0, 1000).await;
    for &(id, text) in docs {
        stream
            .tx
            .send(AnalyzeStreamRequest {
                kind: Some(Kind::Document(AnalyzeDocument {
                    binding: None,
                    id: id.into(),
                    model: model.into(),
                    text: text.as_bytes().to_vec(),
                    options: Some(AnalyzeOptions { sparse_top_k: 32, sparse_floor: 0.01, ..AnalyzeOptions::default() }),
                    output: AnalyzeOutput::SparseTerms as i32,
                    offsets: ProtoOffsetMode::Utf8 as i32,
                    vocabulary: None,
                })),
            })
            .await
            .unwrap();
        stream.sent.push(id.into());
    }
    let answers = stream.half_close().collect().await;
    let mut out = HashMap::new();
    for (id, outcome) in answers {
        let Outcome::SparseTerms(st) = outcome else {
            panic!("expected SparseTerms outcome for {id}, got {outcome:?}");
        };
        out.insert(id, st);
    }
    out
}

#[tokio::test]
async fn cuda_sparse_terms_stream_and_analyze_query_splade_match_cpu() {
    let Some(cuda_idx) = find_cuda_device() else {
        assert!(
            turbo_pins::device_skip_allowed("cuda"),
            "the cuda backend lists no device; TURBO_TEST_REQUIRE_CUDA=0 lets the test skip"
        );
        println!("skipped: the cuda backend lists no device");
        return;
    };
    let bundle = splade_bundle("cuda-parity");
    let path = bundle.0.to_str().unwrap().to_owned();
    let configs = vec![
        ModelConfig {
            bundle: path.clone(),
            name: Some("splade-cpu".into()),
            device: Device::Index(cpu()),
            precision: TURBO_PRECISION_MODEL,
            max_batch: 4,
            max_seq: 24,
            sessions: 2,
        },
        ModelConfig {
            bundle: path.clone(),
            name: Some("splade-cuda-model".into()),
            device: Device::Index(cuda_idx),
            precision: TURBO_PRECISION_MODEL,
            max_batch: 4,
            max_seq: 24,
            sessions: 2,
        },
        ModelConfig {
            bundle: path,
            name: Some("splade-cuda-fast".into()),
            device: Device::Index(cuda_idx),
            precision: TURBO_PRECISION_FASTEST,
            max_batch: 4,
            max_seq: 24,
            sessions: 1,
        },
    ];
    let server = Server::start("127.0.0.1:0".parse().unwrap(), configs, MAX, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr()))
        .await
        .unwrap()
        .max_decoding_message_size(MAX);

    let long_doc = "Learned sparse retrieval expands query and passage terms over BERT vocabulary. ".repeat(5);
    let docs = [
        ("d0", "Transformer encoders produce contextual token states."),
        ("d1", ""),
        ("d2", long_doc.as_str()),
        ("d3", "Caf\u{e9} vector search with SPLADE impacts."),
    ];
    let want = collect_sparse_stream(&mut client, "splade-cpu", &docs).await;
    for _ in 0..2 {
        let got_model = collect_sparse_stream(&mut client, "splade-cuda-model", &docs).await;
        for (id, w) in &want {
            let g = &got_model[id];
            assert_eq!(g.term, w.term, "{id}: term IDs");
            assert_eq!(g.has_span, w.has_span, "{id}: has_span");
            assert_eq!(g.span_start, w.span_start, "{id}: span_start");
            assert_eq!(g.span_end, w.span_end, "{id}: span_end");
            assert_eq!(g.occ_start, w.occ_start, "{id}: occ_start");
            assert_eq!(g.occ_end, w.occ_end, "{id}: occ_end");
            for (gw, ww) in g.weight.iter().zip(&w.weight) {
                assert!((gw - ww).abs() <= 1e-4, "{id}: weight {gw} vs {ww}");
            }
        }
    }
    let got_fast = collect_sparse_stream(&mut client, "splade-cuda-fast", &docs).await;
    assert!(!got_fast["d0"].term.is_empty());

    // AnalyzeQuery.splade_targets on CPU vs CUDA (Model and Fastest) in one RPC.
    let qreq = AnalyzeQueryRequest {
        query: "neural sparse retrieval expansion".into(),
        offsets: ProtoOffsetMode::Utf8 as i32,
        splade_targets: vec![
            QuerySpladeTargetProto {
                target_id: "cpu".into(),
                model: "splade-cpu".into(),
                top_k: 24,
                floor: 0.01,
                emit_term_keys: true,
                impact_bits: 8,
                impact_clip_max: 5.0,
                ..QuerySpladeTargetProto::default()
            },
            QuerySpladeTargetProto {
                target_id: "cuda-model".into(),
                model: "splade-cuda-model".into(),
                top_k: 24,
                floor: 0.01,
                emit_term_keys: true,
                impact_bits: 8,
                impact_clip_max: 5.0,
                ..QuerySpladeTargetProto::default()
            },
            QuerySpladeTargetProto {
                target_id: "cuda-fast".into(),
                model: "splade-cuda-fast".into(),
                top_k: 24,
                floor: 0.01,
                emit_term_keys: true,
                impact_bits: 8,
                impact_clip_max: 5.0,
                ..QuerySpladeTargetProto::default()
            },
        ],
        ..AnalyzeQueryRequest::default()
    };
    let qresp = client.analyze_query(qreq).await.unwrap().into_inner();
    assert_eq!(qresp.splade_results.len(), 3);
    let (q_cpu, q_mod, q_fast) = (&qresp.splade_results[0], &qresp.splade_results[1], &qresp.splade_results[2]);
    assert!(!q_cpu.term_id.is_empty());
    assert_eq!(q_mod.term_id, q_cpu.term_id);
    assert_eq!(q_mod.term_keys, q_cpu.term_keys);
    assert_eq!(q_mod.has_span, q_cpu.has_span);
    assert_eq!(q_mod.span_start, q_cpu.span_start);
    assert_eq!(q_mod.span_end, q_cpu.span_end);
    assert_eq!(q_mod.impact, q_cpu.impact);
    for (gw, ww) in q_mod.weight.iter().zip(&q_cpu.weight) {
        assert!((gw - ww).abs() <= 1e-4, "AnalyzeQuery weight {gw} vs {ww}");
    }
    assert!(!q_fast.term_id.is_empty());
    server.stop().await;
}
