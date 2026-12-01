//! Verify that ModelInfer counts static text rows that retain no tokens,
//! returns zero vectors for those rows under `NORMALIZE_L2`, and omits
//! the row counts for token requests; and that it counts every row that
//! came back as the zero vector, including a text whose only tokens have
//! rows of zeros in the table (issue #2986), for float outputs alone.

mod common;

use std::collections::HashMap;
use std::path::Path;

use common::*;
use turbo_kserve::config::{Device, ModelConfig};
use turbo_kserve::proto::infer_parameter::ParameterChoice;
use turbo_kserve::proto::model_infer_request::InferInputTensor;
use turbo_kserve::proto::{InferParameter, InferTensorContents, ModelInferRequest, ModelInferResponse};
use turbo_kserve::{Serve, Server};

const MODEL: &str = "tiny-static";

async fn serve() -> (Server, Kserve) {
    let bundle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/tiny-static-bundle");
    let model = ModelConfig {
        bundle: bundle.to_str().unwrap().to_string(),
        name: Some(MODEL.into()),
        device: Device::Index(cpu()),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    };
    let s = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model],
        turbo_kserve::config::DEFAULT_MAX_MESSAGE_BYTES,
        Serve::default(),
    )
    .await
    .unwrap();
    s.load().await.unwrap();
    let k = kserve(&s).await;
    (s, k)
}

fn int_param(r: &ModelInferResponse, name: &str) -> Option<i64> {
    match r.parameters.get(name)?.parameter_choice {
        Some(ParameterChoice::Int64Param(n)) => Some(n),
        _ => None,
    }
}

/// The answer's rows as f32 vectors, `dim` wide.
fn rows(r: &ModelInferResponse) -> Vec<Vec<f32>> {
    assert_eq!(r.outputs[0].datatype, "FP32");
    let dim = r.outputs[0].shape[1] as usize;
    let (whole, rest) = r.raw_output_contents[0].as_chunks::<4>();
    assert!(rest.is_empty());
    let floats: Vec<f32> = whole.iter().map(|c| f32::from_le_bytes(*c)).collect();
    floats.chunks_exact(dim).map(<[f32]>::to_vec).collect()
}

#[tokio::test]
async fn model_infer_counts_the_rows_of_no_tokens() {
    let (s, mut k) = serve().await;
    let texts: [&[u8]; 3] = [b"", b"hello", "\u{2705}".as_bytes()];
    let r = k.model_infer(texts_req(MODEL, &texts)).await.unwrap().into_inner();
    assert_eq!(int_param(&r, "empty_rows"), Some(2), "{:?}", r.parameters.keys());
    assert_eq!(int_param(&r, "truncated_rows"), Some(0), "{:?}", r.parameters.keys());
    let v = rows(&r);
    assert_eq!(v.len(), 3);
    assert!(v[0].iter().all(|&x| x == 0.0), "the empty text: {:?}", v[0]);
    assert!(v[2].iter().all(|&x| x == 0.0), "only unknown characters: {:?}", v[2]);
    let norm = v[1].iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-3, "hello is a normalized row: {norm}");

    assert_eq!(int_param(&r, "zero_rows"), Some(2), "{:?}", r.parameters.keys());

    // A request whose every row kept tokens counts none.
    let whole = k.model_infer(texts_req(MODEL, &[b"hello", b"hello there"])).await.unwrap().into_inner();
    assert_eq!(int_param(&whole, "empty_rows"), Some(0), "{:?}", whole.parameters.keys());
    assert_eq!(int_param(&whole, "zero_rows"), Some(0), "{:?}", whole.parameters.keys());
    s.stop().await;
}

/// The tiny table leaves [CLS], [SEP] and [MASK] at rows of zeros, as a
/// distilled table leaves the special tokens it does not embed: a text of
/// them alone keeps its tokens, so it is not empty, but its vector is zero.
#[tokio::test]
async fn model_infer_counts_the_rows_that_came_back_zero() {
    let (s, mut k) = serve().await;
    let texts: [&[u8]; 5] = [b"[CLS]", b"[SEP] [MASK]", b"hello", b"", b"[CLS] hello"];
    let r = k.model_infer(texts_req(MODEL, &texts)).await.unwrap().into_inner();
    assert_eq!(int_param(&r, "empty_rows"), Some(1), "{:?}", r.parameters.keys());
    assert_eq!(int_param(&r, "zero_rows"), Some(3), "{:?}", r.parameters.keys());
    let v = rows(&r);
    for (i, row) in v.iter().enumerate() {
        assert_eq!(row.iter().all(|&x| x == 0.0), matches!(i, 0 | 1 | 3), "row {i}: {row:?}");
    }

    // Codes do not say whether the vector was zero: no count is sent.
    let mut q = texts_req(MODEL, &texts);
    q.parameters.insert(
        "quantization".into(),
        InferParameter { parameter_choice: Some(ParameterChoice::StringParam("QUANTIZE_UBINARY".into())) },
    );
    let r = k.model_infer(q).await.unwrap().into_inner();
    assert_eq!(r.outputs[0].datatype, "UINT8");
    assert!(!r.parameters.contains_key("zero_rows"), "{:?}", r.parameters.keys());
    assert_eq!(int_param(&r, "empty_rows"), Some(1), "{:?}", r.parameters.keys());
    s.stop().await;
}

/// Token requests are the caller's own rows: neither token count is sent.
#[tokio::test]
async fn token_requests_carry_no_row_counts() {
    let (s, mut k) = serve().await;
    let tensor = |name: &str, v: &[i32]| InferInputTensor {
        name: name.into(),
        datatype: "INT32".into(),
        shape: vec![1, v.len() as i64],
        parameters: HashMap::new(),
        contents: Some(InferTensorContents { int_contents: v.to_vec(), ..Default::default() }),
    };
    // "hello" and padding.
    let req = ModelInferRequest {
        model_name: MODEL.into(),
        inputs: vec![tensor("ids", &[7592, 0, 0, 0]), tensor("mask", &[1, 0, 0, 0])],
        ..Default::default()
    };
    let r = k.model_infer(req).await.unwrap().into_inner();
    assert!(!r.parameters.contains_key("empty_rows"), "{:?}", r.parameters.keys());
    assert!(!r.parameters.contains_key("truncated_rows"), "{:?}", r.parameters.keys());
    // The vector is counted whatever wrote the row.
    assert_eq!(int_param(&r, "zero_rows"), Some(0), "{:?}", r.parameters.keys());
    s.stop().await;
}
