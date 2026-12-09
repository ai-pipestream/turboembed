//! Cohere-compatible `POST /v2/embed` parity, quantization, prefix, truncation
//! and guard tests against the in-process gRPC server (docs/http-json.md).

use serde_json::{Value, json};
use turbo_kserve::AuthConfig;

use crate::http::{call, post, post_with};
use crate::kserve::*;
use crate::{COHERE_EMBED, certs, int_param, serve_edge, tiny_edge};

fn float_rows(answer: &Value) -> Vec<Vec<f32>> {
    answer["embeddings"]["float"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect())
        .collect()
}

fn int8_ranges_for(dim: usize) -> Vec<f32> {
    let mut r = Vec::with_capacity(2 * dim);
    r.resize(dim, -1.0f32);
    r.resize(2 * dim, 1.0f32);
    r
}

fn string_param(s: &str) -> InferParameter {
    InferParameter { parameter_choice: Some(ParameterChoice::StringParam(s.into())) }
}

fn with_int8(mut req: ModelInferRequest, dim: usize) -> ModelInferRequest {
    req.parameters.insert("quantization".into(), string_param("QUANTIZE_INT8"));
    req.inputs.push(InferInputTensor {
        name: "int8_ranges".into(),
        datatype: "FP32".into(),
        shape: vec![2, dim as i64],
        parameters: Default::default(),
        contents: Some(InferTensorContents { fp32_contents: int8_ranges_for(dim), ..Default::default() }),
    });
    req
}

#[tokio::test]
async fn typed_embeddings_match_model_infer_and_core_quantizers() {
    let (s, mut c, addr) = tiny_edge(1).await;
    let inputs = ["hello world", "second document"];

    let grpc_f32 = c.model_infer(texts(&inputs)).await.unwrap().into_inner();
    let dim = grpc_f32.outputs[0].shape[1] as usize;
    let grpc_i8 = c.model_infer(with_int8(texts(&inputs), dim)).await.unwrap().into_inner();
    let mut ub_req = texts(&inputs);
    ub_req.parameters.insert("quantization".into(), string_param("QUANTIZE_UBINARY"));
    let grpc_ub = c.model_infer(ub_req).await.unwrap().into_inner();

    let reply = post(
        addr,
        COHERE_EMBED,
        &json!({
            "model": NAME,
            "texts": inputs,
            "embedding_types": ["float", "base64", "int8", "uint8", "ubinary", "binary"]
        }),
    )
    .await;
    assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
    let body = reply.json();

    assert!(body["id"].as_str().is_some_and(|id| !id.is_empty()));
    assert_eq!(body["texts"], json!(inputs));
    assert_eq!(body["meta"]["api_version"]["version"], "2");
    assert_eq!(body["meta"]["billed_units"]["input_tokens"], int_param(&grpc_f32, "input_tokens"));
    assert_eq!(body["meta"]["truncated_rows"], int_param(&grpc_f32, "truncated_rows"));
    assert!(body["meta"].get("warnings").is_none());

    // float + base64 parity with ModelInfer FP32 output.
    let want_f32 = vectors(&grpc_f32);
    assert_eq!(float_rows(&body), want_f32);
    let b64_bytes: Vec<Vec<u8>> =
        body["embeddings"]["base64"].as_array().unwrap().iter().map(|v| certs::der(v.as_str().unwrap())).collect();
    let want_f32_bytes: Vec<Vec<u8>> =
        grpc_f32.raw_output_contents[0].chunks_exact(dim * 4).map(<[u8]>::to_vec).collect();
    assert_eq!(b64_bytes, want_f32_bytes);

    // int8 + uint8 parity with ModelInfer QUANTIZE_INT8 and core/src/quantize.rs.
    let ranges = int8_ranges_for(dim);
    let want_i8_bytes: Vec<Vec<u8>> = grpc_i8.raw_output_contents[0].chunks_exact(dim).map(<[u8]>::to_vec).collect();
    let got_i8: Vec<Vec<i64>> = body["embeddings"]["int8"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect())
        .collect();
    let got_u8: Vec<Vec<u64>> = body["embeddings"]["uint8"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row.as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect())
        .collect();
    for (row_idx, f32_row) in want_f32.iter().enumerate() {
        let mut expected = vec![0u8; dim];
        turbo::quantize::int8_row(f32_row, &ranges, &mut expected);
        assert_eq!(want_i8_bytes[row_idx], expected);
        let expected_i8: Vec<i64> = expected.iter().map(|&b| i64::from(b as i8)).collect();
        let expected_u8: Vec<u64> = expected.iter().map(|&b| u64::from(b ^ 0x80)).collect();
        assert_eq!(got_i8[row_idx], expected_i8);
        assert_eq!(got_u8[row_idx], expected_u8);
    }

    // ubinary + binary parity with ModelInfer QUANTIZE_UBINARY and core/src/quantize.rs.
    let packed_cols = dim.div_ceil(8);
    let want_ub_bytes: Vec<Vec<u8>> =
        grpc_ub.raw_output_contents[0].chunks_exact(packed_cols).map(<[u8]>::to_vec).collect();
    let got_ub: Vec<Vec<u64>> = body["embeddings"]["ubinary"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row.as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect())
        .collect();
    let got_bin: Vec<Vec<i64>> = body["embeddings"]["binary"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect())
        .collect();
    for (row_idx, f32_row) in want_f32.iter().enumerate() {
        let mut expected = vec![0u8; packed_cols];
        turbo::quantize::ubinary_row(f32_row, &mut expected);
        assert_eq!(want_ub_bytes[row_idx], expected);
        let expected_ub: Vec<u64> = expected.iter().map(|&b| u64::from(b)).collect();
        let expected_bin: Vec<i64> = expected.iter().map(|&b| i64::from(b as i8)).collect();
        assert_eq!(got_ub[row_idx], expected_ub);
        assert_eq!(got_bin[row_idx], expected_bin);
    }

    s.stop().await;
}

#[tokio::test]
async fn input_type_applies_declared_prefix_and_warns_when_ignored() {
    let (s, mut c, addr) = tiny_edge(1).await;

    // The tiny bundle declares prefix_query = "query: " and no prefix_document.
    let mut query_req = texts(&["hello world"]);
    query_req.parameters.insert("prompt_role".into(), string_param("PROMPT_QUERY"));
    let grpc_query = c.model_infer(query_req).await.unwrap().into_inner();

    let reply =
        post(addr, COHERE_EMBED, &json!({ "model": NAME, "texts": ["hello world"], "input_type": "search_query" }))
            .await;
    assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
    let body = reply.json();
    assert_eq!(float_rows(&body), vectors(&grpc_query));
    assert!(body["meta"].get("warnings").is_none(), "{}", body["meta"]);

    // Without a document prefix, the text is unprefixed and meta.warnings says so.
    let grpc_plain = c.model_infer(texts(&["hello world"])).await.unwrap().into_inner();
    for it in ["search_document", "classification", "clustering"] {
        let reply =
            post(addr, COHERE_EMBED, &json!({ "model": NAME, "texts": ["hello world"], "input_type": it })).await;
        assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
        let body = reply.json();
        assert_eq!(float_rows(&body), vectors(&grpc_plain));
        let warnings = body["meta"]["warnings"].as_array().unwrap();
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].as_str().unwrap().contains("ignored"), "{warnings:?}");
    }

    s.stop().await;
}

#[tokio::test]
async fn truncate_policies_and_output_dimension_match_model_infer() {
    let (s, mut c, addr) = tiny_edge(1).await;
    let long = "hello ".repeat(80);

    // truncate: NONE over the token limit fails and names the row.
    let reply = post(addr, COHERE_EMBED, &json!({ "model": NAME, "texts": [&long], "truncate": "NONE" })).await;
    assert_ne!(reply.status, 200);
    let (_, _, msg) = reply.error();
    assert!(msg.contains("row 0") || msg.contains("token"), "{msg}");

    // START -> TRUNCATE_LEFT, END -> TRUNCATE_RIGHT.
    for (cohere, kserve) in [("START", "TRUNCATE_LEFT"), ("END", "TRUNCATE_RIGHT")] {
        let mut req = texts(&[&long]);
        req.parameters.insert("truncate".into(), string_param(kserve));
        let grpc = c.model_infer(req).await.unwrap().into_inner();
        let reply = post(addr, COHERE_EMBED, &json!({ "model": NAME, "texts": [&long], "truncate": cohere })).await;
        assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
        let body = reply.json();
        assert_eq!(float_rows(&body), vectors(&grpc));
        assert_eq!(body["meta"]["truncated_rows"], int_param(&grpc, "truncated_rows"));
        assert!(body["meta"]["truncated_rows"].as_i64().unwrap() >= 1);
    }

    // Invalid output_dimension is refused as ModelInfer refuses output_dim.
    let reply = post(addr, COHERE_EMBED, &json!({ "model": NAME, "texts": ["hello"], "output_dimension": 9999 })).await;
    assert_eq!(reply.status, 400);

    s.stop().await;
}

#[tokio::test]
async fn cohere_embed_enforces_auth_method_and_size_limits() {
    let auth = AuthConfig::from_tokens(["read-token"], ["admin-token"]).unwrap();
    let serve = Serve { auth: Some(auth), ..Serve::default() };
    let (s, _c, addr) = serve_edge(vec![model(&tiny(), 1)], 4096, serve).await;
    let payload = json!({ "model": NAME, "texts": ["hello world"] });

    // Missing token -> 401.
    let unauth = post(addr, COHERE_EMBED, &payload).await;
    assert_eq!(unauth.status, 401);

    // Wrong method -> 405.
    let wrong_method = call(addr, "GET", COHERE_EMBED, &[("authorization", "Bearer read-token")], None).await;
    assert_eq!(wrong_method.status, 405);

    // Valid token -> 200.
    let ok = post_with(addr, COHERE_EMBED, &[("authorization", "Bearer read-token")], &payload).await;
    assert_eq!(ok.status, 200);

    // Body over message ceiling -> 413.
    let big = json!({ "model": NAME, "texts": ["a ".repeat(4096)] });
    let too_large = post_with(addr, COHERE_EMBED, &[("authorization", "Bearer read-token")], &big).await;
    assert_eq!(too_large.status, 413);

    s.stop().await;
}
