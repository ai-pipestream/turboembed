//! Cohere-compatible `POST /v2/embed` parity, quantization, prefix, truncation
//! and guard tests against the in-process gRPC server (docs/http-json.md).

use std::time::Duration;

use serde_json::{Value, json};
use turbo_kserve::AuthConfig;

use crate::json_edge::guards::{counted, refused_as, says};
use crate::json_edge::http::{JSON, call, post, post_with};
use crate::json_edge::kserve::*;
use crate::json_edge::{COHERE_EMBED, certs, int_param, serve_edge, tiny_edge};

pub(crate) fn float_rows(answer: &Value) -> Vec<Vec<f32>> {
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

pub(crate) fn string_param(s: &str) -> InferParameter {
    InferParameter { parameter_choice: Some(ParameterChoice::StringParam(s.into())) }
}

pub(crate) fn with_int8(mut req: ModelInferRequest, dim: usize) -> ModelInferRequest {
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
        let expected_bin: Vec<i64> = expected.iter().map(|&b| i64::from((b ^ 0x80) as i8)).collect();
        assert_eq!(
            expected_bin,
            expected_ub.iter().map(|&u| u as i64 - 128).collect::<Vec<_>>(),
            "binary must equal ubinary - 128"
        );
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

    // truncate: NONE over the token limit is the call's refusal and names the row.
    let mut none = texts(&[&long]);
    none.parameters.insert("truncate".into(), string_param("TRUNCATE_NONE"));
    let grpc_none = refused(&mut c, none).await;
    let reply = post(addr, COHERE_EMBED, &json!({ "model": NAME, "texts": [&long], "truncate": "NONE" })).await;
    assert_eq!(reply.status, 400, "{}", String::from_utf8_lossy(&reply.body));
    assert_eq!(reply.error().2, grpc_none.message());
    assert!(grpc_none.message().contains("texts[0]"), "{}", grpc_none.message());

    // START -> TRUNCATE_LEFT, END -> TRUNCATE_RIGHT. The text's head and
    // tail differ, so the two cuts keep different tokens: one repeated word
    // gives the same vector either way and cannot tell the mappings apart.
    let two_ended = format!("{}{}", "apple ".repeat(80), "river ".repeat(80));
    let mut kept = Vec::new();
    for (cohere, kserve) in [("START", "TRUNCATE_LEFT"), ("END", "TRUNCATE_RIGHT")] {
        let mut req = texts(&[&two_ended]);
        req.parameters.insert("truncate".into(), string_param(kserve));
        let grpc = c.model_infer(req).await.unwrap().into_inner();
        let reply =
            post(addr, COHERE_EMBED, &json!({ "model": NAME, "texts": [&two_ended], "truncate": cohere })).await;
        assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
        let body = reply.json();
        assert_eq!(float_rows(&body), vectors(&grpc), "truncate {cohere}");
        assert_eq!(body["meta"]["truncated_rows"], int_param(&grpc, "truncated_rows"));
        assert!(body["meta"]["truncated_rows"].as_i64().unwrap() >= 1);
        kept.push(float_rows(&body));
    }
    assert_ne!(kept[0], kept[1], "START and END kept the same tokens");

    s.stop().await;
}

fn i64_param(n: i64) -> InferParameter {
    InferParameter { parameter_choice: Some(ParameterChoice::Int64Param(n)) }
}

fn with_output_dim(mut req: ModelInferRequest, dim: i64) -> ModelInferRequest {
    req.parameters.insert("output_dim".into(), i64_param(dim));
    req
}

/// Signed JSON integers as the two's-complement bytes ModelInfer returns.
pub(crate) fn signed_rows(answer: &Value, key: &str) -> Vec<Vec<u8>> {
    answer["embeddings"][key]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row.as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i8 as u8).collect())
        .collect()
}

fn raw_rows(resp: &ModelInferResponse, width: usize) -> Vec<Vec<u8>> {
    resp.raw_output_contents[0].chunks_exact(width).map(<[u8]>::to_vec).collect()
}

/// `output_dimension` 0 and the model's own width match ModelInfer, including
/// the int8 codes that pass asks for. A width over the model is that call's
/// refusal, for float and for int8 with the same unit-sphere ranges.
#[tokio::test]
async fn output_dimension_zero_equal_and_over_match_model_infer() {
    let (s, mut c, addr) = tiny_edge(1).await;
    let inputs = ["hello world"];
    let full = c.model_infer(texts(&inputs)).await.unwrap().into_inner();
    let dim = full.outputs[0].shape[1];
    assert!(dim > 0);

    for asked in [0, dim] {
        let grpc_f = c.model_infer(with_output_dim(texts(&inputs), asked)).await.unwrap().into_inner();
        let grpc_i =
            c.model_infer(with_int8(with_output_dim(texts(&inputs), asked), dim as usize)).await.unwrap().into_inner();
        let reply = post(
            addr,
            COHERE_EMBED,
            &json!({
                "model": NAME,
                "texts": inputs,
                "output_dimension": asked,
                "embedding_types": ["float", "int8"]
            }),
        )
        .await;
        assert_eq!(reply.status, 200, "output_dimension {asked}: {}", String::from_utf8_lossy(&reply.body));
        let body = reply.json();
        assert_eq!(float_rows(&body), vectors(&grpc_f), "output_dimension {asked}");
        assert_eq!(signed_rows(&body, "int8"), raw_rows(&grpc_i, dim as usize), "output_dimension {asked}");
        assert_eq!(body["meta"]["billed_units"]["input_tokens"], int_param(&grpc_f, "input_tokens"));
    }

    let over = dim + 1;
    let grpc_over = refused(&mut c, with_output_dim(texts(&inputs), over)).await;
    let reply = post(addr, COHERE_EMBED, &json!({ "model": NAME, "texts": inputs, "output_dimension": over })).await;
    assert_eq!(reply.status, 400, "{}", String::from_utf8_lossy(&reply.body));
    assert_eq!(reply.error().2, grpc_over.message());

    let grpc_i8 = refused(&mut c, with_int8(with_output_dim(texts(&inputs), over), over as usize)).await;
    let reply = post(
        addr,
        COHERE_EMBED,
        &json!({ "model": NAME, "texts": inputs, "output_dimension": over, "embedding_types": ["int8"] }),
    )
    .await;
    assert_eq!(reply.status, 400, "{}", String::from_utf8_lossy(&reply.body));
    assert_eq!(reply.error().2, grpc_i8.message());

    s.stop().await;
}

/// A width the model declares under its own: the float rows are that
/// `output_dim`'s cut, and the int8 pass sends ranges of the asked width,
/// not the model's, which ModelInfer would refuse as the wrong shape.
#[tokio::test]
async fn a_declared_narrower_width_cuts_every_type_as_model_infer_does() {
    let bundle = crate::json_edge::parity::matryoshka("mrl-cohere");
    let (s, mut c, addr) = serve_edge(vec![model(&bundle, 1)], MAX, Serve::default()).await;
    let name = bundle.file_name().unwrap().to_str().unwrap().to_owned();
    let inputs = ["hello world", "a second text"];
    let infer = || {
        let mut r = with_output_dim(texts(&inputs), 8);
        r.model_name = name.clone();
        r
    };
    let grpc_f = c.model_infer(infer()).await.unwrap().into_inner();
    assert_eq!(grpc_f.outputs[0].shape, [2, 8]);
    let grpc_i = c.model_infer(with_int8(infer(), 8)).await.unwrap().into_inner();
    let mut ub = infer();
    ub.parameters.insert("quantization".into(), string_param("QUANTIZE_UBINARY"));
    let grpc_ub = c.model_infer(ub).await.unwrap().into_inner();

    let reply = post(
        addr,
        COHERE_EMBED,
        &json!({
            "model": name,
            "texts": inputs,
            "output_dimension": 8,
            "embedding_types": ["float", "int8", "ubinary"]
        }),
    )
    .await;
    assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
    let body = reply.json();
    assert_eq!(float_rows(&body), vectors(&grpc_f));
    assert_eq!(signed_rows(&body, "int8"), raw_rows(&grpc_i, 8));
    assert_eq!(signed_rows(&body, "ubinary"), raw_rows(&grpc_ub, 1));

    s.stop().await;
    let _ = std::fs::remove_dir_all(&bundle);
}

/// Empty texts, a missing model, an unknown input_type, an unknown embedding
/// type, and a truncate value outside NONE, START, and END are a 400 that
/// names the field. A batch over the session limit is ModelInfer's refusal.
#[tokio::test]
async fn bad_fields_are_400_and_a_batch_over_the_limit_is_the_calls() {
    let (s, mut c, addr) = tiny_edge(1).await;

    for (body, says) in [
        (r#"{"texts":["a"]}"#, "`model` is required"),
        (r#"{"model":"tiny-bert-bundle"}"#, "`texts` is required"),
        (r#"{"model":"tiny-bert-bundle","texts":[]}"#, "empty array"),
        (r#"{"model":"tiny-bert-bundle","texts":["a"],"input_type":"image"}"#, "input_type `image`"),
        (r#"{"model":"tiny-bert-bundle","texts":["a"],"embedding_types":["half"]}"#, "entry `half`"),
        (r#"{"model":"tiny-bert-bundle","texts":["a"],"truncate":"MIDDLE"}"#, "truncate `MIDDLE`"),
        (r#"{"model":"tiny-bert-bundle","texts":["a"],"truncate":"none"}"#, "truncate `none`"),
        (r#"{"model":"tiny-bert-bundle","texts":["a"],"truncate":"LEFT"}"#, "truncate `LEFT`"),
    ] {
        let reply = call(addr, "POST", COHERE_EMBED, &[JSON], Some(body.as_bytes())).await;
        assert_eq!(reply.status, 400, "{body}");
        let (kind, code, msg) = reply.error();
        assert_eq!((kind.as_str(), code.as_str()), ("invalid_request_error", "INVALID_ARGUMENT"), "{body}: {msg}");
        assert!(msg.contains(says), "{body}: {msg}");
    }

    let many = vec!["a"; 65];
    let grpc = refused(&mut c, texts(&many)).await;
    let reply = post(addr, COHERE_EMBED, &json!({ "model": NAME, "texts": many })).await;
    assert_eq!(reply.status, 400, "{}", String::from_utf8_lossy(&reply.body));
    let (kind, code, msg) = reply.error();
    assert_eq!(
        (kind.as_str(), code.as_str(), msg.as_str()),
        ("invalid_request_error", "TURBO_E_CAPACITY", grpc.message())
    );

    s.stop().await;
}

#[tokio::test]
async fn cohere_embed_enforces_auth_method_and_size_limits() {
    let auth = AuthConfig::from_tokens(["read-token"], ["admin-token"]).unwrap();
    let serve = Serve { auth: Some(auth), ..Serve::default() };
    let (s, mut c, addr) = serve_edge(vec![model(&tiny(), 1)], 4096, serve).await;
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

    // Body over message ceiling -> the call's RESOURCE_EXHAUSTED, 413.
    let big_text = "a ".repeat(4096);
    let mut grpc_req = tonic::Request::new(texts(&[&big_text]));
    grpc_req.metadata_mut().insert("authorization", "Bearer read-token".parse().unwrap());
    let grpc = c.model_infer(grpc_req).await.expect_err("a message over the limit");
    assert_eq!(grpc.code(), Code::ResourceExhausted);
    let big = json!({ "model": NAME, "texts": [big_text] });
    let too_large = post_with(addr, COHERE_EMBED, &[("authorization", "Bearer read-token")], &big).await;
    assert_eq!(too_large.status, 413, "{}", String::from_utf8_lossy(&too_large.body));
    let (kind, code, msg) = too_large.error();
    assert_eq!((kind.as_str(), code.as_str()), ("invalid_request_error", "RESOURCE_EXHAUSTED"));
    assert!(msg.contains("4096"), "{msg}");

    s.stop().await;
}

/// A multi-type `/v2/embed` is one ModelInfer: held to the client's
/// `grpc-timeout`, it frees its priority lane on expiry and counts once.
#[tokio::test]
async fn multi_type_cohere_embed_enforces_single_deadline_and_counts_once() {
    const MODEL_INFER: &str = "inference.GRPCInferenceService/ModelInfer";
    let (s, _c, addr) = tiny_edge(1).await;
    let multi = json!({
        "model": NAME,
        "texts": ["hello world"],
        "embedding_types": ["float", "int8", "ubinary"]
    });

    let held = s.hold(NAME).unwrap();
    let waiting = [("x-turbo-priority", "interactive"), ("grpc-timeout", "200m")];
    let started = std::time::Instant::now();
    let reply = post_with(addr, COHERE_EMBED, &waiting, &multi).await;
    assert_eq!(refused_as(&reply), says(504, "server_error", "DEADLINE_EXCEEDED"));
    assert!(started.elapsed() >= Duration::from_millis(150), "{:?}", started.elapsed());
    assert_eq!(s.priority_queue_depths(NAME).unwrap(), (0, 0));
    assert_eq!(counted(&s, MODEL_INFER, "DEADLINE_EXCEEDED"), 1);

    let bad_timeout = post_with(addr, COHERE_EMBED, &[("grpc-timeout", "soon")], &multi).await;
    assert_eq!(refused_as(&bad_timeout), says(400, "invalid_request_error", "INVALID_ARGUMENT"));

    drop(held);
    let ok = post_with(addr, COHERE_EMBED, &[("grpc-timeout", "5S")], &multi).await;
    assert_eq!(ok.status, 200, "{}", String::from_utf8_lossy(&ok.body));
    let body = ok.json();
    assert!(body["embeddings"]["float"].is_array());
    assert!(body["embeddings"]["int8"].is_array());
    assert!(body["embeddings"]["ubinary"].is_array());
    assert_eq!(counted(&s, MODEL_INFER, "OK"), 1);

    s.stop().await;
}

/// Untrusted `output_dimension` values (including `i64::MAX`, `10_000_000_000`,
/// and widths that would exceed `--max-message-bytes` if `int8_ranges` were
/// allocated) never allocate `int8_ranges`: known models answer ModelInfer's
/// 400 INVALID_ARGUMENT refusal and unknown models answer 404 NOT_FOUND.
#[tokio::test]
async fn untrusted_output_dimension_and_unknown_model_never_allocate_int8_ranges() {
    const MODEL_INFER: &str = "inference.GRPCInferenceService/ModelInfer";
    let (s, mut c, addr) = serve_edge(vec![model(&tiny(), 1)], 4096, Serve::default()).await;
    let inputs = ["hello world"];

    for bad_dim in [i64::MAX, 10_000_000_000_i64, 2000, -1] {
        let mut grpc_req = with_output_dim(texts(&inputs), bad_dim);
        grpc_req.parameters.insert("quantization".into(), string_param("QUANTIZE_INT8"));
        let grpc = refused(&mut c, grpc_req).await;
        assert_eq!(grpc.code(), Code::InvalidArgument, "output_dimension {bad_dim}");

        for kind in ["int8", "uint8"] {
            let reply = post(
                addr,
                COHERE_EMBED,
                &json!({
                    "model": NAME,
                    "texts": inputs,
                    "output_dimension": bad_dim,
                    "embedding_types": [kind]
                }),
            )
            .await;
            assert_eq!(
                refused_as(&reply),
                says(400, "invalid_request_error", "TURBO_E_INVALID_ARGUMENT"),
                "{kind} output_dimension {bad_dim}: {}",
                String::from_utf8_lossy(&reply.body)
            );
            assert_eq!(reply.error().2, grpc.message(), "{kind} output_dimension {bad_dim}");
        }
    }

    let mut unknown_req = texts(&inputs);
    unknown_req.model_name = "no-such-model".into();
    let grpc_unknown = refused(&mut c, unknown_req).await;
    assert_eq!(grpc_unknown.code(), Code::NotFound);

    for (dim, kind) in [
        (Some(i64::MAX), "int8"),
        (Some(i64::MAX), "uint8"),
        (Some(10_000_000_000_i64), "int8"),
        (Some(10_000_000_000_i64), "uint8"),
        (Some(2000), "int8"),
        (None, "uint8"),
    ] {
        let mut payload = json!({
            "model": "no-such-model",
            "texts": inputs,
            "embedding_types": [kind]
        });
        if let Some(d) = dim {
            payload["output_dimension"] = json!(d);
        }
        let reply = post(addr, COHERE_EMBED, &payload).await;
        assert_eq!(
            refused_as(&reply),
            says(404, "invalid_request_error", "TURBO_E_BUNDLE_NOT_FOUND"),
            "{kind} {dim:?}: {}",
            String::from_utf8_lossy(&reply.body)
        );
        assert_eq!(reply.error().2, grpc_unknown.message(), "{kind} {dim:?}");
    }
    assert_eq!(counted(&s, MODEL_INFER, "NOT_FOUND"), 7, "one over gRPC, six over JSON");

    s.stop().await;
}
