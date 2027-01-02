//! No feature lives only in JSON: every answer is the adapted gRPC
//! call's answer, read back from the JSON and compared with what the
//! same request gets over gRPC.

use serde_json::{Value, json};
use turbo_kserve::proto::result::CapabilitiesRequest;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;

use crate::json_edge::http::{get, post};
use crate::json_edge::kserve::*;
use crate::json_edge::{EMBEDDINGS, MODELS, certs, int_param, serve_edge, tiny_edge};

/// The rows of a float answer as the little-endian float32 bytes a
/// client holds once it has read each JSON number.
fn float_rows(answer: &Value) -> Vec<Vec<u8>> {
    answer["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| {
            let numbers = d["embedding"].as_array().unwrap_or_else(|| panic!("no number array in {d}"));
            numbers.iter().flat_map(|n| (n.as_f64().unwrap() as f32).to_le_bytes()).collect()
        })
        .collect()
}

/// The rows of a base64 answer, decoded.
fn base64_rows(answer: &Value) -> Vec<Vec<u8>> {
    answer["data"].as_array().unwrap().iter().map(|d| certs::der(d["embedding"].as_str().unwrap())).collect()
}

/// Asks the edge for `input` in both encodings and holds each answer to
/// `grpc`, the ModelInfer answer to the same rows: the same bytes row
/// by row, the served name, and the call's own token count as the usage.
async fn same_as_grpc(addr: std::net::SocketAddr, mut request: Value, grpc: &ModelInferResponse) {
    let raw = &grpc.raw_output_contents[0];
    let (batch, dim) = (grpc.outputs[0].shape[0] as usize, grpc.outputs[0].shape[1] as usize);
    assert_eq!(raw.len(), batch * dim * 4);
    let want: Vec<&[u8]> = raw.chunks(dim * 4).collect();
    let tokens = int_param(grpc, "input_tokens");
    for encoding in [None, Some("float"), Some("base64")] {
        if let Some(e) = encoding {
            request["encoding_format"] = json!(e);
        }
        let reply = post(addr, EMBEDDINGS, &request).await;
        assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
        let answer = reply.json();
        let rows = if encoding == Some("base64") { base64_rows(&answer) } else { float_rows(&answer) };
        assert_eq!(rows, want, "{encoding:?}: not the bytes ModelInfer answered");
        assert_eq!(answer["object"], "list");
        assert_eq!(answer["model"], grpc.model_name.as_str());
        assert_eq!(answer["usage"], json!({ "prompt_tokens": tokens, "total_tokens": tokens }));
        for (k, d) in answer["data"].as_array().unwrap().iter().enumerate() {
            assert_eq!((d["object"].as_str(), d["index"].as_u64()), (Some("embedding"), Some(k as u64)));
            assert_eq!(d.as_object().unwrap().len(), 3, "{d}");
        }
        assert_eq!(answer.as_object().unwrap().len(), 4, "{answer}");
    }
}

#[tokio::test]
async fn text_inputs_answer_the_vectors_and_tokens_of_model_infer() {
    let (s, mut c, addr) = tiny_edge(1).await;
    let cases = reference();
    let prefixed: Vec<String> =
        cases.iter().map(|k| format!("{}{}", if k.role == "PROMPT_QUERY" { "query: " } else { "" }, k.text)).collect();
    let t: Vec<&str> = prefixed.iter().map(String::as_str).collect();
    let grpc = c.model_infer(texts(&t)).await.unwrap().into_inner();
    // The usage is the tokenizer pass's own count: every reference row's ids.
    assert_eq!(int_param(&grpc, "input_tokens"), cases.iter().map(|k| k.ids.len() as i64).sum::<i64>());
    for (k, v) in cases.iter().zip(vectors(&grpc)) {
        matches(&k.text, &v, &k.vector);
    }
    same_as_grpc(addr, json!({ "model": NAME, "input": t }), &grpc).await;

    // One string is one row; escapes and non-ASCII text arrive as written.
    let odd = "caf\u{e9} \"quoted\"\n\ttabbed \u{1f600}";
    let grpc = c.model_infer(texts(&[odd])).await.unwrap().into_inner();
    same_as_grpc(addr, json!({ "model": NAME, "input": odd, "user": "someone" }), &grpc).await;
    same_as_grpc(addr, json!({ "model": NAME, "input": [odd] }), &grpc).await;
    s.stop().await;
}

#[tokio::test]
async fn token_inputs_answer_the_vectors_and_tokens_of_model_infer() {
    let (s, mut c, addr) = tiny_edge(1).await;
    let rows: Vec<Vec<i32>> = reference().into_iter().map(|k| k.ids).collect();
    assert!(rows.iter().any(|r| r.len() != rows[0].len()), "the rows are ragged, so the padding is exercised");
    let grpc = c.model_infer(typed_tokens(&rows, false)).await.unwrap().into_inner();
    assert_eq!(int_param(&grpc, "input_tokens"), rows.iter().map(|r| r.len() as i64).sum::<i64>());
    same_as_grpc(addr, json!({ "model": NAME, "input": rows }), &grpc).await;
    // Raw rows count their mask the same way.
    let raw = c.model_infer(raw_tokens(&rows, false)).await.unwrap().into_inner();
    assert_eq!(int_param(&raw, "input_tokens"), int_param(&grpc, "input_tokens"));

    let one = c.model_infer(typed_tokens(&rows[..1], false)).await.unwrap().into_inner();
    same_as_grpc(addr, json!({ "model": NAME, "input": rows[0] }), &one).await;
    s.stop().await;
}

/// The tiny bundle declaring Matryoshka widths 8 and 16 under its own 32.
/// `tag` keeps the directories of tests that run side by side apart.
pub(crate) fn matryoshka(tag: &str) -> PathBuf {
    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../target/json-edge-tests/{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for f in ["tokenizer.json", "reference/reference.safetensors", "weights/model.safetensors"] {
        std::fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
        std::fs::copy(tiny().join(f), dir.join(f)).unwrap();
    }
    let mut m: Value = serde_json::from_slice(&std::fs::read(tiny().join("manifest.json")).unwrap()).unwrap();
    m["embed"]["output_dims"] = json!([8, 16]);
    std::fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    dir
}

/// `dimensions` is ModelInfer's `output_dim`: a declared width answers
/// that call's cut and renormalized vectors, and a width the model does
/// not declare is the call's refusal, a 400 a client does not retry.
#[tokio::test]
async fn dimensions_is_the_output_dim_of_model_infer() {
    let bundle = matryoshka("mrl");
    let (s, mut c, addr) = serve_edge(vec![model(&bundle, 1)], MAX, Serve::default()).await;
    let name = bundle.file_name().unwrap().to_str().unwrap().to_owned();
    let infer = |dim: i64| {
        let mut r = with(texts(&["hello world", "a second text"]), "output_dim", int(dim));
        r.model_name = name.clone();
        r
    };
    for dim in [8, 16, 32] {
        let grpc = c.model_infer(infer(dim)).await.unwrap().into_inner();
        assert_eq!(grpc.outputs[0].shape, [2, dim]);
        for v in vectors(&grpc) {
            assert!((norm(&v) - 1.0).abs() < 1e-5, "width {dim} is renormalized");
        }
        let request = json!({ "model": name, "input": ["hello world", "a second text"], "dimensions": dim });
        same_as_grpc(addr, request, &grpc).await;
    }
    let refused = c.model_infer(infer(12)).await.unwrap_err();
    assert_eq!(refusal(&refused), (Code::Unimplemented, 513, 6));
    let reply = post(addr, EMBEDDINGS, &json!({ "model": name, "input": "hello world", "dimensions": 12 })).await;
    assert_eq!(reply.status, 400);
    assert_eq!(
        reply.error(),
        ("invalid_request_error".into(), "TURBO_E_UNSUPPORTED_OPTION".into(), refused.message().into())
    );
    s.stop().await;
    let _ = std::fs::remove_dir_all(&bundle);
}

/// The model list is the Capabilities listing: the same names, in the
/// same order, with the tasks it gives them.
#[tokio::test]
async fn the_model_list_is_the_capabilities_listing() {
    let named = |name: &str| ModelConfig { name: Some(name.into()), ..model(&tiny(), 1) };
    let (s, _c, addr) = serve_edge(vec![named("zeta/embed"), named("alpha")], MAX, Serve::default()).await;
    let mut analysis = AnalysisServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap();
    let caps = analysis.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    let want: Vec<Value> = caps
        .bundles
        .iter()
        .map(|b| json!({ "id": b.name, "object": "model", "created": 0, "owned_by": "turboembed", "task": b.task }))
        .collect();
    assert_eq!(caps.bundles.iter().map(|b| b.name.as_str()).collect::<Vec<_>>(), ["zeta/embed", "alpha"]);
    let reply = get(addr, MODELS).await;
    assert_eq!(reply.status, 200);
    assert_eq!(reply.json(), json!({ "object": "list", "data": want }));
    assert_eq!(get(addr, MODELS).await.body, reply.body, "the same state lists alike");

    // One model by its name, as a client writes it into the path.
    for path in ["/v1/models/zeta/embed", "/v1/models/zeta%2Fembed"] {
        let one = get(addr, path).await;
        assert_eq!((one.status, one.json()), (200, want[0].clone()), "{path}");
    }
    assert_eq!(get(addr, "/v1/models/alpha").await.json(), want[1]);
    let absent = get(addr, "/v1/models/nope").await;
    assert_eq!((absent.status, absent.error().0.as_str()), (404, "invalid_request_error"));

    // A listed model is one the embeddings route serves by that name.
    let reply = post(addr, EMBEDDINGS, &json!({ "model": "zeta/embed", "input": "hello" })).await;
    assert_eq!((reply.status, reply.json()["model"].as_str()), (200, Some("zeta/embed")));
    s.stop().await;
}
