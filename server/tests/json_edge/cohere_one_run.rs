//! `POST /v2/embed` as one ModelInfer (#3814, #3779): every requested type
//! from one encoder run, under the client's one deadline
//! (docs/http-json.md).

use std::time::Duration;

use serde_json::json;
use turbo_kserve::config::BatchingConfig;

use crate::json_edge::cohere_embed::{float_rows, signed_rows, string_param, with_int8};
use crate::json_edge::guards::counted;
use crate::json_edge::http::{post, post_with};
use crate::json_edge::kserve::*;
use crate::json_edge::{COHERE_EMBED, int_param, serve_edge, tiny_edge};

/// Forward passes of the tiny model so far.
fn passes(s: &Server) -> u64 {
    let line = format!("turbo_kserve_model_device_seconds_count{{model=\"{NAME}\"}} ");
    s.metrics().lines().find_map(|l| l.strip_prefix(&line)).map_or(0, |n| n.parse().unwrap())
}

/// The output `name` of a ModelInfer answer, as rows of `width` bytes.
fn output_rows(resp: &ModelInferResponse, name: &str, width: usize) -> Vec<Vec<u8>> {
    let k = resp.outputs.iter().position(|o| o.name == name).unwrap_or_else(|| panic!("no {name} output"));
    resp.raw_output_contents[k].chunks_exact(width).map(<[u8]>::to_vec).collect()
}

/// #3814 and #3779: every type of a request comes from one encoder run,
/// the one ModelInfer naming `vectors`, `vectors_int8` and
/// `vectors_ubinary`, so the session is waited for once and the client's
/// deadline is never started over. A session held for part of the
/// timeout delays the one run, and the answer still comes in time.
#[tokio::test]
async fn every_type_comes_from_one_encoder_run_under_the_clients_deadline() {
    const MODEL_INFER: &str = "inference.GRPCInferenceService/ModelInfer";
    let (s, mut c, addr) = tiny_edge(1).await;
    let inputs = ["hello world", "second document"];
    let dim = c.model_infer(texts(&inputs)).await.unwrap().into_inner().outputs[0].shape[1] as usize;
    let mut one = with_int8(texts(&inputs), dim);
    one.parameters.remove("quantization");
    one.outputs = ["vectors", "vectors_int8", "vectors_ubinary"]
        .map(|n| InferRequestedOutputTensor { name: n.into(), parameters: HashMap::new() })
        .to_vec();
    let grpc = c.model_infer(one).await.unwrap().into_inner();
    let body = json!({ "model": NAME, "texts": inputs, "embedding_types": ["ubinary", "float", "int8"] });

    let held = s.hold(NAME).unwrap();
    let release = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(400)).await;
        drop(held);
    });
    let (before, calls, started) = (passes(&s), counted(&s, MODEL_INFER, "OK"), std::time::Instant::now());
    let waiting = [("x-turbo-priority", "interactive"), ("grpc-timeout", "3S")];
    let reply = post_with(addr, COHERE_EMBED, &waiting, &body).await;
    release.await.unwrap();
    assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
    assert!(started.elapsed() >= Duration::from_millis(350), "the run waited for the session");
    assert!(started.elapsed() < Duration::from_secs(3), "{:?}", started.elapsed());
    assert_eq!(passes(&s) - before, 1, "one encoder run for three types");
    assert_eq!(counted(&s, MODEL_INFER, "OK") - calls, 1, "one ModelInfer");

    let body = reply.json();
    let floats: Vec<Vec<f32>> = output_rows(&grpc, "vectors", dim * 4)
        .iter()
        .map(|row| row.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
        .collect();
    assert_eq!(float_rows(&body), floats);
    assert_eq!(signed_rows(&body, "int8"), output_rows(&grpc, "vectors_int8", dim));
    assert_eq!(signed_rows(&body, "ubinary"), output_rows(&grpc, "vectors_ubinary", dim.div_ceil(8)));
    assert_eq!(body["meta"]["billed_units"]["input_tokens"], int_param(&grpc, "input_tokens"));
    s.stop().await;
}

/// Cohere's `truncate` defaults to `END`: a request that leaves it out,
/// or sends null, is cut as `"END"` and ModelInfer's `TRUNCATE_RIGHT`
/// cut it, never by the bundle's own policy (the call names
/// `TRUNCATE_RIGHT` itself; edge/cohere_embed_tests.rs).
#[tokio::test]
async fn an_absent_truncate_cuts_as_cohere_end() {
    let (s, mut c, addr) = tiny_edge(1).await;
    let two_ended = format!("{}{}", "apple ".repeat(80), "river ".repeat(80));
    let mut right = texts(&[&two_ended]);
    right.parameters.insert("truncate".into(), string_param("TRUNCATE_RIGHT"));
    let right = c.model_infer(right).await.unwrap().into_inner();
    for body in [
        json!({ "model": NAME, "texts": [&two_ended] }),
        json!({ "model": NAME, "texts": [&two_ended], "truncate": null }),
        json!({ "model": NAME, "texts": [&two_ended], "truncate": "END" }),
    ] {
        let reply = post(addr, COHERE_EMBED, &body).await;
        assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
        let answer = reply.json();
        assert_eq!(float_rows(&answer), vectors(&right), "{body}");
        assert_eq!(answer["meta"]["truncated_rows"], 1, "{body}");
    }
    s.stop().await;
}

/// Types in one group make the plain call a gRPC caller sends for that
/// group (`ubinary` alone is `QUANTIZE_UBINARY`), so on a model with
/// request batching the route's call joins a batch with that gRPC call:
/// two calls, one encoder run, and each answers as it would alone.
#[tokio::test]
async fn one_group_alone_batches_with_the_grpc_call_it_is() {
    let batching = BatchingConfig { max_queue_delay_us: 1_500_000, ..BatchingConfig::default() };
    let serve = Serve { batching: vec![batching], ..Serve::default() };
    let (s, mut c, addr) = serve_edge(vec![model(&tiny(), 1)], MAX, serve).await;
    let ubinary = |text: &str| {
        let mut r = texts(&[text]);
        r.parameters.insert("quantization".into(), string_param("QUANTIZE_UBINARY"));
        r.parameters.insert("truncate".into(), string_param("TRUNCATE_RIGHT"));
        r
    };
    let body = json!({ "model": NAME, "texts": ["second document"], "embedding_types": ["ubinary", "binary"] });
    let before = passes(&s);
    let mut other = c.clone();
    let (grpc, reply) = tokio::join!(other.model_infer(ubinary("first document")), post(addr, COHERE_EMBED, &body));
    assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
    assert_eq!(grpc.unwrap().into_inner().outputs[0].datatype, "UINT8");
    assert_eq!(passes(&s) - before, 1, "the route's call and the gRPC call shared one run");
    let alone = c.model_infer(ubinary("second document")).await.unwrap().into_inner();
    let dim = alone.outputs[0].shape[1] as usize;
    assert_eq!(signed_rows(&reply.json(), "ubinary"), output_rows(&alone, "vectors", dim));
    s.stop().await;
}

/// A request asking for two or more type groups (`float`, `int8`, `uint8`,
/// `ubinary`, `binary`, `base64`) sends one coded F32 ModelInfer call, so
/// on a batching model it shares one encoder run with concurrent plain F32
/// `/v2/embed` and gRPC ModelInfer calls of the same options, and answers
/// identically to an unbatched call.
#[tokio::test]
async fn multiple_type_groups_batch_with_plain_f32_calls_in_one_run() {
    let batching = BatchingConfig { max_queue_delay_us: 1_500_000, ..BatchingConfig::default() };
    let serve = Serve { batching: vec![batching], ..Serve::default() };
    let (s, mut c, addr) = serve_edge(vec![model(&tiny(), 1)], MAX, serve).await;
    let grpc_f32 = |text: &str| {
        let mut r = texts(&[text]);
        r.parameters.insert("truncate".into(), string_param("TRUNCATE_RIGHT"));
        r
    };
    let float_body = json!({ "model": NAME, "texts": ["second document"], "embedding_types": ["float"] });
    let multi_body = json!({
        "model": NAME,
        "texts": ["third document", "fourth document"],
        "embedding_types": ["float", "int8", "uint8", "ubinary", "binary", "base64"]
    });

    let before = passes(&s);
    let held = s.hold(NAME).unwrap();
    let grpc_task = tokio::spawn(async move { c.model_infer(grpc_f32("first document")).await });
    let float_client = float_body.clone();
    let float_task = tokio::spawn(async move { post(addr, COHERE_EMBED, &float_client).await });
    let multi_client = multi_body.clone();
    let multi_task = tokio::spawn(async move { post(addr, COHERE_EMBED, &multi_client).await });
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while s.batching_queued_rows(NAME).unwrap() != 4 {
        assert!(tokio::time::Instant::now() < deadline, "timed out waiting for four rows to queue");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    drop(held);

    let (grpc_out, float_reply, multi_reply) =
        (grpc_task.await.unwrap().unwrap().into_inner(), float_task.await.unwrap(), multi_task.await.unwrap());
    assert_eq!(float_reply.status, 200, "{}", String::from_utf8_lossy(&float_reply.body));
    assert_eq!(multi_reply.status, 200, "{}", String::from_utf8_lossy(&multi_reply.body));
    assert_eq!(passes(&s) - before, 1, "gRPC F32, float /v2/embed and multi-type /v2/embed shared one pass");
    s.stop().await;

    let (unbatched, mut uc, uaddr) = tiny_edge(1).await;
    let want_grpc = uc.model_infer(grpc_f32("first document")).await.unwrap().into_inner();
    let want_float = post(uaddr, COHERE_EMBED, &float_body).await.json();
    let want_multi = post(uaddr, COHERE_EMBED, &multi_body).await.json();
    assert_eq!(grpc_out.raw_output_contents, want_grpc.raw_output_contents);
    assert_eq!(float_reply.json()["embeddings"], want_float["embeddings"]);
    let got_multi = multi_reply.json();
    assert_eq!(got_multi["embeddings"], want_multi["embeddings"]);
    assert_eq!(got_multi["texts"], want_multi["texts"]);
    assert_eq!(got_multi["meta"], want_multi["meta"]);
    unbatched.stop().await;
}
