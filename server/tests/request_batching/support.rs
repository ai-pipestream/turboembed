//! Servers with and without request batching, calls made alone and all
//! at once, and the comparison of their answers.

use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;

use tonic::metadata::MetadataValue;
use tonic::{Code, Request};
use turbo_kserve::config::{BatchingConfig, DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::infer_parameter::ParameterChoice;
use turbo_kserve::proto::model_infer_request::{InferInputTensor, InferRequestedOutputTensor};
use turbo_kserve::proto::{InferParameter, InferTensorContents, ModelInferRequest, ModelInferResponse};
use turbo_kserve::{Serve, Server};

use crate::request_batching::common::*;

/// A wait no healthy run comes near.
pub const NO_ANSWER: Duration = Duration::from_secs(30);

/// What one call came to: its answer, or its gRPC code and turbo-code.
pub type Answered = Result<ModelInferResponse, (Code, i32)>;

/// Full outcome including `turbo-field` and status message for field-level refusal parity.
pub type Detailed = Result<ModelInferResponse, (Code, i32, i32, String)>;

/// The parameters that describe the forward pass a call's rows rode in,
/// not the call: a batched call reports the shared pass's.
const OF_THE_PASS: [&str; 4] = ["h2d_bytes", "d2h_bytes", "host_allocs", "device_allocs"];

pub fn batching(delay: Duration) -> BatchingConfig {
    BatchingConfig { max_queue_delay_us: delay.as_micros() as u32, ..BatchingConfig::default() }
}

/// A server of one CPU model named `NAME`, loaded.
pub async fn serve_model(bundle: &Path, sessions: u32, max_batch: u32, batching: Vec<BatchingConfig>) -> Server {
    serve_model_on(cpu(), bundle, sessions, max_batch, batching).await
}

/// [`serve_model`] on the runtime's device `device`.
pub async fn serve_model_on(
    device: u32,
    bundle: &Path,
    sessions: u32,
    max_batch: u32,
    batching: Vec<BatchingConfig>,
) -> Server {
    let model = ModelConfig {
        bundle: bundle.to_str().unwrap().to_string(),
        name: Some(NAME.into()),
        device: Device::Index(device),
        precision: 0,
        max_batch,
        max_seq: 0,
        sessions,
    };
    let serve = Serve { batching, ..Serve::default() };
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![model], MAX, serve).await.unwrap();
    s.load().await.unwrap();
    s
}

pub fn string(v: &str) -> InferParameter {
    InferParameter { parameter_choice: Some(ParameterChoice::StringParam(v.into())) }
}

pub fn int(v: i64) -> InferParameter {
    InferParameter { parameter_choice: Some(ParameterChoice::Int64Param(v)) }
}

/// An embedding call of `texts` with `parameters`, answering to `id`.
pub fn embed(id: &str, texts: &[&str], parameters: &[(&str, InferParameter)]) -> ModelInferRequest {
    let texts: Vec<&[u8]> = texts.iter().map(|t| t.as_bytes()).collect();
    let mut req = texts_req(NAME, &texts);
    req.id = id.into();
    req.parameters = parameters.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
    req
}

/// An embedding call of `texts` in `raw_input_contents` with `parameters`.
pub fn raw_embed(id: &str, texts: &[&str], parameters: &[(&str, InferParameter)]) -> ModelInferRequest {
    let mut raw = Vec::new();
    for t in texts {
        raw.extend_from_slice(&(t.len() as u32).to_le_bytes());
        raw.extend_from_slice(t.as_bytes());
    }
    ModelInferRequest {
        model_name: NAME.into(),
        id: id.into(),
        parameters: parameters.iter().map(|(k, v)| (k.to_string(), v.clone())).collect(),
        inputs: vec![InferInputTensor {
            name: "texts".into(),
            datatype: "BYTES".into(),
            shape: vec![texts.len() as i64],
            parameters: HashMap::new(),
            contents: None,
        }],
        outputs: Vec::new(),
        raw_input_contents: vec![raw],
        model_version: String::new(),
    }
}

/// Sets `req.outputs` to `names`, in order.
pub fn with_outputs(mut req: ModelInferRequest, names: &[&str]) -> ModelInferRequest {
    req.outputs =
        names.iter().map(|n| InferRequestedOutputTensor { name: (*n).into(), parameters: HashMap::new() }).collect();
    req
}

/// Appends an `int8_ranges` input tensor (`[2, width]`), typed or raw.
pub fn with_ranges(mut req: ModelInferRequest, ranges: &[f32], raw: bool) -> ModelInferRequest {
    let width = (ranges.len() / 2) as i64;
    let contents = (!raw).then(|| InferTensorContents { fp32_contents: ranges.to_vec(), ..Default::default() });
    req.inputs.push(InferInputTensor {
        name: "int8_ranges".into(),
        datatype: "FP32".into(),
        shape: vec![2, width],
        parameters: HashMap::new(),
        contents,
    });
    if raw {
        req.raw_input_contents.push(ranges.iter().flat_map(|v| v.to_le_bytes()).collect());
    }
    req
}

fn bytes_input(name: &str, items: &[&str]) -> InferInputTensor {
    InferInputTensor {
        name: name.into(),
        datatype: "BYTES".into(),
        shape: vec![items.len() as i64],
        parameters: HashMap::new(),
        contents: Some(InferTensorContents {
            bytes_contents: items.iter().map(|b| b.as_bytes().to_vec()).collect(),
            ..Default::default()
        }),
    }
}

/// Detailed refusal: `(grpc_code, turbo_code, turbo_field, message)`.
pub fn detailed_refusal(s: &tonic::Status) -> (Code, i32, i32, String) {
    let code = s.metadata().get("turbo-code").and_then(|v| v.to_str().ok()).and_then(|v| v.parse().ok()).unwrap_or(0);
    let field = s.metadata().get("turbo-field").and_then(|v| v.to_str().ok()).and_then(|v| v.parse().ok()).unwrap_or(0);
    (s.code(), code, field, s.message().to_owned())
}

/// One call capturing field-level refusal metadata when it fails.
pub async fn call_detailed(mut k: Kserve, req: ModelInferRequest) -> Detailed {
    k.model_infer(Request::new(req)).await.map(tonic::Response::into_inner).map_err(|s| detailed_refusal(&s))
}

/// Every call's detailed outcome, one at a time, on a server with no batching.
pub async fn alone_detailed(bundle: &Path, reqs: &[ModelInferRequest]) -> Vec<Detailed> {
    let s = serve_model(bundle, 1, 0, Vec::new()).await;
    let k = kserve(&s).await;
    let mut out = Vec::new();
    for req in reqs {
        out.push(call_detailed(k.clone(), req.clone()).await);
    }
    s.stop().await;
    out
}

/// Holds the model's one session until all `total_rows` are queued, then
/// releases it so every call seals into one batch deterministically.
pub async fn together_sealed(s: &Server, reqs: &[ModelInferRequest], total_rows: usize) -> Vec<Detailed> {
    let held = s.hold(NAME).unwrap();
    let k = kserve(s).await;
    let calls: Vec<_> = reqs.iter().map(|req| tokio::spawn(call_detailed(k.clone(), req.clone()))).collect();
    wait_for("every row of the batch to queue", NO_ANSWER, || s.batching_queued_rows(NAME).unwrap() == total_rows)
        .await;
    drop(held);
    let mut out = Vec::new();
    for c in calls {
        out.push(within("a sealed batched call", NO_ANSWER, c).await.unwrap());
    }
    out
}

/// Asserts that a batched `Detailed` outcome matches an unbatched one:
/// identical status, `turbo-code`, `turbo-field` and message on failure,
/// and byte-for-byte identical response tensors and parameters on success.
pub fn assert_same_detailed(batched: &Detailed, alone: &Detailed, what: &str) {
    match (batched, alone) {
        (Ok(b), Ok(a)) => assert_same(&Ok(b.clone()), &Ok(a.clone()), what),
        (Err(b), Err(a)) => assert_eq!(b, a, "{what}: the refusal"),
        _ => panic!("{what}: batched {batched:?}, alone {alone:?}"),
    }
}

/// A rerank call of one query against `passages`.
pub fn rerank(id: &str, query: &str, passages: &[&str]) -> ModelInferRequest {
    ModelInferRequest {
        model_name: NAME.into(),
        id: id.into(),
        inputs: vec![bytes_input("query", &[query]), bytes_input("passages", passages)],
        ..Default::default()
    }
}

/// One call with its lane header and its timeout, if any.
pub async fn call(
    mut k: Kserve,
    req: ModelInferRequest,
    lane: Option<&'static str>,
    timeout: Option<Duration>,
) -> Answered {
    let mut req = Request::new(req);
    if let Some(lane) = lane {
        req.metadata_mut().insert("x-turbo-priority", MetadataValue::from_static(lane));
    }
    if let Some(t) = timeout {
        req.set_timeout(t);
    }
    k.model_infer(req).await.map(tonic::Response::into_inner).map_err(|s| refusal_or_code(&s))
}

/// A refusal's code and turbo-code; 0 for a status gRPC made itself.
fn refusal_or_code(s: &tonic::Status) -> (Code, i32) {
    if s.metadata().get("turbo-code").is_some() { refusal(s) } else { (s.code(), 0) }
}

/// Every call's outcome, one at a time, on a server with no batching.
pub async fn alone(bundle: &Path, max_batch: u32, reqs: &[ModelInferRequest]) -> Vec<Answered> {
    alone_on(cpu(), bundle, max_batch, reqs).await
}

/// [`alone`] on the runtime's device `device`.
pub async fn alone_on(device: u32, bundle: &Path, max_batch: u32, reqs: &[ModelInferRequest]) -> Vec<Answered> {
    let s = serve_model_on(device, bundle, 1, max_batch, Vec::new()).await;
    let k = kserve(&s).await;
    let mut out = Vec::new();
    for req in reqs {
        out.push(call(k.clone(), req.clone(), None, None).await);
    }
    s.stop().await;
    out
}

/// Every call's outcome, all sent at once in `lane`.
pub async fn together(s: &Server, reqs: &[ModelInferRequest], lane: Option<&'static str>) -> Vec<Answered> {
    let k = kserve(s).await;
    let calls = reqs.iter().map(|req| tokio::spawn(call(k.clone(), req.clone(), lane, None)));
    let calls: Vec<_> = calls.collect();
    let mut out = Vec::new();
    for c in calls {
        out.push(within("a batched call", NO_ANSWER, c).await.unwrap());
    }
    out
}

/// A batched call's outcome is the unbatched one: the same bytes, bit for
/// bit, the same tensor, and the same parameters but for the four that
/// count the shared pass's transfers.
pub fn assert_same(batched: &Answered, alone: &Answered, what: &str) {
    let (b, a) = match (batched, alone) {
        (Ok(b), Ok(a)) => (b, a),
        (Err(b), Err(a)) => return assert_eq!(b, a, "{what}: the refusal"),
        _ => panic!("{what}: batched {batched:?}, alone {alone:?}"),
    };
    assert_eq!(b.raw_output_contents, a.raw_output_contents, "{what}: the bytes");
    assert_eq!(b.outputs, a.outputs, "{what}: the tensor");
    assert_eq!((&b.id, &b.model_name, &b.model_version), (&a.id, &a.model_name, &a.model_version), "{what}");
    let own = |r: &ModelInferResponse| -> Vec<(String, InferParameter)> {
        let mut p: Vec<_> =
            r.parameters.clone().into_iter().filter(|(k, _)| !OF_THE_PASS.contains(&k.as_str())).collect();
        p.sort_by(|x, y| x.0.cmp(&y.0));
        p
    };
    assert_eq!(own(b), own(a), "{what}: the parameters");
    for k in OF_THE_PASS {
        assert!(b.parameters.contains_key(k), "{what}: {k} is still answered");
    }
}

/// The value of the metrics line that starts with `series` and a space.
pub fn metric(s: &Server, series: &str) -> Option<f64> {
    let page = s.metrics();
    let line = page.lines().find_map(|l| l.strip_prefix(series).and_then(|rest| rest.strip_prefix(' ')));
    line.map(|v| v.parse().unwrap_or_else(|_| panic!("{series}: {v} is not a number")))
}

/// A series of the model `NAME`, with any further labels spelled as the
/// page spells them; 0 when the page has no such line.
pub fn model_metric(s: &Server, family: &str, more: &str) -> f64 {
    metric(s, &format!("{family}{{model=\"{NAME}\"{more}}}")).unwrap_or(0.0)
}

/// Forward passes the model has run.
pub fn passes(s: &Server) -> f64 {
    model_metric(s, "turbo_kserve_model_device_seconds_count", "")
}
