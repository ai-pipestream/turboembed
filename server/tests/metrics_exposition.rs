//! Issue #3240: the `/metrics` scrape follows one convention and says so.
//! It parses under a strict reader in both the Prometheus text format and
//! OpenMetrics, chosen by the scraper's `Accept` header; every family is
//! in docs/metrics.md and the other way round; inference series carry the
//! served model; a wait for a session is counted apart from the forward
//! pass; and the process, build and device memory series are there.

#![cfg(feature = "full")]

use crate::common;
#[path = "metrics_exposition/parse.rs"]
mod parse;

use std::collections::BTreeSet;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tonic::metadata::MetadataValue;
use tonic::{Code, Request};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::result::{AnalyzeDocument, AnalyzeOutput, AnalyzeStreamRequest, analyze_stream_request::Kind};
use turbo_kserve::{Serve, Server};

use common::*;
use parse::{Family, Sample, parse};

/// The `Accept` header Prometheus 3 sends by default.
const PROMETHEUS_ACCEPT: &str = "application/openmetrics-text;version=1.0.0;escaping=allow-utf-8;q=0.6,\
    application/openmetrics-text;version=0.0.1;q=0.5,text/plain;version=1.0.0;escaping=allow-utf-8;q=0.4,\
    text/plain;version=0.0.4;q=0.3,*/*;q=0.2";

const NO_ANSWER: Duration = Duration::from_secs(20);

async fn serve_scraped(sessions: u32) -> Server {
    let model = ModelConfig {
        bundle: tiny().to_str().unwrap().to_string(),
        name: None,
        device: Device::Index(cpu()),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions,
    };
    let serve = Serve { admin: true, metrics_listen: Some("127.0.0.1:0".parse().unwrap()), ..Serve::default() };
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![model], MAX, serve).await.unwrap();
    s.load().await.unwrap();
    s
}

/// One scrape over HTTP: its Content-Type and body.
async fn scrape(s: &Server, accept: Option<&str>) -> (String, String) {
    let mut stream = TcpStream::connect(s.metrics_addr().unwrap()).await.unwrap();
    let accept = accept.map(|a| format!("Accept: {a}\r\n")).unwrap_or_default();
    let req = format!("GET /metrics HTTP/1.1\r\nHost: localhost\r\n{accept}Connection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let raw = String::from_utf8(raw).unwrap();
    let (head, body) = raw.split_once("\r\n\r\n").expect("a head and a body");
    assert!(head.starts_with("HTTP/1.1 200 OK\r\n"), "{head}");
    let content_type = head.lines().find_map(|l| l.strip_prefix("Content-Type: ")).expect("a Content-Type");
    (content_type.to_owned(), body.to_owned())
}

fn interactive(texts: &[&[u8]]) -> Request<turbo_kserve::proto::ModelInferRequest> {
    let mut req = Request::new(texts_req(NAME, texts));
    req.metadata_mut().insert("x-turbo-priority", MetadataValue::from_static("interactive"));
    req
}

fn samples<'a>(families: &'a [Family], name: &str) -> Vec<&'a Sample> {
    families.iter().flat_map(|f| &f.samples).filter(|s| s.name == name).collect()
}

/// The one sample of `name` whose labels include every pair in `labels`.
fn value(families: &[Family], name: &str, labels: &[(&str, &str)]) -> f64 {
    let hits: Vec<&Sample> =
        samples(families, name).into_iter().filter(|s| labels.iter().all(|(k, v)| s.label(k) == Some(v))).collect();
    assert_eq!(hits.len(), 1, "one {name}{labels:?}, found {hits:?}");
    hits[0].value
}

/// The family names in the tables of docs/metrics.md.
fn documented() -> BTreeSet<String> {
    let page = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/metrics.md")).unwrap();
    let rows = page.lines().filter_map(|l| l.strip_prefix("| `"));
    let names = rows.filter_map(|l| l.split_once('`')).map(|(name, _)| name.to_owned());
    // The table of changed labels quotes selectors, not family names. The
    // sink's families exist only with a sink (docs/grpc-sink.md), and the
    // process readings only where the host gives them.
    let family = |n: &String| n.chars().all(|c| c == '_' || c.is_ascii_alphanumeric());
    let here = |n: &String| match n.as_str() {
        "process_resident_memory_bytes" => cfg!(target_os = "linux"),
        "process_cpu_seconds_total" => cfg!(unix),
        // Only a model that batches has it (tests/request_batching.rs).
        "turbo_kserve_model_batch_requests" => false,
        n => !n.starts_with("turbo_kserve_sink_"),
    };
    names.filter(family).filter(here).collect()
}

#[tokio::test]
async fn the_scrape_parses_in_both_formats_and_matches_the_documented_families() {
    let s = serve_scraped(2).await;
    let mut k = kserve(&s).await;
    assert_eq!(embed_shape(&mut k, NAME, &[b"one", b"two"]).await, vec![2, 32]);
    k.model_infer(interactive(&[b"three"])).await.unwrap();
    let mut c = Analysis::connect(format!("http://{}", s.local_addr())).await.unwrap().max_decoding_message_size(MAX);
    let mut stream = open_stream(&mut c, 0, 2, 0).await;
    stream.send("vector", NAME, "a streamed document", None).await;
    let graph = AnalyzeDocument {
        id: "graph".into(),
        model: NAME.into(),
        text: b"A document graph runs no model.".to_vec(),
        output: AnalyzeOutput::DocumentGraph as i32,
        ..Default::default()
    };
    stream.tx.send(AnalyzeStreamRequest { kind: Some(Kind::Document(graph)) }).await.unwrap();
    stream.sent.push("graph".into());
    assert_eq!(stream.half_close().collect().await.len(), 2);

    let (text_type, text_body) = scrape(&s, None).await;
    let (open_type, open_body) = scrape(&s, Some(PROMETHEUS_ACCEPT)).await;
    assert_eq!(text_type, "text/plain; version=0.0.4; charset=utf-8");
    assert_eq!(open_type, "application/openmetrics-text; version=1.0.0; charset=utf-8");
    for version in ["0.0.1", "2.0.0"] {
        let accept = format!("application/openmetrics-text;version={version},text/plain;version=0.0.4;q=0.5");
        let (fallback_type, fallback_body) = scrape(&s, Some(&accept)).await;
        assert_eq!(fallback_type, text_type);
        assert!(parse(&fallback_body, false).is_ok());
    }

    let text = parse(&text_body, false).unwrap_or_else(|e| panic!("text format: {e}\n{text_body}"));
    let open = parse(&open_body, true).unwrap_or_else(|e| panic!("OpenMetrics: {e}\n{open_body}"));

    // The two formats carry the same families and the same series; only
    // the header spelling of a counter or info family differs.
    let series = |families: &[Family]| -> BTreeSet<String> {
        let all = families.iter().flat_map(|f| &f.samples);
        let label = |(k, v): &(String, String)| match (k.as_str(), v.parse::<f64>()) {
            ("le", Ok(bound)) => format!("le={bound}"),
            _ => format!("{k}={v}"),
        };
        all.map(|s| format!("{}{{{}}}", s.name, s.labels.iter().map(label).collect::<Vec<_>>().join(","))).collect()
    };
    assert_eq!(text.len(), open.len());
    assert_eq!(series(&text), series(&open));
    let build = open.iter().find(|f| f.name == "turbo_kserve_build").expect("the build family");
    assert_eq!(build.kind, "info");
    assert!(open.iter().any(|f| f.name == "turbo_kserve_rpc_requests" && f.kind == "counter"));

    // Every family served is documented, and every documented family is
    // served.
    let served: BTreeSet<String> = text.iter().map(|f| f.name.clone()).collect();
    assert_eq!(served, documented(), "docs/metrics.md and the scrape name different families");

    // The gRPC labels follow the OpenTelemetry RPC conventions.
    let infer = [
        ("rpc_system_name", "grpc"),
        ("rpc_method", "inference.GRPCInferenceService/ModelInfer"),
        ("rpc_status_code", "OK"),
    ];
    assert_eq!(value(&text, "turbo_kserve_rpc_requests_total", &infer), 2.0);
    assert_eq!(value(&text, "turbo_kserve_rpc_duration_seconds_count", &infer), 2.0);
    for s in samples(&text, "turbo_kserve_rpc_requests_total") {
        let names: Vec<&str> = s.labels.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(names, ["rpc_system_name", "rpc_method", "rpc_status_code"]);
    }

    // The inference series carry the served model: three forward passes
    // of the tiny model over four rows, one ask in each lane it was
    // asked in, and the graph batch under no model.
    let model = [("model", NAME)];
    assert_eq!(value(&text, "turbo_kserve_model_device_seconds_count", &model), 3.0);
    assert_eq!(value(&text, "turbo_kserve_model_session_hold_seconds_count", &model), 3.0);
    assert_eq!(value(&text, "turbo_kserve_model_run_failures_total", &model), 0.0);
    assert_eq!(value(&text, "turbo_kserve_batch_size_count", &model), 3.0);
    assert_eq!(value(&text, "turbo_kserve_batch_size_sum", &model), 4.0);
    assert_eq!(value(&text, "turbo_kserve_batch_size_count", &[("model", "")]), 1.0);
    for lane in ["none", "interactive", "bulk"] {
        let granted = [("model", NAME), ("priority", lane), ("outcome", "granted")];
        assert_eq!(value(&text, "turbo_kserve_model_session_requests_total", &granted), 1.0, "{lane}");
        let waited = [("model", NAME), ("priority", lane)];
        assert_eq!(value(&text, "turbo_kserve_model_queue_wait_seconds_count", &waited), 1.0, "{lane}");
    }

    // The process, build and device memory series carry real readings.
    assert!(value(&text, "process_start_time_seconds", &[]) > 1.7e9);
    assert_eq!(value(&text, "turbo_kserve_build_info", &[("version", env!("CARGO_PKG_VERSION"))]), 1.0);
    if cfg!(target_os = "linux") {
        assert!(value(&text, "process_resident_memory_bytes", &[]) > 1e6);
        assert!(value(&text, "process_cpu_seconds_total", &[]) > 0.0);
    }
    let device = cpu().to_string();
    let cpu_device = [("device", device.as_str()), ("backend", "cpu"), ("kind", "cpu")];
    let total = value(&text, "turbo_kserve_device_memory_total_bytes", &cpu_device);
    assert!(total > 1e8, "the host's memory: {total}");
    if cfg!(target_os = "linux") {
        let used = value(&text, "turbo_kserve_device_memory_used_bytes", &cpu_device);
        assert!(used > 0.0 && used <= total, "{used} of {total}");
    }
    s.stop().await;
}

#[tokio::test]
async fn a_wait_for_a_session_is_counted_apart_from_the_forward_pass() {
    let s = serve_scraped(1).await;
    let mut k = kserve(&s).await;
    let held = s.hold(NAME).unwrap();

    // Refused at once: a plain call takes no place in a lane.
    let plain = within("a plain call", NO_ANSWER, k.model_infer(texts_req(NAME, &[b"plain"]))).await;
    assert_eq!(plain.unwrap_err().code(), Code::Unavailable);

    // Gone while it waits: its deadline passes with the session held.
    let mut late = interactive(&[b"late"]);
    late.metadata_mut().insert("grpc-timeout", MetadataValue::from_static("50m"));
    let late = within("a call past its deadline", NO_ANSWER, k.model_infer(late)).await;
    assert!(matches!(late.unwrap_err().code(), Code::DeadlineExceeded | Code::Cancelled));

    // The expired call's client hears before the server gives up its
    // place in the lane: wait for that, so the depth below counts the
    // queued call alone and the hold is timed from after it asked.
    wait_for("the expired call to leave the lane", NO_ANSWER, || s.priority_queue_depths(NAME).unwrap().0 == 0).await;

    // Granted after a wait the test controls: 150 ms behind the hold.
    let mut waiter = kserve(&s).await;
    let call = tokio::spawn(async move { waiter.model_infer(interactive(&[b"waits"])).await });
    wait_for("the call to queue", NO_ANSWER, || s.priority_queue_depths(NAME).unwrap().0 == 1).await;
    let hold_started = std::time::Instant::now();
    tokio::time::sleep(Duration::from_millis(150)).await;
    let held_while_queued = hold_started.elapsed().as_secs_f64();
    drop(held);
    within("the queued call", NO_ANSWER, call).await.unwrap().unwrap();

    let labels =
        |lane: &'static str, outcome: &'static str| [("model", NAME), ("priority", lane), ("outcome", outcome)];
    let asks = "turbo_kserve_model_session_requests_total";
    wait_for("the expired call to be counted", NO_ANSWER, || {
        let text = parse(&s.metrics(), false).unwrap();
        value(&text, asks, &labels("interactive", "cancelled")) == 1.0
    })
    .await;
    let page = s.metrics();
    let text = parse(&page, false).unwrap_or_else(|e| panic!("{e}\n{page}"));
    assert_eq!(value(&text, asks, &labels("none", "granted")), 1.0, "the test's own hold");
    assert_eq!(value(&text, asks, &labels("none", "busy")), 1.0);
    assert_eq!(value(&text, asks, &labels("interactive", "granted")), 1.0);
    assert_eq!(value(&text, asks, &labels("interactive", "busy")), 0.0);

    // The wait is in the wait histogram and not in the device one: the
    // queue wait includes the measured hold interval, and the tiny
    // model's one forward pass is far shorter than that wait.
    let lane = [("model", NAME), ("priority", "interactive")];
    let model = [("model", NAME)];
    let waited = value(&text, "turbo_kserve_model_queue_wait_seconds_sum", &lane);
    let device = value(&text, "turbo_kserve_model_device_seconds_sum", &model);
    assert_eq!(value(&text, "turbo_kserve_model_queue_wait_seconds_count", &lane), 1.0);
    assert_eq!(value(&text, "turbo_kserve_model_device_seconds_count", &model), 1.0);
    // The scrape rounds seconds to six decimal places: one unit of the
    // last place is allowed.
    assert!(
        waited + 0.000_001 >= held_while_queued,
        "the queued call waited {waited} s behind a hold of {held_while_queued} s"
    );
    assert!(device < waited, "device time {device} s is not the {waited} s wait");
    let under_100ms = [("model", NAME), ("priority", "interactive"), ("le", "0.1")];
    assert_eq!(value(&text, "turbo_kserve_model_queue_wait_seconds_bucket", &under_100ms), 0.0);
    // Both holds are counted: the test's own and the granted call's.
    assert_eq!(value(&text, "turbo_kserve_model_session_hold_seconds_count", &model), 2.0);
    s.stop().await;
}

#[tokio::test]
async fn an_unloaded_model_takes_its_series_with_it() {
    let s = serve_scraped(1).await;
    let mut c = Analysis::connect(format!("http://{}", s.local_addr())).await.unwrap().max_decoding_message_size(MAX);
    c.load_bundle(load_req("extra", tiny().to_str().unwrap(), 1, 0)).await.unwrap();
    let mut k = kserve(&s).await;
    assert_eq!(embed_shape(&mut k, "extra", &[b"one"]).await, vec![1, 32]);
    assert!(s.metrics().contains("turbo_kserve_model_device_seconds_count{model=\"extra\"} 1"));
    let unload = turbo_kserve::proto::result::UnloadBundleRequest { name: "extra".into() };
    c.unload_bundle(unload).await.unwrap();
    let page = s.metrics();
    assert!(!page.contains("model=\"extra\""), "{page}");
    assert!(page.contains(&format!("turbo_kserve_model_device_seconds_count{{model=\"{NAME}\"}} 0")), "{page}");
    s.stop().await;
}
