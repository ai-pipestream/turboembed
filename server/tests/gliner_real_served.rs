//! Real-checkpoint server parity and `AnalyzeDocumentProgressive` latency for
//! GLiNER (`urchade/gliner_small-v2.1`) and GLiNER2 (`fastino/gliner2-base-v1`)
//! packages over gRPC on CPU vs CUDA or Level Zero (`device=<backend>:0` and
//! `device=select`), at both `PRECISION_MODEL` and `PRECISION_EXACT` (#2918, #2920).

#![cfg(feature = "full")]

mod common;
#[path = "glirel_progressive/support.rs"]
mod support;

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::Value;
use tokio_stream::StreamExt as _;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis_layers::Entities;
use turbo_gliner::Decisions;
use turbo_kserve::api::version;
use turbo_kserve::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use turbo_kserve::proto::ModelMetadataRequest;
use turbo_kserve::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::document::codecs;
use turbo_kserve::{Serve, Server};

use support::{device_available, extract_rows, graph, label, run_relations};

/// Tolerance for probability scores (GLiNER entity scores and GLiNER2
/// relation scores), both in `[0, 1]`.
const PROBABILITY_TOLERANCE: f32 = 1e-4;
/// Tolerance for raw GLiNER logits, which are not probabilities.
const LOGIT_TOLERANCE: f32 = 1e-4;

/// One served GLiNER row: `(start, end, label, probability, logit)`.
type GlinerRow = (u32, u32, String, f32, f32);

#[derive(Debug, PartialEq)]
struct GlinerParity {
    max_probability_diff: f32,
    max_logit_diff: f32,
    near_threshold_decision_divergences: usize,
}

/// Compares unfiltered served GLiNER rows, as the GLiNER2 and GLiREL
/// patterns in this suite do. A row whose probability lies within
/// `PROBABILITY_TOLERANCE` of `threshold` is near-threshold; if the two
/// sides then disagree on the threshold decision (present on one side
/// only, or on opposite sides of `threshold`), that is counted as a
/// near-threshold decision divergence and fails the comparison instead
/// of being filtered out of either side.
fn compare_gliner_rows(want: &[GlinerRow], got: &[GlinerRow], threshold: f32) -> Result<GlinerParity, String> {
    fn key(r: &GlinerRow) -> (u32, u32, &str) {
        (r.0, r.1, r.2.as_str())
    }
    let near = |r: &GlinerRow| (r.3 - threshold).abs() <= PROBABILITY_TOLERANCE;
    let mut divergences = 0usize;
    for w in want {
        match got.iter().find(|g| key(g) == key(w)) {
            None if near(w) => divergences += 1,
            Some(g) if (w.3 >= threshold) != (g.3 >= threshold) && (near(w) || near(g)) => divergences += 1,
            _ => {}
        }
    }
    divergences += got.iter().filter(|g| near(g) && !want.iter().any(|w| key(w) == key(g))).count();
    if divergences > 0 {
        return Err(format!(
            "{divergences} near-threshold decision divergence(s) at threshold {threshold}: want {want:?} vs got {got:?}"
        ));
    }
    if want.len() != got.len() {
        return Err(format!("row count {} vs {}: want {want:?} vs got {got:?}", want.len(), got.len()));
    }
    let mut parity =
        GlinerParity { max_probability_diff: 0.0, max_logit_diff: 0.0, near_threshold_decision_divergences: 0 };
    for (w, g) in want.iter().zip(got) {
        if key(w) != key(g) {
            return Err(format!("row key {:?} vs {:?}", key(w), key(g)));
        }
        if (w.3 >= threshold) != (g.3 >= threshold) {
            return Err(format!("decision at threshold {threshold} for {:?}: probability {} vs {}", key(w), w.3, g.3));
        }
        let dp = (w.3 - g.3).abs();
        if dp > PROBABILITY_TOLERANCE {
            return Err(format!("probability diff {dp} for {:?}: {} vs {}", key(w), w.3, g.3));
        }
        let dl = (w.4 - g.4).abs();
        if dl > LOGIT_TOLERANCE {
            return Err(format!("logit diff {dl} for {:?}: {} vs {}", key(w), w.4, g.4));
        }
        parity.max_probability_diff = parity.max_probability_diff.max(dp);
        parity.max_logit_diff = parity.max_logit_diff.max(dl);
    }
    Ok(parity)
}
const SENTENCE: &str = "Barack Obama met Angela Merkel in Berlin on 3 May 2015 to discuss the Paris climate accord , \
                        while Apple announced a new iPhone in Cupertino .";
const TEXT_WORDS: [&str; 8] = ["the", "cat", "sat", "on", "a", "mat", "and", "slept"];
const LABELS_32: [&str; 32] = [
    "person",
    "organization",
    "location",
    "date",
    "city",
    "country",
    "company",
    "product",
    "event",
    "time",
    "money",
    "law",
    "language",
    "group",
    "animal",
    "food",
    "color",
    "sport",
    "book",
    "film",
    "song",
    "game",
    "drug",
    "disease",
    "school",
    "river",
    "planet",
    "ship",
    "car",
    "phone",
    "street",
    "award",
];

fn env_path(name: &str) -> PathBuf {
    turbo_pins::require(PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}"))))
}

fn gpu_targets() -> Vec<(&'static str, DeviceBackend, u32, String)> {
    let req_cuda = std::env::var("TURBO_TEST_REQUIRE_CUDA").is_ok_and(|v| !v.is_empty() && v != "0");
    let req_l0 = std::env::var("TURBO_TEST_REQUIRE_LEVELZERO").is_ok_and(|v| !v.is_empty() && v != "0");
    let mut targets = Vec::new();
    for (name, pb, required) in
        [("cuda", DeviceBackend::Cuda, req_cuda), ("levelzero", DeviceBackend::Levelzero, req_l0)]
    {
        if let Some((_, ord, dev_name)) = device_available(name) {
            targets.push((name, pb, ord, dev_name));
        } else if required {
            panic!("TURBO_TEST_REQUIRE_{} set but no {name} device listed ({})", name.to_uppercase(), version());
        }
    }
    assert!(!targets.is_empty(), "no GPU device listed ({})", version());
    targets
}

fn words_text(n: usize) -> String {
    (0..n).map(|i| TEXT_WORDS[i % TEXT_WORDS.len()]).collect::<Vec<_>>().join(" ")
}

fn stats(mut ms: Vec<f64>) -> String {
    ms.sort_by(f64::total_cmp);
    let n = ms.len();
    let at = |q: f64| ms[((q * (n - 1) as f64).round() as usize).min(n - 1)];
    format!("min {:.2} p50 {:.2} mean {:.2} p99 {:.2}", ms[0], at(0.5), ms.iter().sum::<f64>() / n as f64, at(0.99))
}

struct LoadSpec<'a> {
    name: &'a str,
    pkg: &'a Path,
    device_name: Option<DeviceName>,
    select_device: bool,
    precision: u32,
    want_backend: DeviceBackend,
}

async fn load_pkg(
    client: &mut AnalysisServiceClient<tonic::transport::Channel>,
    kserve: &mut GrpcInferenceServiceClient<tonic::transport::Channel>,
    spec: LoadSpec<'_>,
) -> BundleExecution {
    let cap = client
        .load_bundle(LoadBundleRequest {
            name: spec.name.into(),
            bundle: spec.pkg.to_string_lossy().into_owned(),
            sessions: 1,
            precision: spec.precision,
            device_name: spec.device_name,
            select_device: spec.select_device,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner()
        .capabilities
        .unwrap();
    let exec = cap.execution.expect("execution placement");
    assert_eq!(exec.backend, spec.want_backend as i32, "{}", spec.name);
    let meta = kserve
        .model_metadata(ModelMetadataRequest { name: spec.name.into(), version: String::new() })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(meta.properties.get("execution.device_name"), Some(&exec.device_name), "{}", spec.name);
    exec
}

async fn run_gliner(
    client: &mut AnalysisServiceClient<tonic::transport::Channel>,
    model: &str,
    text: &str,
    labels: &[&str],
    threshold: f32,
) -> Vec<GlinerRow> {
    let mut stream = client
        .analyze_document_progressive(AnalyzePipelineRequest {
            doc_id: "real-gliner".into(),
            text: text.into(),
            model: model.into(),
            steps: vec!["turbo-tokenize:gliner-words".into(), "turbo:gliner".into()],
            open_span: Some(OpenSpanSchema {
                labels: labels.iter().map(|s| (*s).to_owned()).collect(),
                threshold: Some(threshold),
                nested: false,
                token_windows: false,
                verify_english_mentions: false,
                prompts: Vec::new(),
                ensemble: None,
            }),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    let mut complete = None;
    while let Some(ev) = stream.next().await {
        match ev.unwrap().event {
            Some(Event::StepFailed(f)) => panic!("gliner step failed on {model}: {f:?}"),
            Some(Event::Complete(c)) => complete = Some(c),
            _ => {}
        }
    }
    let done = complete.expect("complete graph");
    let doc = import(&DocumentGraph::from_bytes(&done.graph).unwrap(), codecs()).unwrap();
    let entities = doc.get::<Entities>().expect("entities layer");
    let decisions = doc.get::<Decisions>().expect("decisions layer");
    let (starts, ends) = entities.spans.columns();
    (0..entities.score.len())
        .map(|i| {
            let label = entities.kinds.label(entities.kind[i]).to_owned();
            (starts[i], ends[i], label, entities.score[i] as f32, decisions.logits[i])
        })
        .collect()
}

fn gliner2_cases() -> Vec<(String, Vec<String>, Vec<u8>)> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../analysis/relation/tests/fixtures/gliner2/real.json");
    let reference: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    reference["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let text = case["text"].as_str().unwrap().to_owned();
            let labels: Vec<String> =
                case["labels"].as_array().unwrap().iter().map(|l| l.as_str().unwrap().to_owned()).collect();
            let mut toks = Vec::new();
            let mut i = 0;
            let bytes = text.as_bytes();
            while i < bytes.len() {
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                let start = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i > start {
                    toks.push((start as u32, i as u32));
                }
            }
            let mentions: Vec<(u32, u32, u32, u32, &str)> =
                toks.iter().enumerate().map(|(idx, &(s, e))| (s, e, idx as u32, (idx + 1) as u32, "ENT")).collect();
            let seeded = graph(&text, &[(0, text.len() as u32)], &toks, &mentions);
            (text, labels, seeded)
        })
        .collect()
}

#[tokio::test]
#[ignore = "needs GLINER_PACKAGE and GLINER2_PACKAGE; run with --release --features cuda|levelzero -- --ignored --nocapture"]
async fn real_gliner_and_gliner2_served_parity_and_latency() {
    let gliner_pkg = env_path("GLINER_PACKAGE");
    let gliner2_pkg = env_path("GLINER2_PACKAGE");
    let targets = gpu_targets();
    let reps: usize = std::env::var("SERVER_TIMING_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(50);

    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), MAX, Serve { admin: true, ..Serve::default() })
            .await
            .unwrap();
    let addr = format!("http://{}", server.local_addr());
    let mut client = AnalysisServiceClient::connect(addr.clone())
        .await
        .unwrap()
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);
    let mut kserve = GrpcInferenceServiceClient::connect(addr).await.unwrap();

    let cpu_dev = Some(DeviceName { backend: DeviceBackend::Cpu as i32, ordinal: 0 });
    let cases2 = gliner2_cases();
    let gliner_inputs = [
        ("sentence_4l", SENTENCE.to_owned(), &LABELS_32[..4]),
        ("sentence_32l", SENTENCE.to_owned(), &LABELS_32[..32]),
        ("128w_4l", words_text(128), &LABELS_32[..4]),
        ("384w_32l", words_text(384), &LABELS_32[..32]),
    ];

    for (prec_name, prec_val) in [("model", turbo::TURBO_PRECISION_MODEL), ("exact", turbo::TURBO_PRECISION_EXACT)] {
        let g_cpu = format!("gliner-cpu-{prec_name}");
        let r_cpu = format!("gliner2-cpu-{prec_name}");
        load_pkg(
            &mut client,
            &mut kserve,
            LoadSpec {
                name: &g_cpu,
                pkg: &gliner_pkg,
                device_name: cpu_dev,
                select_device: false,
                precision: prec_val,
                want_backend: DeviceBackend::Cpu,
            },
        )
        .await;
        load_pkg(
            &mut client,
            &mut kserve,
            LoadSpec {
                name: &r_cpu,
                pkg: &gliner2_pkg,
                device_name: cpu_dev,
                select_device: false,
                precision: prec_val,
                want_backend: DeviceBackend::Cpu,
            },
        )
        .await;

        for &(backend_name, pb, ord, ref dev_name) in &targets {
            let gpu_dev = Some(DeviceName { backend: pb as i32, ordinal: ord });
            let g_gpu = format!("gliner-{backend_name}-{prec_name}");
            let g_sel = format!("gliner-select-{backend_name}-{prec_name}");
            let r_gpu = format!("gliner2-{backend_name}-{prec_name}");
            let r_sel = format!("gliner2-select-{backend_name}-{prec_name}");

            let eg = load_pkg(
                &mut client,
                &mut kserve,
                LoadSpec {
                    name: &g_gpu,
                    pkg: &gliner_pkg,
                    device_name: gpu_dev,
                    select_device: false,
                    precision: prec_val,
                    want_backend: pb,
                },
            )
            .await;
            let es = load_pkg(
                &mut client,
                &mut kserve,
                LoadSpec {
                    name: &g_sel,
                    pkg: &gliner_pkg,
                    device_name: None,
                    select_device: true,
                    precision: prec_val,
                    want_backend: pb,
                },
            )
            .await;
            let er = load_pkg(
                &mut client,
                &mut kserve,
                LoadSpec {
                    name: &r_gpu,
                    pkg: &gliner2_pkg,
                    device_name: gpu_dev,
                    select_device: false,
                    precision: prec_val,
                    want_backend: pb,
                },
            )
            .await;
            let ers = load_pkg(
                &mut client,
                &mut kserve,
                LoadSpec {
                    name: &r_sel,
                    pkg: &gliner2_pkg,
                    device_name: None,
                    select_device: true,
                    precision: prec_val,
                    want_backend: pb,
                },
            )
            .await;
            assert_eq!(eg.device_name, *dev_name);
            assert_eq!(es.device_name, *dev_name);
            assert_eq!(er.device_name, *dev_name);
            assert_eq!(ers.device_name, *dev_name);
            println!(
                "placement {backend_name} ({prec_name}): gliner={:?} gliner2={:?}",
                eg.parts.as_ref().unwrap(),
                er.parts.as_ref().unwrap()
            );

            // 5 consecutive server-level parity runs for GLiNER and GLiNER2.
            let mut max_g_logit = 0.0f32;
            let mut max_g_probability = 0.0f32;
            let mut g_near_threshold_divergences = 0usize;
            let mut max_r_score = 0.0f32;
            for run in 1..=5 {
                for (shape, text, labels) in &gliner_inputs {
                    let want = run_gliner(&mut client, &g_cpu, text, labels, 0.5).await;
                    for target in [&g_gpu, &g_sel] {
                        let got = run_gliner(&mut client, target, text, labels, 0.5).await;
                        let parity = compare_gliner_rows(&want, &got, 0.5)
                            .unwrap_or_else(|e| panic!("gliner {shape} {target} run {run}: {e}"));
                        max_g_probability = max_g_probability.max(parity.max_probability_diff);
                        max_g_logit = max_g_logit.max(parity.max_logit_diff);
                        g_near_threshold_divergences += parity.near_threshold_decision_divergences;
                    }
                }
                for (idx, (_, labels, seeded)) in cases2.iter().enumerate() {
                    let req_labels: Vec<_> = labels.iter().map(|l| label(l, "", "")).collect();
                    let (f_cpu, done_cpu) =
                        run_relations(&mut client, &r_cpu, seeded.clone(), req_labels.clone(), 0.5, false).await;
                    assert!(f_cpu.is_empty(), "{f_cpu:?}");
                    let (_, want) = extract_rows(&done_cpu.graph);
                    for target in [&r_gpu, &r_sel] {
                        let (f_gpu, done_gpu) =
                            run_relations(&mut client, target, seeded.clone(), req_labels.clone(), 0.5, false).await;
                        assert!(f_gpu.is_empty(), "{f_gpu:?}");
                        let (_, got) = extract_rows(&done_gpu.graph);
                        assert_eq!(want.len(), got.len(), "gliner2 case {idx} {target} run {run}");
                        for (x, y) in want.iter().zip(&got) {
                            assert_eq!((x.0, x.1, &x.2), (y.0, y.1, &y.2), "gliner2 case {idx} {target} run {run}");
                            let d = (x.3 - y.3).abs();
                            assert!(
                                d <= PROBABILITY_TOLERANCE,
                                "gliner2 case {idx} {target} run {run}: probability diff {d}"
                            );
                            max_r_score = max_r_score.max(d);
                        }
                    }
                }
            }
            println!(
                "served parity 5/5 {backend_name} ({dev_name}, {prec_name}): gliner max_probability_diff={max_g_probability:.3e}, max_logit_diff={max_g_logit:.3e}, near_threshold_decision_divergences={g_near_threshold_divergences}, gliner2 max_probability_diff={max_r_score:.3e}"
            );

            // Timing at MODEL precision only (50 reps after 1 warm-up, CPU & GPU interleaved).
            if prec_name == "model" {
                for (shape, text, labels) in [
                    ("64w_4l", words_text(64), &LABELS_32[..4]),
                    ("128w_4l", words_text(128), &LABELS_32[..4]),
                    ("384w_4l", words_text(384), &LABELS_32[..4]),
                ] {
                    let (mut tc, mut tg) = (Vec::with_capacity(reps), Vec::with_capacity(reps));
                    for rep in 0..=reps {
                        let t0 = Instant::now();
                        let _ = run_gliner(&mut client, &g_cpu, &text, labels, 0.5).await;
                        let mc = t0.elapsed().as_secs_f64() * 1e3;
                        let t1 = Instant::now();
                        let _ = run_gliner(&mut client, &g_gpu, &text, labels, 0.5).await;
                        let mg = t1.elapsed().as_secs_f64() * 1e3;
                        if rep > 0 {
                            tc.push(mc);
                            tg.push(mg);
                        }
                    }
                    println!("grpc timing turbo:gliner {shape} cpu: {}", stats(tc));
                    println!("grpc timing turbo:gliner {shape} {backend_name}: {}", stats(tg));
                }

                let (_, labels, seeded) = &cases2[0];
                let req_labels: Vec<_> = labels.iter().map(|l| label(l, "", "")).collect();
                let (mut tc, mut tg) = (Vec::with_capacity(reps), Vec::with_capacity(reps));
                for rep in 0..=reps {
                    let t0 = Instant::now();
                    let _ = run_relations(&mut client, &r_cpu, seeded.clone(), req_labels.clone(), 0.5, false).await;
                    let mc = t0.elapsed().as_secs_f64() * 1e3;
                    let t1 = Instant::now();
                    let _ = run_relations(&mut client, &r_gpu, seeded.clone(), req_labels.clone(), 0.5, false).await;
                    let mg = t1.elapsed().as_secs_f64() * 1e3;
                    if rep > 0 {
                        tc.push(mc);
                        tg.push(mg);
                    }
                }
                println!("grpc timing turbo:zero-shot-relations (gliner2 case0) cpu: {}", stats(tc));
                println!("grpc timing turbo:zero-shot-relations (gliner2 case0) {backend_name}: {}", stats(tg));
            }
        }
    }

    server.stop().await;
}

#[cfg(test)]
mod parity_unit_tests {
    use super::*;

    fn row(probability: f32, logit: f32) -> GlinerRow {
        (0, 4, "person".to_owned(), probability, logit)
    }

    #[test]
    fn missing_near_threshold_row_is_a_decision_divergence() {
        // CPU returns 0.50005 at threshold 0.5; a GPU score of 0.49995 is
        // thresholded out, so the row is missing on that side.
        let err = compare_gliner_rows(&[row(0.50005, 0.0002)], &[], 0.5).unwrap_err();
        assert!(err.contains("1 near-threshold decision divergence"), "{err}");
    }

    #[test]
    fn opposite_sides_of_threshold_is_a_decision_divergence() {
        let err = compare_gliner_rows(&[row(0.50005, 0.0002)], &[row(0.49995, -0.0002)], 0.5).unwrap_err();
        assert!(err.contains("1 near-threshold decision divergence"), "{err}");
    }

    #[test]
    fn equal_near_threshold_rows_pass() {
        let parity = compare_gliner_rows(&[row(0.50005, 0.0002)], &[row(0.50005, 0.0002)], 0.5).unwrap();
        assert_eq!(parity.near_threshold_decision_divergences, 0);
        assert_eq!(parity.max_probability_diff, 0.0);
        assert_eq!(parity.max_logit_diff, 0.0);
    }
}
