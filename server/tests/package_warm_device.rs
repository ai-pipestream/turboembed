//! Device proof for config-reload package warming on CUDA and Level Zero
//! (#4057): reloading a config that replaces GLiNER and GLiNER2 packages with
//! `sessions=2` warms every encoder session and device head before the swap,
//! adds zero step-metric counts for the warming passes, reports the measured
//! first served request latency after the swap (no timing bound is asserted),
//! and refuses a reload
//! whose warming pass fails (`max_seq=4`) while the previous GPU registration
//! keeps serving.

#![cfg(feature = "full")]

mod common;
#[path = "gliner2_progressive/fixture.rs"]
mod gliner2_fixture;
#[path = "gliner_progressive/fixture.rs"]
mod gliner_fixture;
#[allow(dead_code)]
#[path = "glirel_progressive/support.rs"]
mod support;

use std::path::{Path, PathBuf};
use std::time::Instant;

use tokio_stream::StreamExt as _;
use turbo_kserve::api::{TURBO_E_CAPACITY, version};
use turbo_kserve::config::{Args, DEFAULT_MAX_MESSAGE_BYTES as MAX};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::*;
use turbo_kserve::{Serve, Server};
use turbo_scratch::Scratch;

use support::{device_available, graph, label, run_relations};

fn esc(p: &Path) -> String {
    p.to_str().unwrap().replace('\\', "\\\\").replace('"', "\\\"")
}

fn write_config(path: &Path, entries: &[(&str, &Path, &str, u32, &str)]) {
    let list: Vec<String> = entries
        .iter()
        .map(|(name, bundle, device, sessions, extra)| {
            format!(
                r#"{{"name":"{name}","bundle":"{}","device":"{device}","sessions":{sessions}{extra}}}"#,
                esc(bundle)
            )
        })
        .collect();
    std::fs::write(path, format!(r#"{{"models":[{}]}}"#, list.join(","))).unwrap();
}

async fn start_from_config(cfg_path: &Path) -> Server {
    let argv = ["--listen", "127.0.0.1:0", "--config", cfg_path.to_str().unwrap(), "--admin"];
    let args = Args::parse_with(argv.into_iter().map(String::from), |_| None).unwrap();
    let serve = Serve {
        admin: args.admin,
        batching: args.batching,
        reload: args.reload,
        profiles: args.profiles,
        ..Serve::default()
    };
    let server = Server::start(args.listen, args.models, args.max_message_bytes, serve).await.unwrap();
    server.load().await.unwrap();
    server
}

async fn run_gliner_once(client: &mut AnalysisServiceClient<tonic::transport::Channel>, model: &str) -> f64 {
    let t0 = Instant::now();
    let mut stream = client
        .analyze_document_progressive(AnalyzePipelineRequest {
            doc_id: "warm-check".into(),
            text: "Ada Lovelace worked on the Analytical Engine in London.".into(),
            model: model.into(),
            steps: vec!["turbo-tokenize:gliner-words".into(), "turbo:gliner".into()],
            open_span: Some(OpenSpanSchema {
                labels: vec!["person".into(), "location".into()],
                threshold: Some(0.5),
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
    let mut complete = false;
    while let Some(ev) = stream.next().await {
        match ev.unwrap().event {
            Some(Event::StepFailed(f)) => panic!("gliner failed: {f:?}"),
            Some(Event::Complete(_)) => complete = true,
            _ => {}
        }
    }
    assert!(complete);
    t0.elapsed().as_secs_f64() * 1e3
}

fn gliner2_seeded() -> Vec<u8> {
    let text = "Jobs founded Apple in Cupertino.";
    let toks = [(0, 4), (5, 12), (13, 18), (19, 21), (22, 31), (31, 32)];
    let mentions = [(0, 4, 0, 1, "PERSON"), (13, 18, 2, 3, "ORG"), (22, 31, 4, 5, "LOC")];
    graph(text, &[(0, text.len() as u32)], &toks, &mentions)
}

fn step_count_for(metrics: &str, step: &str) -> u64 {
    metrics
        .lines()
        .filter(|l| l.starts_with("turbo_kserve_steps_total{") && l.contains(&format!("step=\"{step}\"")))
        .filter_map(|l| l.split_whitespace().last()?.parse::<u64>().ok())
        .sum()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn pkg_or_fixture(env_name: &str, fallback: fn() -> PathBuf) -> PathBuf {
    match std::env::var_os(env_name) {
        Some(p) => turbo_pins::require(PathBuf::from(p)),
        None => fallback(),
    }
}

#[tokio::test]
async fn config_reload_warms_gliner_and_gliner2_on_available_gpus() {
    let req_cuda = std::env::var("TURBO_TEST_REQUIRE_CUDA").is_ok_and(|v| !v.is_empty() && v != "0");
    let req_l0 = std::env::var("TURBO_TEST_REQUIRE_LEVELZERO").is_ok_and(|v| !v.is_empty() && v != "0");
    let mut targets = Vec::new();
    for (backend, required) in [("cuda", req_cuda), ("levelzero", req_l0)] {
        if let Some((_, ord, name)) = device_available(backend) {
            targets.push((backend, ord, name));
        } else if required {
            panic!("TURBO_TEST_REQUIRE_{} set but no {backend} device listed ({})", backend.to_uppercase(), version());
        }
    }
    if targets.is_empty() {
        println!("config_reload_warms_gliner_and_gliner2_on_available_gpus: skipped (no CUDA or Level Zero device)");
        return;
    }

    let gliner_pkg = pkg_or_fixture("GLINER_PACKAGE", gliner_fixture::package_with_core);
    let gliner2_pkg = pkg_or_fixture("GLINER2_PACKAGE", gliner2_fixture::package_with_core);

    for (backend, ord, dev_name) in targets {
        let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-warm-dev-{backend}-{}", std::process::id())));
        std::fs::create_dir_all(dir.path()).unwrap();
        let cfg = dir.join("models.json");
        let dev = format!("{backend}:{ord}");

        // 1. Initial start with sessions=1 on the GPU.
        write_config(&cfg, &[("gliner", &gliner_pkg, &dev, 1, ""), ("gliner2", &gliner2_pkg, &dev, 1, "")]);
        let server = start_from_config(&cfg).await;
        let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr()))
            .await
            .unwrap()
            .max_decoding_message_size(MAX)
            .max_encoding_message_size(MAX);

        // 2. Reload replacing both packages with sessions=2 on the GPU.
        write_config(&cfg, &[("gliner", &gliner_pkg, &dev, 2, ""), ("gliner2", &gliner2_pkg, &dev, 2, "")]);
        let report = server.reload_config().await.unwrap();
        assert!(report.replaced.contains(&"gliner".to_owned()), "{backend}: {report:?}");
        assert!(report.replaced.contains(&"gliner2".to_owned()), "{backend}: {report:?}");

        // Warming passes must not increment step metrics before any request.
        let m_before = server.metrics();
        assert_eq!(step_count_for(&m_before, "turbo:gliner"), 0, "{backend}: gliner warm counted in metrics");
        assert_eq!(
            step_count_for(&m_before, "turbo:zero-shot-relations"),
            0,
            "{backend}: gliner2 warm counted in metrics"
        );

        // 3. Measure first served request vs subsequent 10 steady requests.
        //    These latencies are reported below only; no first-vs-steady bound is asserted.
        let g_first = run_gliner_once(&mut client, "gliner").await;
        let mut g_later = Vec::with_capacity(10);
        for _ in 0..10 {
            g_later.push(run_gliner_once(&mut client, "gliner").await);
        }

        let seeded = gliner2_seeded();
        let labels = vec![label("founded", "", ""), label("located in", "", "")];
        let t0 = Instant::now();
        let (f, _) = run_relations(&mut client, "gliner2", seeded.clone(), labels.clone(), 0.5, false).await;
        assert!(f.is_empty(), "{f:?}");
        let r_first = t0.elapsed().as_secs_f64() * 1e3;
        let mut r_later = Vec::with_capacity(10);
        for _ in 0..10 {
            let t = Instant::now();
            let (f, _) = run_relations(&mut client, "gliner2", seeded.clone(), labels.clone(), 0.5, false).await;
            assert!(f.is_empty(), "{f:?}");
            r_later.push(t.elapsed().as_secs_f64() * 1e3);
        }

        let m_after = server.metrics();
        assert_eq!(step_count_for(&m_after, "turbo:gliner"), 11, "{backend}: expected 11 real gliner calls");
        assert_eq!(
            step_count_for(&m_after, "turbo:zero-shot-relations"),
            11,
            "{backend}: expected 11 real gliner2 calls"
        );
        println!(
            "warm reload on {backend} ({dev_name}, sessions=2): gliner first={g_first:.2}ms steady_p50={:.2}ms; \
             gliner2 first={r_first:.2}ms steady_p50={:.2}ms",
            median(g_later),
            median(r_later)
        );

        // 4. Reload whose warming pass fails (max_seq=4) is refused and keeps serving old sessions.
        write_config(
            &cfg,
            &[("gliner", &gliner_pkg, &dev, 2, r#","max_seq":4"#), ("gliner2", &gliner2_pkg, &dev, 2, "")],
        );
        let err = server.reload_config().await.unwrap_err();
        assert_eq!(err.code, TURBO_E_CAPACITY, "{backend}: {err:?}");
        // Old GPU registration still answers cleanly.
        let _ = run_gliner_once(&mut client, "gliner").await;
        server.stop().await;
    }
}
