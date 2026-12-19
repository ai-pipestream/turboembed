//! Full `jackboyla/glirel-large-v0` (`CC-BY-NC-SA-4.0`) checkpoint parity
//! served through `turbo-kserve` on CPU and on CUDA or Level Zero
//! (`device=<backend>:0` and `device=select`) against all three reference
//! cases in `analysis/relation/tests/fixtures/glirel/real.json`.

#![cfg(feature = "full")]

#[path = "glirel_progressive/support.rs"]
mod support;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::Value;
use turbo::deberta::package::digest;
use turbo_kserve::api::version;
use turbo_kserve::catalog::Catalog;
use turbo_kserve::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::{DeviceBackend, DeviceName, LoadBundleRequest};
use turbo_kserve::{Serve, Server};
use turbo_relation::glirel::words;
use turbo_zoo::{Acceptances, Home, Http, Index, Policy, UserId, Zoo};

use support::{device_available, extract_rows, graph, label, run_relations};

fn ensure_real_sealed_package() -> (PathBuf, PathBuf, String) {
    const ID: &str = "jackboyla-glirel-large-v0";
    const TOKENIZER: &str = "microsoft-deberta-v3-large-tokenizer";

    let home = Home::from_env().expect("a zoo home");
    let index = Index::builtin();
    let transport = Http::new();
    let zoo = Zoo::new(Index::builtin(), home.artifacts(), Policy::default(), &transport);
    let user = UserId::from_env().unwrap_or_else(|_| "test".parse().unwrap());
    let accepted = || Acceptances::load(&home.acceptances());
    let tokenizer = zoo.fetch_with(TOKENIZER, &user, accepted).unwrap().dir.clone();
    let entry = index.get(ID).unwrap();
    let checkpoint = match std::env::var_os("TURBO_GLIREL_CHECKPOINT") {
        Some(dir) => turbo_pins::require(PathBuf::from(dir)),
        None => zoo.fetch_with(ID, &user, accepted).unwrap().dir.clone(),
    };
    let sealed = home.dir().join("packages").join("jackboyla-glirel-large-v0-sealed");
    if !sealed.join("encoder-bundle/manifest.json").is_file() {
        let bin = std::fs::read(checkpoint.join("pytorch_model.bin")).unwrap();
        assert_eq!(digest(&bin), entry.files[0].sha256.to_string());
        std::fs::create_dir_all(sealed.parent().unwrap()).unwrap();
        let staging = sealed.with_extension(format!("tmp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&staging);
        turbo_bundle::glirel::write_package(
            &bin,
            &std::fs::read(tokenizer.join("config.json")).unwrap(),
            &std::fs::read(tokenizer.join("spm.model")).unwrap(),
            ("jackboyla/glirel-large-v0", &entry.version, "CC-BY-NC-SA-4.0"),
            &staging,
        )
        .unwrap();
        if std::fs::rename(&staging, &sealed).is_err() && sealed.join("glirel.json").exists() {
            std::fs::remove_dir_all(&staging).unwrap();
        }
    }
    (home.dir().to_path_buf(), sealed, user.to_string())
}

#[tokio::test]
#[ignore = "needs the 1.87 GB CC BY-NC-SA-4.0 checkpoint in the local zoo; run with --release --features cuda -- --ignored --nocapture"]
async fn real_glirel_package_cpu_and_cuda_parity_on_real_fixture() {
    let (zoo_home, pkg, user) = ensure_real_sealed_package();
    let catalog = Catalog {
        home: zoo_home,
        index: Arc::new(Index::builtin()),
        transport: Arc::new(turbo_zoo::Offline),
        data: None,
    };
    let server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        Vec::new(),
        MAX,
        Serve { admin: true, catalog: Some(catalog), ..Serve::default() },
    )
    .await
    .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr()))
        .await
        .unwrap()
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);

    let cpu_part = Some(DeviceName { backend: DeviceBackend::Cpu as i32, ordinal: 0 });
    client
        .load_bundle(LoadBundleRequest {
            name: "real-cpu".into(),
            bundle: pkg.to_string_lossy().into_owned(),
            sessions: 1,
            device_name: cpu_part,
            user: user.clone(),
            ..Default::default()
        })
        .await
        .unwrap();

    let req_cuda = std::env::var("TURBO_TEST_REQUIRE_CUDA").is_ok_and(|v| !v.is_empty() && v != "0");
    let req_l0 = std::env::var("TURBO_TEST_REQUIRE_LEVELZERO").is_ok_and(|v| !v.is_empty() && v != "0");
    let mut gpu_targets: Vec<(&str, DeviceBackend, u32, String)> = Vec::new();
    for (name, pb, required) in
        [("cuda", DeviceBackend::Cuda, req_cuda), ("levelzero", DeviceBackend::Levelzero, req_l0)]
    {
        if let Some((_, ord, dev_name)) = device_available(name) {
            gpu_targets.push((name, pb, ord, dev_name));
        } else if required {
            panic!("TURBO_TEST_REQUIRE_{} set but no {name} device listed ({})", name.to_uppercase(), version());
        }
    }
    for (backend_name, pb, ord, dev_name) in &gpu_targets {
        let gpu_part = Some(DeviceName { backend: *pb as i32, ordinal: *ord });
        for (model_name, dev, select) in
            [(format!("real-{backend_name}"), gpu_part, false), (format!("real-select-{backend_name}"), None, true)]
        {
            let cap = client
                .load_bundle(LoadBundleRequest {
                    name: model_name,
                    bundle: pkg.to_string_lossy().into_owned(),
                    sessions: 1,
                    device_name: dev,
                    select_device: select,
                    user: user.clone(),
                    ..Default::default()
                })
                .await
                .unwrap()
                .into_inner()
                .capabilities
                .unwrap();
            let exec = cap.execution.unwrap();
            assert_eq!(exec.backend, *pb as i32);
            assert_eq!(exec.device_name, *dev_name);
        }
    }

    let ref_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../analysis/relation/tests/fixtures/glirel/real.json");
    let reference: Value = serde_json::from_slice(&std::fs::read(ref_path).unwrap()).unwrap();
    let parse_spans = |v: &Value| -> Vec<(usize, usize)> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].as_u64().unwrap() as usize, p[1].as_u64().unwrap() as usize))
            .collect()
    };

    for (c, case) in reference["cases"].as_array().unwrap().iter().enumerate() {
        let text = case["text"].as_str().unwrap();
        let label_strs: Vec<&str> = case["labels"].as_array().unwrap().iter().map(|l| l.as_str().unwrap()).collect();
        let req_labels = || label_strs.iter().map(|name| label(name, "", "")).collect::<Vec<_>>();
        let split_words = words::split(text);
        let tok_ranges: Vec<(u32, u32)> = split_words.iter().map(|w| (w.start as u32, w.end as u32)).collect();
        let ner = parse_spans(&case["ner"]);
        let mentions: Vec<(u32, u32, u32, u32, &str)> = ner
            .iter()
            .map(|&(ws, we)| {
                (split_words[ws].start as u32, split_words[we].end as u32, ws as u32, (we + 1) as u32, "ENT")
            })
            .collect();
        let seeded = graph(text, &[(0, text.len() as u32)], &tok_ranges, &mentions);

        let mut expected: Vec<(usize, usize, String, f32)> = case["relations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let at = |k: &str| {
                    let p = parse_spans(&Value::Array(vec![r[k].clone()]))[0];
                    ner.iter().position(|&e| e == (p.0, p.1 - 1)).unwrap()
                };
                let l_idx = r["label"].as_u64().unwrap() as usize;
                (at("head"), at("tail"), label_strs[l_idx].to_owned(), r["score"].as_f64().unwrap() as f32)
            })
            .collect();
        expected.sort_by(|a, b| (a.0, a.1, &a.2).cmp(&(b.0, b.1, &b.2)));

        let (_, cpu_05) = run_relations(&mut client, "real-cpu", seeded.clone(), req_labels(), 0.5, false).await;
        let (_, cpu_05_rows) = extract_rows(&cpu_05.graph);
        assert_eq!(cpu_05_rows.len(), expected.len(), "case {c} cpu vs python");
        for (got, want) in cpu_05_rows.iter().zip(&expected) {
            assert_eq!((got.0, got.1, &got.2), (want.0, want.1, &want.2), "case {c}");
            assert!((got.3 - want.3).abs() <= 1e-4, "case {c}: {} vs {}", got.3, want.3);
        }

        let (_, cpu_all) = run_relations(&mut client, "real-cpu", seeded.clone(), req_labels(), 0.0, false).await;
        let (_, cpu_all_rows) = extract_rows(&cpu_all.graph);
        for (backend_name, _, _, dev_name) in &gpu_targets {
            for target in [format!("real-{backend_name}"), format!("real-select-{backend_name}")] {
                let (_, gpu_05) = run_relations(&mut client, &target, seeded.clone(), req_labels(), 0.5, false).await;
                let (_, gpu_05_rows) = extract_rows(&gpu_05.graph);
                assert_eq!(gpu_05_rows.len(), expected.len(), "case {c} {target} vs python");

                let (_, gpu_all) = run_relations(&mut client, &target, seeded.clone(), req_labels(), 0.0, false).await;
                let (_, gpu_all_rows) = extract_rows(&gpu_all.graph);
                assert_eq!(gpu_all_rows.len(), cpu_all_rows.len(), "case {c} {target}");
                let mut max_diff = 0.0f32;
                for (cpu_r, gpu_r) in cpu_all_rows.iter().zip(&gpu_all_rows) {
                    assert_eq!((cpu_r.0, cpu_r.1, &cpu_r.2), (gpu_r.0, gpu_r.1, &gpu_r.2));
                    let diff = (cpu_r.3 - gpu_r.3).abs();
                    max_diff = max_diff.max(diff);
                    assert!(diff <= 1e-4, "case {c} {target}: {} vs {} (diff {diff})", gpu_r.3, cpu_r.3);
                }
                eprintln!(
                    "real glirel-large-v0 case {c} ({target} on {dev_name}): all_pairs={} above_0.5={} max_abs_diff={max_diff:.3e}",
                    gpu_all_rows.len(),
                    gpu_05_rows.len()
                );
            }
        }
    }

    server.stop().await;
}
