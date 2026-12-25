use super::*;

fn run(clients: u32, batching: bool, calls: u64, passes: u64) -> Run {
    Run {
        clients,
        batching,
        calls,
        failed: 0,
        seconds: 10.0,
        calls_per_second: calls as f64 / 10.0,
        latency_ms: Latency { mean: 1.5, p50: 1.25, p99: 4.0 },
        forward_passes: passes,
        rows: calls,
        rows_per_pass: calls as f64 / passes as f64,
    }
}

fn sample() -> ServingRecord {
    ServingRecord {
        record_version: SERVING_RECORD_VERSION,
        recorded_at: "2026-12-08T00:00:00Z".into(),
        machine: Machine { arch: "x86_64-avx512".into(), host_cpu: "A CPU".into(), os: "linux".into() },
        device: Device {
            backend: "cuda".into(),
            kind: "DEVICE_GPU".into(),
            name: "A GPU".into(),
            vendor: "".into(),
            driver_version: "".into(),
            runtime_version: "".into(),
            memory_total: 0,
            clock: None,
        },
        library: Library {
            version: "0.1.0".into(),
            build: "0.1.0 cpu cuda".into(),
            commit: "0123456789abcdef0123456789abcdef01234567".into(),
            pushed_to: vec!["origin/main".into()],
            settings: Vec::new(),
        },
        cargo_build: CargoBuild { profile: "release".into(), opt_level: "3".into(), debug_assertions: false },
        procedure: "one server in the tool's process".into(),
        command: "turbo-bench serving --bundle <bundle> --device cuda".into(),
        mode: "batching".into(),
        bundle: BundleId {
            model_id: "sentence-transformers/all-MiniLM-L6-v2".into(),
            revision: "1".into(),
            manifest_sha256: "0f17adc4".repeat(8),
            artifact_sha256: "cd".repeat(32),
            tokenizer_sha256: "ef".repeat(32),
        },
        precision: "PRECISION_MODEL".into(),
        sessions: 1,
        max_batch: 64,
        batching: Batching { max_queue_delay_us: 2000, preferred_batch_sizes: Vec::new(), max_queued_rows: 1024 },
        workload: Workload {
            source: "analysis/goldens/data/inputs/{num} lines in name order".into(),
            texts: 256,
            bytes: 9000,
            sha256: "ab".repeat(32),
            rows_per_call: 1,
            priority: "bulk".into(),
        },
        rounds: 3,
        runs: vec![
            run(1, false, 5000, 5000),
            run(1, true, 4000, 4000),
            run(8, false, 6000, 6000),
            run(8, true, 20000, 2600),
            run(64, false, 6100, 6100),
            run(64, true, 80000, 1300),
        ],
    }
}

fn refused(edit: impl FnOnce(&mut ServingRecord), says: &str) {
    let mut r = sample();
    edit(&mut r);
    let e = check(&r).expect_err(says);
    assert!(e.contains(says), "{e}");
}

#[test]
fn a_whole_record_passes_and_is_named_for_its_contents() {
    let r = sample();
    assert_eq!(check(&r), Ok(()));
    assert_eq!(file_name(&r), "x86-64-avx512.cuda.serving.batching.all-minilm-l6-v2-0f17adc4.0123456789ab.json");
    let mut cpu = sample();
    (cpu.device.backend, cpu.device.kind) = ("cpu".into(), "DEVICE_CPU".into());
    let name = file_name(&cpu);
    assert!(name.starts_with("x86-64-avx512-") && name.contains(".cpu.serving.batching."), "{name}");
    let mut npu = sample();
    npu.device.backend = "npu".into();
    npu.library.settings = vec!["TURBO_NPU_GRAPH_INPUT=INPUT_EMBEDDINGS".into()];
    let name = file_name(&npu);
    assert!(name.contains(".npu-embeddings.serving.batching."), "{name}");
    let json = String::from_utf8(crate::record_bytes(&r).unwrap()).unwrap();
    assert_eq!(serde_json::from_str::<ServingRecord>(&json).unwrap(), r);
}

#[test]
fn a_record_no_measurement_gives_is_refused() {
    refused(|r| r.library.pushed_to.clear(), "pushed_to is empty");
    refused(|r| r.library.commit.truncate(12), "not 40 hex");
    refused(|r| r.cargo_build.opt_level = "0".into(), "opt-level");
    refused(|r| r.mode = "throughput".into(), "is not batching");
    refused(|r| r.batching.max_queue_delay_us = 0, "would not batch");
    refused(|r| r.max_batch = 1, "nothing to batch");
    refused(|r| r.runs[3].calls_per_second += 1.0, "calls_per_second is not calls over seconds");
    refused(|r| r.runs[3].rows_per_pass = 9.0, "rows_per_pass is not rows over forward_passes");
    refused(|r| r.runs[2].failed = 3, "3 calls failed");
    refused(|r| r.runs[5].latency_ms.p50 = 9.0, "ordered");
    refused(|r| r.runs[4].forward_passes = 0, "no calls");
    refused(|r| r.procedure = "ran from /home/someone/turboembed".into(), "host path");
}

#[test]
fn every_client_count_is_measured_once_on_both_sides() {
    refused(|r| r.runs.truncate(5), "one side only");
    refused(|r| r.runs.swap(2, 3), "unbatched then batched");
    refused(|r| r.runs[1].clients = 8, "each count once");
    refused(
        |r| {
            let again = r.runs[..2].to_vec();
            r.runs.extend(again);
        },
        "ascending",
    );
}

#[test]
fn passes_and_rows_use_the_same_batch_histogram_at_each_boundary() {
    // A plain call completes between rendering device time and batch size
    // in the first scrape. No call completes between them in the second.
    let before = r#"turbo_kserve_model_device_seconds_count{model="plain"} 9
turbo_kserve_batch_size_sum{model="batched"} 24
turbo_kserve_batch_size_count{model="batched"} 4
turbo_kserve_batch_size_sum{model="plain"} 10
turbo_kserve_batch_size_count{model="plain"} 10"#;
    let after = r#"turbo_kserve_model_device_seconds_count{model="plain"} 13
turbo_kserve_batch_size_sum{model="plain"} 13
turbo_kserve_batch_size_count{model="plain"} 13"#;
    let start = counters(before, "plain").unwrap();
    let end = counters(after, "plain").unwrap();
    assert_eq!((end.0 - start.0, end.1 - start.1), (3, 3));
    assert_eq!(counters(before, "batched").unwrap(), (4, 24));
}

#[test]
fn a_loaded_model_needs_both_batch_samples_even_before_its_first_call() {
    let count = r#"turbo_kserve_batch_size_count{model="plain"} 0"#;
    let sum = r#"turbo_kserve_batch_size_sum{model="plain"} 0"#;
    assert_eq!(counters(&format!("{sum}\n{count}"), "plain").unwrap(), (0, 0));
    assert!(counters(sum, "plain").unwrap_err().contains("batch_size_count"));
    assert!(counters(count, "plain").unwrap_err().contains("batch_size_sum"));
    let invalid = format!("{count}\nturbo_kserve_batch_size_sum{{model=\"plain\"}} NaN");
    assert!(counters(&invalid, "plain").unwrap_err().contains("NaN"));
}
