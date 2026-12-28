use super::*;

fn run(streams: u32, sessions: u32, documents: u64) -> Run {
    Run {
        streams,
        sessions,
        documents,
        failed: 0,
        seconds: 30.0,
        documents_per_second: documents as f64 / 30.0,
        latency_ms: Latency { mean: 150.0, p50: 140.0, p99: 400.0 },
    }
}

fn sample() -> SessionsRecord {
    SessionsRecord {
        record_version: SESSIONS_RECORD_VERSION,
        recorded_at: "2026-12-09T00:00:00Z".into(),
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
        command: "turbo-bench sessions --package <package> --device cuda".into(),
        mode: MODE.into(),
        package: Package {
            model_id: "urchade/gliner_small-v2.1".into(),
            revision: "1".into(),
            package_sha256: "4e091416".repeat(8),
            served_sha256: "f2".repeat(32),
            encoder: BundleId {
                model_id: "urchade/gliner_small-v2.1".into(),
                revision: "1".into(),
                manifest_sha256: "ab".repeat(32),
                artifact_sha256: "cd".repeat(32),
                tokenizer_sha256: "ef".repeat(32),
            },
        },
        precision: "PRECISION_MODEL".into(),
        max_batch: 4,
        max_seq: 512,
        steps: vec!["turbo:gliner".into()],
        labels: vec!["person".into()],
        workload: Workload {
            source: "a text under the repository".into(),
            documents: 20,
            bytes: 130_000,
            sha256: "ab".repeat(32),
        },
        host: Host { logical_cpus: 32, load_before: Some([0.5, 0.4, 0.3]), load_after: Some([4.5, 2.0, 1.0]) },
        rounds: 3,
        sides: vec![
            Side {
                sessions: 1,
                device_memory_used_before_load: Some(1 << 30),
                device_memory_used_loaded: Some(3 << 29),
            },
            Side {
                sessions: 4,
                device_memory_used_before_load: Some(1 << 30),
                device_memory_used_loaded: Some(2 << 30),
            },
        ],
        runs: vec![run(1, 1, 200), run(1, 4, 198), run(2, 1, 205), run(2, 4, 380), run(4, 1, 204), run(4, 4, 600)],
    }
}

fn refused(edit: impl FnOnce(&mut SessionsRecord), says: &str) {
    let mut r = sample();
    edit(&mut r);
    let e = check(&r).expect_err(says);
    assert!(e.contains(says), "{e}");
}

#[test]
fn a_whole_record_passes_and_is_named_for_its_contents() {
    let r = sample();
    assert_eq!(check(&r), Ok(()));
    assert_eq!(
        file_name(&r),
        "x86-64-avx512.cuda.sessions.gliner-sessions.b4.gliner-small-v2-1-4e091416.0123456789ab.json"
    );
    let mut cpu = sample();
    (cpu.device.backend, cpu.device.kind) = ("cpu".into(), "DEVICE_CPU".into());
    let name = file_name(&cpu);
    assert!(name.starts_with("x86-64-avx512-") && name.contains(".cpu.sessions.gliner-sessions.b4."), "{name}");
    let mut npu = sample();
    npu.device.backend = "npu".into();
    npu.library.settings = vec!["TURBO_NPU_GRAPH_INPUT=INPUT_EMBEDDINGS".into()];
    let name = file_name(&npu);
    assert!(name.contains(".npu-embeddings.sessions.gliner-sessions.b4."), "{name}");
    let json = String::from_utf8(crate::record_bytes(&r).unwrap()).unwrap();
    assert_eq!(serde_json::from_str::<SessionsRecord>(&json).unwrap(), r);
}

#[test]
fn a_record_without_the_readings_a_host_cannot_give_still_passes() {
    let mut r = sample();
    (r.host.load_before, r.host.load_after) = (None, None);
    for side in &mut r.sides {
        (side.device_memory_used_before_load, side.device_memory_used_loaded) = (None, None);
    }
    assert_eq!(check(&r), Ok(()));
}

#[test]
fn a_record_no_measurement_gives_is_refused() {
    refused(|r| r.library.pushed_to.clear(), "pushed_to is empty");
    refused(|r| r.library.commit.truncate(12), "not 40 hex");
    refused(|r| r.cargo_build.opt_level = "0".into(), "opt-level");
    refused(|r| r.mode = "batching".into(), "is not gliner-sessions");
    refused(|r| r.package.package_sha256.truncate(8), "SHA-256 hex");
    refused(|r| r.package.served_sha256.clear(), "SHA-256 hex");
    refused(|r| r.workload.documents = 0, "sends nothing");
    refused(|r| r.labels.clear(), "no labels");
    refused(|r| r.max_seq = 0, "takes nothing");
    refused(|r| r.host.logical_cpus = 0, "logical_cpus");
    refused(|r| r.host.load_after = Some([f64::NAN, 0.0, 0.0]), "load average");
    refused(|r| r.sides[1].device_memory_used_loaded = Some(0), "memory reading of 0");
    refused(|r| r.runs[3].documents_per_second += 1.0, "documents_per_second is not documents over seconds");
    refused(|r| r.runs[2].failed = 3, "3 calls failed");
    refused(|r| r.runs[5].latency_ms.p50 = 900.0, "ordered");
    refused(|r| r.runs[4].documents = 0, "no document completed");
    refused(|r| r.procedure = "ran from /home/someone/turboembed".into(), "host path");
}

#[test]
fn every_stream_count_is_measured_once_on_every_side() {
    refused(|r| r.sides.truncate(1), "two or more session counts");
    refused(|r| r.sides.swap(0, 1), "ascending");
    refused(|r| r.runs.truncate(5), "not measured on every side");
    refused(|r| r.runs.swap(2, 3), "one run a side in order");
    refused(|r| r.runs[1].streams = 2, "each count once");
    refused(
        |r| {
            let again = r.runs[..2].to_vec();
            r.runs.extend(again);
        },
        "ascending",
    );
}
