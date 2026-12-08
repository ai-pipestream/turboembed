use std::time::{Duration, UNIX_EPOCH};

use super::*;

#[test]
fn every_committed_record_parses_under_its_own_name() {
    for (name, r) in embedded() {
        if let Err(e) = r {
            panic!("benchmarks/records/{name}: {e}");
        }
    }
}

#[test]
fn slugs_are_lower_case_letters_digits_and_single_dashes() {
    assert_eq!(slug("all-MiniLM-L6-v2"), "all-minilm-l6-v2");
    assert_eq!(slug("  Intel(R) Xeon(R)  CPU @ 2.10GHz "), "intel-r-xeon-r-cpu-2-10ghz");
    assert_eq!(slug("x86_64"), "x86-64");
}

#[test]
fn the_tolerances_are_the_documented_ones() {
    assert_eq!(tolerance(TURBO_DTYPE_F32), Some(Tolerance { min_cosine: 0.9999, max_abs_diff: Some(1e-4) }));
    assert_eq!(tolerance(TURBO_DTYPE_F16), Some(Tolerance { min_cosine: 0.999, max_abs_diff: None }));
    assert_eq!(tolerance(TURBO_DTYPE_BF16), tolerance(TURBO_DTYPE_F16));
    assert_eq!(tolerance(crate::TURBO_DTYPE_I32), None);
    assert_eq!(dtype_value("DTYPE_I8"), Some(crate::TURBO_DTYPE_I8));
    assert_eq!(tolerance(crate::TURBO_DTYPE_I8), Some(Tolerance { min_cosine: 0.93, max_abs_diff: None }));
}

#[test]
fn an_image_is_pinned_by_digest_under_a_plain_name() {
    let d = "0".repeat(64);
    assert_eq!(pinned(&format!("nvcr.io/nvidia/tensorrt@sha256:{d}")), Some(d.as_str()));
    assert_eq!(pinned(&format!("localhost:5000/tei@sha256:{d}")), Some(d.as_str()));
    for bad in ["-v/:/x", "", "Upper/case", "a b", "a;b", "a@b"] {
        assert_eq!(pinned(&format!("{bad}@sha256:{d}")), None, "{bad:?}");
    }
    assert_eq!(pinned("nvcr.io/nvidia/tensorrt:25.01"), None);
    assert_eq!(pinned(&format!("tei@sha256:{}", "A".repeat(64))), None);
}

#[test]
fn mixed_arl_npu_minilm_records_support_model_and_fastest() {
    fn cell<'a>(precision: u32, os: &'a str, arch: &'a str, graph_format: Option<&'a str>) -> Cell<'a> {
        Cell {
            arch,
            name: "Intel(R) AI Boost",
            cpu: false,
            backend: "npu",
            task: TURBO_TASK_EMBED,
            precision,
            dtype: TURBO_DTYPE_F16,
            version: library_version(),
            os,
            graph_format,
        }
    }
    // Cases 0 through 7, each its own [1, 128] frame, live_tokens 181.
    // conformance.rows is 16: those eight compared alone, then the
    // eight measured rows. is_for matches the windows arl-npu
    // NGRAPH_LITE cell and falls_short is none, so the cell is
    // SUPPORTED. Committed at bc15354, measured at 99c9264.
    let model = "arl-npu.npu.ngraph-lite.embed.model.b1.all-minilm-l6-v2-da08a0f9.99c92648aa9a.json";
    let fastest = "arl-npu.npu.ngraph-lite.embed.fastest.b1.all-minilm-l6-v2-da08a0f9.99c92648aa9a.json";
    let windows = cell(TURBO_PRECISION_MODEL, "windows", "arl-npu", Some("NGRAPH_LITE"));
    let model_rec = embedded().iter().find(|(n, _)| *n == model).unwrap().1.as_ref().unwrap();
    let fastest_rec = embedded().iter().find(|(n, _)| *n == fastest).unwrap().1.as_ref().unwrap();
    assert!(model_rec.is_for(&windows));
    assert!(fastest_rec.is_for(&cell(TURBO_PRECISION_FASTEST, "windows", "arl-npu", Some("NGRAPH_LITE"))));
    assert!(
        !model_rec.is_for(&cell(TURBO_PRECISION_MODEL, "windows", "arl-npu", None)),
        "an npu cell with no graph format matches no record"
    );
    assert!(
        !fastest_rec.is_for(&cell(TURBO_PRECISION_FASTEST, "windows", "arl-npu", None)),
        "an npu cell with no graph format matches no record"
    );
    assert_eq!(model_rec.rows.cases, [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(fastest_rec.rows.cases, model_rec.rows.cases);
    assert_eq!(model_rec.rows.live_tokens, 181);
    assert_eq!((model_rec.rows.batch, model_rec.rows.seq, model_rec.conformance.rows), (1, 128, 16));
    assert_eq!(model_rec.timing.computed_tokens, Some(1024));
    assert_eq!(model_rec.device.driver_version, "0.15.21738");
    assert_eq!(fastest_rec.device.driver_version, "0.15.21738");
    assert_eq!(model_rec.library.version, "0.1.0");
    assert!(model_rec.library.commit.starts_with("99c92648aa9a"));
    assert_eq!(model_rec.falls_short(&windows), None);
    assert_eq!(model_rec.timing.p50_ms, 30.2244);
    assert_eq!(model_rec.speed_ratio, Some(1.0001455989410986));
    let model_ov = model_rec.references.iter().find(|r| r.name == "openvino").unwrap();
    assert_eq!(model_ov.measured.as_ref().unwrap().p50_ms, 30.22);
    assert_eq!(fastest_rec.timing.p50_ms, 29.9935);
    assert_eq!(fastest_rec.speed_ratio, Some(0.9911929940515533));
    let fastest_ov = fastest_rec.references.iter().find(|r| r.name == "openvino").unwrap();
    assert_eq!(fastest_ov.measured.as_ref().unwrap().p50_ms, 30.259999999999998);
    let minilm = "sentence-transformers/all-MiniLM-L6-v2";
    for (label, name, precision, rec) in
        [("model", model, TURBO_PRECISION_MODEL, model_rec), ("fastest", fastest, TURBO_PRECISION_FASTEST, fastest_rec)]
    {
        let c = cell(precision, "windows", "arl-npu", Some("NGRAPH_LITE"));
        match decide_embedded_for(&c, Some(minilm)) {
            Verdict::Supported { benchmark, cosine_floor, speed_ratio } => {
                assert_eq!(benchmark, name, "{label}");
                assert_eq!(cosine_floor, rec.conformance.min_cosine, "{label}");
                assert_eq!(speed_ratio, rec.speed_ratio.unwrap(), "{label}");
            }
            Verdict::Not(why) => panic!("{label} not supported: {why}"),
        }
    }
    // The cell is the device, not the model: the newest arl-npu mixed
    // record of the precision backs it, whichever model it measured.
    for (label, precision) in [("model", TURBO_PRECISION_MODEL), ("fastest", TURBO_PRECISION_FASTEST)] {
        match decide_embedded(&cell(precision, "windows", "arl-npu", Some("NGRAPH_LITE"))) {
            Verdict::Supported { benchmark, cosine_floor, speed_ratio } => {
                assert!(
                    benchmark.starts_with(&format!("arl-npu.npu.ngraph-lite.embed.{label}.")),
                    "{label}: {benchmark}"
                );
                let backing = embedded().iter().find(|(n, _)| *n == benchmark).unwrap().1.as_ref().unwrap();
                assert_eq!(backing.rows.kind, ROWS_MIXED, "{label}");
                assert_eq!(cosine_floor, backing.conformance.min_cosine, "{label}");
                assert_eq!(speed_ratio, backing.speed_ratio.unwrap(), "{label}");
            }
            Verdict::Not(why) => panic!("{label} not supported: {why}"),
        }
    }
    for (label, c) in [
        ("linux", cell(TURBO_PRECISION_MODEL, "linux", "arl-npu", Some("NGRAPH_LITE"))),
        ("native linux", cell(TURBO_PRECISION_MODEL, "linux", "arl-npu", Some("NATIVE"))),
        ("native mtl", cell(TURBO_PRECISION_FASTEST, "windows", "mtl-npu", Some("NATIVE"))),
        ("native exact", cell(TURBO_PRECISION_EXACT, "windows", "arl-npu", Some("NATIVE"))),
        ("mtl", cell(TURBO_PRECISION_MODEL, "windows", "mtl-npu", Some("NGRAPH_LITE"))),
        ("exact", cell(TURBO_PRECISION_EXACT, "windows", "arl-npu", Some("NGRAPH_LITE"))),
    ] {
        match decide_embedded(&c) {
            Verdict::Not(why) => assert_eq!(why, NO_RECORD, "{label}"),
            Verdict::Supported { benchmark, .. } => panic!("{label} supported by {benchmark}"),
        }
    }
}

#[test]
fn mixed_arl_npu_native_minilm_records_support_model_and_fastest() {
    // The NATIVE graph from the driver's exported blob, measured at
    // db0514120b6a: cases 0 through 7, each its own [1, 128] frame,
    // OpenVINO benchmark_app on the same frames. They are the only
    // NATIVE records, so they back the windows arl-npu NATIVE cells.
    let cell = |precision| Cell {
        arch: "arl-npu",
        name: "Intel(R) AI Boost",
        cpu: false,
        backend: "npu",
        task: TURBO_TASK_EMBED,
        precision,
        dtype: TURBO_DTYPE_F16,
        version: library_version(),
        os: "windows",
        graph_format: Some("NATIVE"),
    };
    let minilm = "sentence-transformers/all-MiniLM-L6-v2";
    for (label, precision, p50, ratio) in [
        ("model", TURBO_PRECISION_MODEL, 30.0209, 0.9980352393617021),
        ("fastest", TURBO_PRECISION_FASTEST, 29.9576, 0.9952691029900333),
    ] {
        let name = format!("arl-npu.npu.native.embed.{label}.b1.all-minilm-l6-v2-da08a0f9.db0514120b6a.json");
        let rec = embedded().iter().find(|(n, _)| *n == name).unwrap().1.as_ref().unwrap();
        let c = cell(precision);
        assert!(rec.is_for(&c), "{label}");
        assert!(!rec.is_for(&Cell { graph_format: Some("NGRAPH_LITE"), ..cell(precision) }), "{label}");
        assert_eq!(rec.falls_short(&c), None, "{label}");
        assert_eq!(rec.rows.cases, [0, 1, 2, 3, 4, 5, 6, 7], "{label}");
        assert_eq!((rec.rows.batch, rec.rows.seq, rec.rows.live_tokens), (1, 128, 181), "{label}");
        assert_eq!(rec.conformance.min_cosine, 0.999996097954919, "{label}");
        assert_eq!(rec.device.driver_version, "0.15.21738", "{label}");
        assert_eq!(rec.timing.p50_ms, p50, "{label}");
        assert_eq!(rec.speed_ratio, Some(ratio), "{label}");
        assert!(rec.references.iter().any(|r| r.name == "openvino" && r.measured.is_some()), "{label}");
        for verdict in [decide_embedded(&c), decide_embedded_for(&c, Some(minilm))] {
            match verdict {
                Verdict::Supported { benchmark, cosine_floor, speed_ratio } => {
                    assert_eq!(benchmark, name, "{label}");
                    assert_eq!(cosine_floor, rec.conformance.min_cosine, "{label}");
                    assert_eq!(speed_ratio, ratio, "{label}");
                }
                Verdict::Not(why) => panic!("{label} not supported: {why}"),
            }
        }
    }
}

#[test]
fn mixed_arl_npu_bge_records_support_model_and_fastest() {
    fn cell(precision: u32) -> Cell<'static> {
        Cell {
            arch: "arl-npu",
            name: "Intel(R) AI Boost",
            cpu: false,
            backend: "npu",
            task: TURBO_TASK_EMBED,
            precision,
            dtype: TURBO_DTYPE_F16,
            version: library_version(),
            os: "windows",
            graph_format: Some("NGRAPH_LITE"),
        }
    }
    let cases = [
        (
            "BAAI/bge-small-en-v1.5",
            "arl-npu.npu.ngraph-lite.embed.model.b1.bge-small-en-v1-5-d44a36cd.ab1d3d9984b3.json",
            "arl-npu.npu.ngraph-lite.embed.fastest.b1.bge-small-en-v1-5-d44a36cd.ab1d3d9984b3.json",
            "arl-npu.npu.ngraph-lite.embed.model-dense.b1.bge-small-en-v1-5-d44a36cd.ab1d3d9984b3.json",
            "arl-npu.npu.ngraph-lite.embed.fastest-dense.b1.bge-small-en-v1-5-d44a36cd.ab1d3d9984b3.json",
        ),
        (
            "BAAI/bge-base-en-v1.5",
            "arl-npu.npu.ngraph-lite.embed.model.b1.bge-base-en-v1-5-5e903b01.e56bb0bfad5f.json",
            "arl-npu.npu.ngraph-lite.embed.fastest.b1.bge-base-en-v1-5-5e903b01.e56bb0bfad5f.json",
            "arl-npu.npu.ngraph-lite.embed.model-dense.b1.bge-base-en-v1-5-5e903b01.e56bb0bfad5f.json",
            "arl-npu.npu.ngraph-lite.embed.fastest-dense.b1.bge-base-en-v1-5-5e903b01.e56bb0bfad5f.json",
        ),
        (
            "BAAI/bge-large-en-v1.5",
            "arl-npu.npu.ngraph-lite.embed.model.b1.bge-large-en-v1-5-7ff68f5c.de964e7a6bcf.json",
            "arl-npu.npu.ngraph-lite.embed.fastest.b1.bge-large-en-v1-5-7ff68f5c.de964e7a6bcf.json",
            "arl-npu.npu.ngraph-lite.embed.model-dense.b1.bge-large-en-v1-5-7ff68f5c.de964e7a6bcf.json",
            "arl-npu.npu.ngraph-lite.embed.fastest-dense.b1.bge-large-en-v1-5-7ff68f5c.de964e7a6bcf.json",
        ),
    ];
    for (model_id, model, fastest, model_dense, fastest_dense) in cases {
        let model_rec = embedded().iter().find(|(n, _)| *n == model).unwrap().1.as_ref().unwrap();
        let fastest_rec = embedded().iter().find(|(n, _)| *n == fastest).unwrap().1.as_ref().unwrap();
        let model_dense_rec = embedded().iter().find(|(n, _)| *n == model_dense).unwrap().1.as_ref().unwrap();
        let fastest_dense_rec = embedded().iter().find(|(n, _)| *n == fastest_dense).unwrap().1.as_ref().unwrap();
        assert_eq!(model_rec.bundle.model_id, model_id);
        assert_eq!(model_rec.rows.kind, ROWS_MIXED);
        assert_eq!(fastest_rec.rows.kind, ROWS_MIXED);
        assert_eq!(model_dense_rec.rows.kind, ROWS_DENSE);
        assert_eq!(fastest_dense_rec.rows.kind, ROWS_DENSE);
        let windows_model = cell(TURBO_PRECISION_MODEL);
        let windows_fastest = cell(TURBO_PRECISION_FASTEST);
        assert!(model_rec.is_for(&windows_model));
        assert!(fastest_rec.is_for(&windows_fastest));
        assert!(!model_dense_rec.is_for(&windows_model));
        assert!(!fastest_dense_rec.is_for(&windows_fastest));
        assert_eq!(model_rec.falls_short(&windows_model), None);
        assert_eq!(fastest_rec.falls_short(&windows_fastest), None);
        assert_eq!(model_rec.rows.cases, [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(model_rec.rows.live_tokens, 181);
        assert_eq!(model_rec.timing.computed_tokens, Some(1024));
        for (name, precision, rec) in
            [(model, TURBO_PRECISION_MODEL, model_rec), (fastest, TURBO_PRECISION_FASTEST, fastest_rec)]
        {
            match decide_embedded_for(&cell(precision), Some(model_id)) {
                Verdict::Supported { benchmark, cosine_floor, speed_ratio } => {
                    assert_eq!(benchmark, name, "{model_id}");
                    assert_eq!(cosine_floor, rec.conformance.min_cosine, "{model_id}");
                    assert_eq!(speed_ratio, rec.speed_ratio.unwrap(), "{model_id}");
                }
                Verdict::Not(why) => panic!("{model_id} {name} not supported: {why}"),
            }
        }
    }
}

#[test]
fn a_batch_1_cycle_covers_the_set_only_when_every_frame_was_compared() {
    let model = "arl-npu.npu.ngraph-lite.embed.model.b1.all-minilm-l6-v2-da08a0f9.99c92648aa9a.json";
    let cell = Cell {
        arch: "arl-npu",
        name: "Intel(R) AI Boost",
        cpu: false,
        backend: "npu",
        task: TURBO_TASK_EMBED,
        precision: TURBO_PRECISION_MODEL,
        dtype: TURBO_DTYPE_F16,
        version: library_version(),
        os: "windows",
        graph_format: Some("NGRAPH_LITE"),
    };
    let full = embedded().iter().find(|(n, _)| *n == model).unwrap().1.as_ref().unwrap().clone();
    // The committed file is this record: eight fitting cases, each
    // its own [1, 128] frame, plus those eight compared alone.
    assert_eq!(full.falls_short(&cell), None);
    // Naming the cases without comparing them does not cover the set.
    let mut covered = full.clone();
    covered.conformance.rows = 9;
    assert_eq!(covered.falls_short(&cell).as_deref(), Some("rows cover 8 of 1 reference cases that fit seq"));
    // Eight frames of case 0 are still one case.
    covered.rows.cases = vec![0; 8];
    covered.conformance.rows = 16;
    assert_eq!(covered.falls_short(&cell).as_deref(), Some("rows cover 1 of 8 reference cases that fit seq"));
    // A wider batch is unchanged: distinct cases equal conformance
    // rows minus the batch, and cases.len() is that batch.
    let mut wide = full;
    wide.rows.batch = 32;
    wide.rows.cases = (0..9).cycle().take(32).collect();
    wide.conformance.rows = 41;
    wide.timing.computed_tokens = Some(u64::from(wide.rows.batch) * u64::from(wide.rows.seq));
    wide.check().unwrap();
    assert_eq!(wide.falls_short(&cell), None);
    wide.rows.cases = vec![0; 32];
    assert_eq!(wide.falls_short(&cell).as_deref(), Some("rows cover 1 of 9 reference cases that fit seq"));
}

#[test]
fn a_kernel_time_goes_with_a_measurement_and_has_ordered_figures() {
    let mut r = embedded()
        .iter()
        .filter_map(|(_, r)| r.as_ref().ok().cloned())
        .find(|r| r.references.iter().any(|x| x.name == "text-embeddings-inference" && x.measured.is_some()))
        .expect("a committed record with TEI measured");
    let at = r.references.iter().position(|x| x.name == "text-embeddings-inference").unwrap();
    let good = KernelTime {
        profiler: "nsys".into(),
        requests: 3,
        p50_ms: 1.5,
        p99_ms: 2.0,
        copy_p50_ms: 0.0,
        kernels_p50: 40,
    };
    r.references[at].kernel_time = Some(good.clone());
    assert_eq!(r.check(), Ok(()));
    let bad = [
        KernelTime { p99_ms: 1.0, ..good.clone() },
        KernelTime { p50_ms: 0.0, ..good.clone() },
        KernelTime { requests: 0, ..good.clone() },
        KernelTime { kernels_p50: 0, ..good.clone() },
        KernelTime { copy_p50_ms: -1.0, ..good.clone() },
        KernelTime { profiler: String::new(), ..good.clone() },
    ];
    for k in bad {
        r.references[at].kernel_time = Some(k.clone());
        assert!(r.check().is_err(), "{k:?}");
    }
    r.references[at].kernel_time = Some(good);
    r.references[at].measured = None;
    r.references[at].not_run = Some("not run".into());
    assert!(r.check().unwrap_err().contains("kernel_time goes with a measurement"));
}

#[test]
fn a_device_clock_round_trips_and_a_record_without_one_still_parses() {
    let (name, Ok(r)) = embedded().iter().find(|(n, _)| n.starts_with("b70.levelzero.")).unwrap() else {
        panic!("no b70 record parses");
    };
    assert_eq!(r.device.clock, None, "{name}");
    let json = serde_json::to_string(r).unwrap();
    assert!(!json.contains("\"clock\""), "a record without a clock writes none");
    let mut clocked = r.clone();
    let before = ClockReading { min_mhz: 2200, max_mhz: 2200, act_mhz: 2200 };
    clocked.device.clock = Some(GpuClock { before, after: ClockReading { act_mhz: 2150, ..before } });
    let json = serde_json::to_string(&clocked).unwrap();
    assert_eq!(serde_json::from_str::<Record>(&json).unwrap(), clocked);
    let extra = json.replace("\"act_mhz\":2150", "\"act_mhz\":2150,\"gt\":0");
    assert!(serde_json::from_str::<Record>(&extra).is_err(), "an unknown clock field is refused");
}

#[test]
fn rerank_evidence_is_for_the_measured_bundle_and_numerics() {
    let cell = Cell {
        arch: "rtx4080super",
        name: "NVIDIA GeForce RTX 4080 SUPER",
        cpu: false,
        backend: "cuda",
        task: crate::TURBO_TASK_RERANK,
        precision: TURBO_PRECISION_EXACT,
        dtype: TURBO_DTYPE_F32,
        version: library_version(),
        os: "linux",
        graph_format: None,
    };
    let model = Some("cross-encoder/ms-marco-MiniLM-L6-v2");
    assert_eq!(
        decide_embedded_for(&cell, model),
        Verdict::Supported {
            benchmark: "rtx4080super.cuda.rerank.exact.ms-marco-minilm-l6-v2-bb57a12c.66bbe5e2ff6e.json".into(),
            cosine_floor: 0.0,
            speed_ratio: 237.93700900000002 / 802.4356580000001
        }
    );
    assert_eq!(decide_embedded_for(&cell, Some("unmeasured-model")), Verdict::Not(NO_RECORD.into()));
    for mismatch in [
        Cell { dtype: TURBO_DTYPE_F16, ..cell },
        Cell { version: "other", ..cell },
        Cell { os: "windows", ..cell },
        Cell { backend: "levelzero", ..cell },
        Cell { cpu: true, ..cell },
    ] {
        assert!(matches!(decide_embedded_for(&mismatch, model), Verdict::Not(_)), "{mismatch:?}");
    }
}

#[test]
fn utc_gives_the_civil_time_of_known_epochs() {
    for (secs, want) in [
        (0, "1970-01-01T00:00:00Z"),
        (951_782_399, "2000-02-28T23:59:59Z"),
        (951_782_400, "2000-02-29T00:00:00Z"),
        (1_790_294_400, "2026-09-25T00:00:00Z"),
        (1_790_294_723, "2026-09-25T00:05:23Z"),
        (4_107_542_400, "2100-03-01T00:00:00Z"),
    ] {
        assert_eq!(utc(UNIX_EPOCH + Duration::from_secs(secs)), want, "{secs}");
    }
}

#[test]
fn utc_by_hand() {
    assert_eq!(utc(UNIX_EPOCH), "1970-01-01T00:00:00Z");
    // 2000-03-01 is day 11017; plus 1h 2m 3s.
    assert_eq!(utc(UNIX_EPOCH + Duration::from_secs(11017 * 86400 + 3723)), "2000-03-01T01:02:03Z");
}

/// Every device kind has a name `Record::check` takes for
/// `device.kind`, and a number that is no kind has one it refuses.
#[test]
fn a_device_kind_has_the_name_a_record_may_hold() {
    use crate::{TURBO_DEVICE_CPU, TURBO_DEVICE_GPU, TURBO_DEVICE_IGPU, TURBO_DEVICE_NPU};
    let names = [TURBO_DEVICE_CPU, TURBO_DEVICE_GPU, TURBO_DEVICE_IGPU, TURBO_DEVICE_NPU].map(kind_name);
    assert_eq!(names, ["DEVICE_CPU", "DEVICE_GPU", "DEVICE_IGPU", "DEVICE_NPU"]);
    let committed = embedded().iter().find_map(|(_, r)| r.as_ref().ok()).expect("a committed record");
    let with_kind = |name: &str| {
        let mut r = committed.clone();
        r.device.kind = name.into();
        r.check()
    };
    for name in names {
        if let Err(e) = with_kind(name) {
            assert!(!e.contains("device.kind"), "{name}: {e}");
        }
    }
    for kind in [0, 5, u32::MAX] {
        assert_eq!(kind_name(kind), "");
        assert!(with_kind(kind_name(kind)).unwrap_err().contains("device.kind"), "{kind}");
    }
}

#[test]
fn each_hailo10h_scheduler_setting_selects_only_records_of_its_mode() {
    use std::ffi::OsStr;
    let committed = |prefix: &str| {
        embedded().iter().find_map(|(n, r)| n.starts_with(prefix).then(|| r.as_ref().unwrap())).expect(prefix)
    };
    let verified = committed("hailo10h.hailo.verified-burst-32.embed.model.");
    let with_mode = |mode: Option<&str>| {
        let mut r = verified.clone();
        r.library.settings = mode.map(|m| format!("TURBO_HAILO_EXECUTION_MODE={m}")).into_iter().collect();
        r
    };
    let modes = [None, Some("verified-burst-32"), Some("verified-burst-1"), Some("verified-direct")];
    let cell = Cell {
        arch: "hailo10h",
        name: &verified.device.name,
        cpu: false,
        backend: "hailo",
        task: TURBO_TASK_EMBED,
        precision: TURBO_PRECISION_MODEL,
        dtype: crate::TURBO_DTYPE_I8,
        version: library_version(),
        os: "linux",
        graph_format: None,
    };
    // Each TURBO_HAILO10H_SCHEDULER_BURST value and the mode it selects.
    // Every other value fails context creation and matches no record.
    for (burst, selects) in [
        (None, Some("verified-burst-32")),
        (Some("32"), Some("verified-burst-32")),
        (Some("1"), Some("verified-burst-1")),
        (Some("direct"), Some("verified-direct")),
        (Some(""), None),
        (Some("0"), None),
        (Some("2"), None),
        (Some("032"), None),
        (Some("32 "), None),
        (Some("Direct"), None),
        (Some("verified-burst-32"), None),
    ] {
        let burst = burst.map(OsStr::new);
        for mode in modes {
            let matched = decisions::matches_scheduler(&with_mode(mode), burst);
            assert_eq!(matched, mode.is_some() && mode == selects, "scheduler {burst:?}, record mode {mode:?}");
        }
        // Only burst-32 records are committed, so any other setting leaves
        // the 10H cell without a record.
        let verdict = decisions::decide_embedded_under(&cell, None, burst);
        if selects == Some("verified-burst-32") {
            let Verdict::Supported { benchmark, .. } = &verdict else { panic!("{burst:?}: {verdict:?}") };
            assert!(benchmark.starts_with("hailo10h.hailo.verified-burst-32.embed.model."), "{burst:?}: {benchmark}");
        } else {
            assert_eq!(verdict, Verdict::Not(NO_RECORD.into()), "scheduler {burst:?}");
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        for mode in modes {
            assert!(!decisions::matches_scheduler(&with_mode(mode), Some(OsStr::from_bytes(b"3\xff"))), "{mode:?}");
        }
    }
    // Hailo-8 ignores the setting, so its records match every value.
    let hailo8 = committed("hailo8.hailo.embed.model.");
    let hailo8_cell = Cell { arch: "hailo8", name: &hailo8.device.name, ..cell };
    for burst in [None, Some("32"), Some("1"), Some("direct"), Some(""), Some("bad")].map(|b| b.map(OsStr::new)) {
        assert!(decisions::matches_scheduler(hailo8, burst), "{burst:?}");
        let verdict = decisions::decide_embedded_under(&hailo8_cell, None, burst);
        assert!(
            matches!(&verdict, Verdict::Supported { benchmark, .. } if benchmark.starts_with("hailo8.")),
            "{verdict:?}"
        );
    }
}
