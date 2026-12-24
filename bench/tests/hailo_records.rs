//! Validation of records measured on physical Hailo-8 and Hailo-10H boards.
//! Negative cases mutate those receipts; no device or timing is mocked.
use turbo::manifest::GraphInput;
use turbo::record::{self, Cell, Record, Verdict};
use turbo::{TURBO_DTYPE_I8, TURBO_PRECISION_EXACT, TURBO_PRECISION_FASTEST, TURBO_PRECISION_MODEL, TURBO_TASK_EMBED};

fn hailo_records() -> Vec<(&'static str, &'static Record)> {
    record::embedded()
        .iter()
        .filter_map(|(name, parsed)| {
            let r = parsed.as_ref().expect("committed record must parse");
            (r.device.backend == "hailo").then_some((*name, r))
        })
        .collect()
}

fn cell(r: &Record) -> Cell<'_> {
    Cell {
        arch: &r.machine.arch,
        name: &r.device.name,
        cpu: false,
        backend: "hailo",
        task: TURBO_TASK_EMBED,
        precision: match r.precision.as_str() {
            "PRECISION_MODEL" => TURBO_PRECISION_MODEL,
            "PRECISION_FASTEST" => TURBO_PRECISION_FASTEST,
            other => panic!("unmeasured precision: {other}"),
        },
        dtype: TURBO_DTYPE_I8,
        version: record::library_version(),
        os: "linux",
        graph_format: None,
    }
}

#[test]
fn historical_10h_records_parse_but_only_the_hailo8_records_still_back_support() {
    let records = hailo_records();
    for arch in ["hailo8", "hailo10h"] {
        for precision in ["PRECISION_MODEL", "PRECISION_FASTEST"] {
            let &(name, r) = records
                .iter()
                .find(|(_, r)| r.machine.arch == arch && r.precision == precision && r.library.settings.is_empty())
                .expect("both actual boards and both supported precisions must have records");
            let c = cell(r);
            assert!(r.is_for(&c));
            assert_eq!(r.falls_short(&c).is_none(), arch == "hailo8");
            assert_eq!(matches!(record::decide([(name, r)], &c), Verdict::Supported { .. }), arch == "hailo8");
            assert_eq!((r.rows.batch, r.rows.seq), (32, 128));
            assert_eq!(r.timing.computed_tokens, Some(4096));
            assert_eq!(r.references[0].name, "hailort");
            assert_eq!(r.references[0].measured.as_ref().unwrap().computed_tokens, Some(4096));
            assert!(r.references[0].procedure.contains("not request latency tails"));
            assert!(!r.is_for(&Cell { precision: TURBO_PRECISION_EXACT, ..c }));
            assert!(!r.is_for(&Cell { arch: "hailo8l", ..c }));
        }
    }
}

#[test]
fn verified_records_back_only_the_measured_scheduler_and_model() {
    let records = hailo_records();
    let burst = std::env::var_os("TURBO_HAILO10H_SCHEDULER_BURST");
    for arch in ["hailo8", "hailo10h"] {
        for precision in ["PRECISION_MODEL", "PRECISION_FASTEST"] {
            let &(name, r) = records
                .iter()
                .find(|(_, r)| {
                    r.machine.arch == arch
                        && r.precision == precision
                        && (arch == "hailo8" || r.library.settings == ["TURBO_HAILO_EXECUTION_MODE=verified-burst-32"])
                })
                .expect("missing hardware record");
            let c = cell(r);
            assert_eq!(r.falls_short(&c), None);
            let expected = if arch == "hailo8" || burst.is_none() || burst.as_deref() == Some("32".as_ref()) {
                record::decide([(name, r)], &c)
            } else {
                Verdict::Not(record::NO_RECORD.into())
            };
            assert_eq!(record::decide_embedded(&c), expected);
            assert_eq!(record::decide_embedded_for(&c, Some(&r.bundle.model_id)), expected);
            assert!(matches!(record::decide_embedded_for(&c, Some("unmeasured")), Verdict::Not(_)));
            assert_eq!((r.rows.batch, r.rows.seq, r.timing.computed_tokens), (32, 128, Some(4096)));
        }
    }
}

#[test]
fn i8_floor_is_inclusive_and_failed_or_unmeasured_records_do_not_back_support() {
    let records = hailo_records();
    assert!(!records.is_empty());
    for (_, measured) in
        records.into_iter().filter(|(_, r)| r.machine.arch == "hailo8" || !r.library.settings.is_empty())
    {
        let c = cell(measured);
        let mut r = measured.clone();
        r.conformance.min_cosine = 0.93;
        assert_eq!(r.falls_short(&c), None);
        r.conformance.min_cosine = 0.92999;
        assert!(r.falls_short(&c).unwrap().contains("under 0.93"));
        r = measured.clone();
        for count in [r.rows.live_tokens, 8192] {
            r.timing.computed_tokens = Some(count);
            assert!(r.check().unwrap_err().contains("logical padded position count (4096)"));
        }
        r = measured.clone();
        r.references.clear();
        r.speed_ratio = None;
        r.speed_reference = None;
        assert_eq!(r.falls_short(&c).as_deref(), Some("no reference program measured"));
        r = measured.clone();
        let first = r.rows.cases[0];
        r.rows.cases.fill(first);
        assert!(r.falls_short(&c).unwrap().contains("reference cases"));
    }
}

#[test]
fn hailo_report_labels_the_logical_padded_count() {
    let records = hailo_records();
    let (_, record) = records.iter().find(|(_, record)| record.machine.arch == "hailo10h").unwrap();
    let report = turbo_bench::report(record);
    assert!(report.lines().next().unwrap().contains("4096 logical padded positions"), "{report}");
}

#[test]
fn recorded_mode_comes_from_the_session_and_distinguishes_modes_in_filenames() {
    let records = hailo_records();
    let (_, historical) = records.iter().find(|(_, r)| r.machine.arch == "hailo10h").unwrap();
    let mut r = (*historical).clone();
    for mode in ["verified-burst-32", "verified-burst-1", "verified-direct"] {
        let mut session: turbo::turbo_session_info = unsafe { std::mem::zeroed() };
        for (dest, source) in session.choices.iter_mut().zip(mode.bytes()) {
            *dest = source as _;
        }
        r.library.settings = turbo_bench::measure::library_settings("hailo", &session, GraphInput::TokenIds);
        assert_eq!(r.library.settings, [format!("TURBO_HAILO_EXECUTION_MODE={mode}")]);
        assert!(r.check().is_ok());
        let name = record::file_name(&r).unwrap();
        assert!(name.contains(&format!(".{mode}.")));
        let parsed = Record::parse(&name, &serde_json::to_vec(&r).unwrap()).unwrap();
        assert_eq!(parsed.library.settings, r.library.settings);
    }
    r.library.settings = vec!["TURBO_HAILO_EXECUTION_MODE=unverified".into()];
    assert!(r.check().is_err());
    r.library.settings = vec!["TURBO_HAILO_EXECUTION_MODE=verified-direct".into()];
    r.machine.arch = "hailo8".into();
    assert!(r.check().is_err());
    // A Hailo-8 session leaves choices empty, so the bench records no mode.
    let session: turbo::turbo_session_info = unsafe { std::mem::zeroed() };
    assert_eq!(turbo_bench::measure::library_settings("hailo", &session, GraphInput::TokenIds), Vec::<String>::new());
}

#[test]
fn verified_fastest_filenames_fit_the_c_abi_for_dense_and_long_model_names() {
    let (original, r) = hailo_records()
        .into_iter()
        .find(|(_, r)| {
            r.machine.arch == "hailo10h" && r.precision == "PRECISION_FASTEST" && !r.library.settings.is_empty()
        })
        .unwrap();
    assert_eq!(record::file_name(r).unwrap(), original);
    let mut r = r.clone();
    for model in [r.bundle.model_id.clone(), "test/a-very-long-mini-language-model-for-embedding".into()] {
        r.bundle.model_id = model;
        for kind in [record::ROWS_DENSE, record::ROWS_MIXED] {
            r.rows.kind = kind.into();
            let name = record::file_name(&r).unwrap();
            assert!(name.len() <= record::NAME_MAX);
            assert!(name.contains(".verified-burst-32.embed.fastest"));
            assert_eq!(name.contains("fastest-dense."), kind == record::ROWS_DENSE);
            assert!(name.ends_with(&format!("-{}.{}.json", &r.bundle.manifest_sha256[..8], &r.library.commit[..12])));
        }
    }
}

#[test]
fn embedding_records_with_different_batches_coexist() {
    let (_, batch_32) = hailo_records()
        .into_iter()
        .find(|(_, r)| r.machine.arch == "hailo10h" && !r.library.settings.is_empty())
        .unwrap();
    let mut batch_1 = batch_32.clone();
    batch_1.rows.batch = 1;
    let dir = std::env::temp_dir().join(format!("turbo-bench-record-batches-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let first = turbo_bench::write(batch_32, &dir).unwrap();
    let second = turbo_bench::write(&batch_1, &dir);
    let result = second.map(|second| {
        assert_ne!(first, second);
        for (path, batch) in [(first, 32), (second, 1)] {
            let bytes = std::fs::read(&path).unwrap();
            let record = Record::parse(path.file_name().unwrap().to_str().unwrap(), &bytes).unwrap();
            assert_eq!(record.rows.batch, batch);
        }
    });
    std::fs::remove_dir_all(&dir).unwrap();
    result.unwrap();

    batch_1.bundle.model_id = "test/a-very-long-mini-language-model-for-embedding".into();
    batch_1.rows.kind = record::ROWS_DENSE.into();
    let name = record::file_name(&batch_1).unwrap();
    assert!(name.len() <= record::NAME_MAX && name.contains("-dense.b1."));

    // Without a mode, the batch component alone must shorten the model.
    batch_1.library.settings.clear();
    batch_1.precision = "PRECISION_FASTEST".into();
    let name = record::file_name(&batch_1).unwrap();
    assert!(name.len() <= record::NAME_MAX && name.contains(".hailo.embed.fastest-dense.b1."), "{name}");
}

/// The records test reads the scheduler from its environment. Run it once
/// for each setting, so a default run covers them all.
#[test]
fn every_scheduler_setting_reaches_the_capability_decision() {
    let test = "verified_records_back_only_the_measured_scheduler_and_model";
    for burst in [None, Some("32"), Some("1"), Some("direct"), Some(""), Some("invalid")] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", test, "--test-threads=1"]);
        match burst {
            Some(value) => child.env("TURBO_HAILO10H_SCHEDULER_BURST", value),
            None => child.env_remove("TURBO_HAILO10H_SCHEDULER_BURST"),
        };
        let o = child.output().unwrap();
        let out = String::from_utf8_lossy(&o.stdout);
        assert!(o.status.success() && out.contains("1 passed"), "scheduler {burst:?}: {out}");
    }
}

#[test]
fn the_check_tool_reads_i8_and_refuses_10h_records_without_a_mode() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../benchmarks/records");
    for (name, r) in hailo_records() {
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_turbo-bench"))
            .args(["check", dir.join(name).to_str().unwrap()])
            .output()
            .unwrap();
        assert!(o.status.success(), "{name}: {}", String::from_utf8_lossy(&o.stderr));
        let want = if r.machine.arch == "hailo10h" && r.library.settings.is_empty() {
            format!("{name}: does not back SUPPORTED: record predates Hailo-10H frame verification\n")
        } else {
            format!("{name}: backs SUPPORTED, speed_ratio {:?}\n", r.speed_ratio)
        };
        assert_eq!(String::from_utf8_lossy(&o.stdout), want);
    }
}
