//! `turbo-bench serving` against a real server: the measurement on the
//! small bundle's CPU sessions, and the command's refusals.
#![cfg(feature = "serving")]

mod common;

use std::process::Command;
use std::time::Duration;

use turbo_bench::serving::{Plan, measure, texts};
use turbo_kserve::config::BatchingConfig;

fn plan(clients: &[u32]) -> Plan {
    Plan {
        bundle: common::tiny_bundle(),
        device: "cpu".into(),
        sessions: 1,
        max_batch: 8,
        clients: clients.to_vec(),
        warm: Duration::from_millis(100),
        window: Duration::from_millis(600),
        rounds: 1,
        batching: BatchingConfig { max_queue_delay_us: 2000, max_queued_rows: 1024, ..BatchingConfig::default() },
    }
}

#[test]
fn both_sides_are_measured_and_only_the_batched_one_shares_passes() {
    let (lines, workload) = texts(&common::workspace()).unwrap();
    assert_eq!(workload.texts as usize, lines.len());
    assert_eq!((workload.rows_per_call, workload.priority.as_str()), (1, "bulk"));
    assert!(lines.iter().all(|l| !l.trim().is_empty()));

    let m = measure(&plan(&[1, 6]), lines).unwrap();
    assert_eq!(m.device.kind, "DEVICE_CPU");
    assert_eq!(m.max_batch, 8);
    let sides: Vec<(u32, bool)> = m.runs.iter().map(|r| (r.clients, r.batching)).collect();
    assert_eq!(sides, [(1, false), (1, true), (6, false), (6, true)]);
    for r in &m.runs {
        let who = format!("{} clients, batching {}", r.clients, r.batching);
        assert!(r.calls > 0 && r.failed == 0, "{who}: {} calls, {} failed", r.calls, r.failed);
        assert_eq!(r.calls_per_second, r.calls as f64 / r.seconds, "{who}");
        assert!(r.forward_passes > 0 && r.rows >= r.forward_passes, "{who}");
        assert_eq!(r.rows_per_pass, r.rows as f64 / r.forward_passes as f64, "{who}");
        assert!(r.latency_ms.p50 > 0.0 && r.latency_ms.p50 <= r.latency_ms.p99, "{who}");
    }
    // One row a pass without batching, however many clients wait; with
    // it, six closed loops on one session share passes.
    assert_eq!(m.runs[2].rows, m.runs[2].forward_passes, "the unbatched side ran a call a pass");
    assert!(m.runs[3].rows_per_pass > 1.5, "the batched side ran {} rows a pass", m.runs[3].rows_per_pass);
}

#[test]
fn a_plan_that_times_nothing_is_refused_before_a_server_starts() {
    let lines = vec!["a text".to_owned()];
    for (edit, says) in [
        ((|p: &mut Plan| p.rounds = 0) as fn(&mut Plan), "--rounds 0"),
        (|p| p.clients = vec![8, 1], "ascending"),
        (|p| p.clients = vec![0], "above 0"),
        (|p| p.batching.max_queue_delay_us = 0, "--max-queue-delay-us"),
    ] {
        let mut p = plan(&[1]);
        edit(&mut p);
        let e = measure(&p, lines.clone()).err().expect(says);
        assert!(e.contains(says), "{e}");
    }
}

#[test]
fn the_command_refuses_what_it_cannot_record() {
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_turbo-bench")).arg("serving").args(args).output().unwrap();
        assert!(!out.status.success(), "{args:?} succeeded");
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    if env!("TURBO_BENCH_CARGO_OPT_LEVEL") == "0" {
        assert!(run(&["--rounds", "1"]).contains("opt-level=0"));
        return;
    }
    assert!(run(&["--rounds", "0"]).contains("--rounds 0: nothing would be timed"));
    assert!(run(&["--batch", "8"]).contains("--batch: not an option"));
    assert!(run(&["--clients", "1,x"]).contains("--clients x"));
    assert!(run(&["--preferred-batch-sizes", "0"]).contains("a preferred batch size is at least 1"));
    assert!(run(&[]).contains("--bundle is required"));
}
