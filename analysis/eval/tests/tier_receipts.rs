//! The 20-run throughput receipts for our own EWT tiers
//! (`records/peer-analysis-1521/throughput/`, #1606): each adds up over
//! its runs as `throughput_receipt.py` computes them, times the command
//! that wrote the committed record, and the README states it as held.
use std::path::PathBuf;

use serde_json::Value;

/// Receipt, the record its command writes, and how the README writes
/// its seconds: as milliseconds or seconds, with how many decimals for
/// the times and for sentences per second.
struct Receipt {
    file: &'static str,
    record: &'static str,
    unit: (&'static str, f64, usize),
    rate_digits: usize,
}

const RECEIPTS: [Receipt; 2] = [
    Receipt {
        file: "throughput/turbo-tokenize-en-ewt.json",
        record: "turbo-tokenize-en-ewt-test.json",
        unit: ("ms", 1000.0, 1),
        rate_digits: 0,
    },
    Receipt {
        file: "throughput/turbo-sat-en-ewt.json",
        record: "turbo-sat-en-ewt-test.json",
        unit: ("s", 1.0, 2),
        rate_digits: 2,
    },
];

fn read(name: &str) -> Value {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("records/peer-analysis-1521");
    let text = std::fs::read_to_string(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    serde_json::from_str(&text).unwrap()
}

fn seconds(receipt: &Value) -> Vec<f64> {
    receipt["runs"].as_array().unwrap().iter().map(|r| r["seconds"].as_f64().unwrap()).collect()
}

/// Every one-minute load the receipt took, before and after each run.
fn loads(receipt: &Value) -> Vec<f64> {
    let runs = receipt["runs"].as_array().unwrap();
    runs.iter().flat_map(|r| [r["load1_before"].as_f64().unwrap(), r["load1_after"].as_f64().unwrap()]).collect()
}

/// Nearest rank, as `throughput_receipt.py` takes its percentiles.
fn percentile(sorted: &[f64], q: f64) -> f64 {
    let rank = ((q / 100.0 * sorted.len() as f64).ceil() as usize).max(1);
    sorted[rank - 1]
}

#[test]
fn each_receipt_adds_up_over_its_runs_and_times_the_recorded_command() {
    for r in RECEIPTS {
        let (receipt, record) = (read(r.file), read(r.record));
        assert_eq!(receipt["schema"], "turboembed.throughput-receipt.v1", "{}", r.file);
        assert_eq!(receipt["working_tree"]["dirty"], false, "{}", r.file);
        assert_eq!(receipt["sentences_per_run"], record["sentences"], "{}", r.file);
        let mut sorted = seconds(&receipt);
        assert_eq!(sorted.len(), 20, "{}", r.file);
        let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
        sorted.sort_by(f64::total_cmp);
        let s = &receipt["seconds"];
        let stat = |k: &str| s[k].as_f64().unwrap();
        assert_eq!((stat("min"), stat("max")), (sorted[0], sorted[19]), "{}", r.file);
        assert_eq!((stat("p50"), stat("p99")), (percentile(&sorted, 50.0), percentile(&sorted, 99.0)), "{}", r.file);
        assert!((stat("mean") - mean).abs() < 1e-12, "{}: mean", r.file);
        let rate = receipt["sentences_per_second_at_p50"].as_f64().unwrap();
        assert!((rate - record["sentences"].as_f64().unwrap() / stat("p50")).abs() < 1e-6, "{}: rate", r.file);
        let command = receipt["command"][2].as_str().unwrap();
        let gold = format!(
            "--gold <gold-dir>/{} --sha256 {}",
            record["gold_file"].as_str().unwrap(),
            record["gold_sha256"].as_str().unwrap()
        );
        assert!(command.contains(&gold), "{}: the command does not read the record's gold", r.file);
        for system in record["systems"].as_array().unwrap() {
            let name = system["system"].as_str().unwrap();
            let tier = format!("--tokenize {}", name.trim_start_matches("turbo-"));
            assert!(command.contains(&format!("--system {name}")) || command.contains(&tier), "{}: {name}", r.file);
        }
    }
}

#[test]
fn the_readme_states_each_receipt_as_held() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("records/peer-analysis-1521");
    let text = std::fs::read_to_string(dir.join("README.md")).unwrap();
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    for r in RECEIPTS {
        let receipt = read(r.file);
        let head = format!("- `{}`", r.file);
        let bullet = text.split_once(&head).unwrap_or_else(|| panic!("README has no bullet for {}", r.file)).1;
        // Up to the next bullet, or the paragraph after the last one.
        let bullet = bullet.split_once(" - `").map_or(bullet, |b| b.0);
        let bullet = bullet.split_once("Receipts for the other").map_or(bullet, |b| b.0);
        let s = &receipt["seconds"];
        let (unit, scale, digits) = r.unit;
        let t = |k: &str| format!("{:.*} {unit}", digits, s[k].as_f64().unwrap() * scale);
        assert_eq!(s["p99"], s["max"], "{}: the README writes p99 and max as one figure", r.file);
        let rate =
            format!("{:.*} sentences/s", r.rate_digits, receipt["sentences_per_second_at_p50"].as_f64().unwrap());
        let figures =
            format!("min {}, mean {}, p50 {} ({rate}), p99 and max {}", t("min"), t("mean"), t("p50"), t("max"));
        assert!(bullet.contains(&figures), "{}: README lacks `{figures}`", r.file);
        let loads = loads(&receipt);
        let peak = loads.iter().copied().fold(f64::MIN, f64::max);
        let stated = if loads.iter().all(|&l| l == loads[0]) {
            format!("at host load {:.2} for every run", loads[0])
        } else {
            format!("beginning at host load {:.2} and peaking at {:.2}", loads[0], peak)
        };
        assert!(bullet.contains(&stated), "{}: README lacks `{stated}`", r.file);
    }
}
