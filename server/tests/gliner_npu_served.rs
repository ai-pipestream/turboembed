//! GLiNER entities and GLiNER2 relations served with the encoder on an Intel
//! NPU (#2922): what Capabilities says of the package, the rows beside the
//! CPU's, and the time and the rate of calls on both. GLINER_PACKAGE and GLINER2_PACKAGE
//! name packages `turbo-bundle npu-encoder` wrote for the NPU of this host
//! (docs/gliner.md). Ignored: they need the NPU and the checkpoints.
//!
//! ```sh
//! GLINER_PACKAGE=<package> GLINER2_PACKAGE=<package> TURBO_TEST_DEVICE=npu \
//!     cargo test --release -p turbo-kserve --features npu --test gliner_npu_served -- \
//!     --ignored --nocapture --test-threads 1
//! ```

#![cfg(feature = "full")]

mod common;
mod gliner_compiled;
#[allow(dead_code)]
#[path = "glirel_progressive/support.rs"]
mod support;

use std::path::{Path, PathBuf};
use std::time::Instant;

use common::{Analysis, cpu_name, serve};
use gliner_compiled::{Row, TEXT, entities, load};
use support::{extract_rows, gliner2_cases, label, run_relations};
use turbo_kserve::api::TURBO_E_CAPACITY;
use turbo_kserve::proto::result::*;

/// The largest difference of a probability from the CPU's, and how near the
/// threshold one may be found on one side only: what a logit within 4e-2,
/// the bound of analysis/gliner/tests/real_device.rs, can move it.
const NEAR: f64 = 1e-2;
const THRESHOLD: f64 = 0.5;

/// Calls timed on each device after one that is not. A device's calls run in
/// one block: calls that take turns with the other's are slower than either
/// is served.
const REPS: usize = 50;
/// The most calls in flight when the rate is measured, each with a session.
const IN_FLIGHT: usize = 4;

fn package(variable: &str) -> PathBuf {
    let named = std::env::var("TURBO_TEST_DEVICE").unwrap_or_default();
    turbo_pins::check_test_device(Some(&named), Some("npu")).unwrap();
    let package = std::env::var(variable).unwrap_or_else(|_| panic!("{variable} names a package with an NPU encoder"));
    turbo_pins::require(PathBuf::from(package))
}

/// `package` loaded as `npu`, checked to run its IR there at the IR's frame:
/// that frame.
async fn load_on_the_npu(client: &mut Analysis, package: &Path) -> u32 {
    let npu = DeviceName { backend: DeviceBackend::Npu as i32, ordinal: 0 };
    let at = Instant::now();
    let on = load(client, package, "npu", Some(npu), 0, IN_FLIGHT as u32).await;
    let run = on.execution.expect("the placement");
    println!("{:?} on {} at {} tokens, loaded in {:.1?}", on.model, run.device_name, on.context_limit, at.elapsed());
    assert_eq!((run.backend(), run.compute_dtype()), (DeviceBackend::Npu, Dtype::F16));
    let bundle = turbo::bundle::Bundle::open(&package.join("encoder-bundle")).unwrap();
    let mut irs = bundle.manifest.artifacts.iter().filter(|a| a.backends.iter().any(|b| b == "npu"));
    assert!(irs.any(|a| a.fixed_seq == on.context_limit), "the frame of the package's IR");
    // The recurrent layers and the heads have no IR.
    let parts = run.parts.expect("the placement of each part");
    assert_eq!((parts.encoder, parts.recurrent, parts.heads), (Some(npu), cpu_name(), cpu_name()));
    on.context_limit
}

/// Every row on both sides, its probability within NEAR, but for one whose
/// probability is within NEAR of the threshold: the largest difference.
fn alike<K: PartialEq + std::fmt::Debug>(cpu: &[(K, f64)], npu: &[(K, f64)]) -> f64 {
    let mut worst = 0f64;
    for (side, rows, other) in [("cpu", cpu, npu), ("npu", npu, cpu)] {
        for (key, p) in rows {
            match other.iter().find(|x| x.0 == *key) {
                Some((_, q)) => worst = worst.max((p - q).abs()),
                None => assert!((p - THRESHOLD).abs() < NEAR, "only on the {side}: {key:?} at {p:.4}"),
            }
        }
    }
    assert!(worst < NEAR, "largest difference of a probability {worst:e}");
    worst
}

fn keyed(rows: Vec<Row>) -> Vec<((u32, String, String), f64)> {
    rows.into_iter().map(|(at, words, label, p)| ((at, words, label), p)).collect()
}

fn stats(mut ms: Vec<f64>) -> String {
    ms.sort_by(f64::total_cmp);
    let at = |q: f64| ms[(q * (ms.len() - 1) as f64).round() as usize];
    format!("p50 {:.1} ms, p99 {:.1} ms", at(0.5), at(0.99))
}

/// Documents a second from `model` with `calls` of them in flight.
async fn rate(client: &Analysis, model: &'static str, text: &str, calls: usize) -> f64 {
    let at = Instant::now();
    let one = |_| {
        let (mut client, text) = (client.clone(), text.to_owned());
        tokio::spawn(async move {
            for _ in 0..REPS {
                entities(&mut client, model, &text, false).await.unwrap();
            }
        })
    };
    for call in (0..calls).map(one).collect::<Vec<_>>() {
        call.await.unwrap();
    }
    (calls * REPS) as f64 / at.elapsed().as_secs_f64()
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs an Intel NPU and GLINER_PACKAGE; see docs/gliner.md"]
async fn entities_are_served_on_the_npu() {
    let package = package("GLINER_PACKAGE");
    let (server, mut client) = serve().await;
    let frame = load_on_the_npu(&mut client, &package).await;

    // One sentence of several frames is refused, unless the call lets
    // windows split it.
    let sentence = TEXT.split(". ").next().unwrap();
    let one = vec![sentence; 1 + frame as usize / sentence.split(' ').count()].join(", ") + ".";
    let refused = entities(&mut client, "npu", &one, false).await.expect_err("a sentence over the frame");
    assert_eq!(refused.failure.as_ref().unwrap().turbo_code, TURBO_E_CAPACITY, "{refused:?}");

    // The same windows on the CPU, for the rows.
    load(&mut client, &package, "same-windows", cpu_name(), frame, 1).await;
    let long = [TEXT; 5].join(" ");
    for (what, text, split) in [("one window", TEXT, false), ("sentences", &long, false), ("one sentence", &one, true)]
    {
        let want = keyed(entities(&mut client, "same-windows", text, split).await.unwrap());
        let got = keyed(entities(&mut client, "npu", text, split).await.unwrap());
        assert!(want.len() >= 10, "{what}: {} entities to compare", want.len());
        let worst = alike(&want, &got);
        println!("{what}: {} entities, largest difference of a probability {worst:.1e}", want.len());
    }

    // The CPU as it is served when nothing is asked of it, for the time.
    load(&mut client, &package, "cpu", cpu_name(), 0, IN_FLIGHT as u32).await;
    for (what, text) in
        [("one short sentence", "The cat sat on a mat and slept."), ("one window", TEXT), ("sentences", &long)]
    {
        for model in ["cpu", "npu"] {
            let mut ms = Vec::new();
            for rep in 0..=REPS {
                let at = Instant::now();
                entities(&mut client, model, text, false).await.unwrap();
                if rep > 0 {
                    ms.push(at.elapsed().as_secs_f64() * 1e3);
                }
            }
            let mut rates = String::new();
            for calls in [1, 2, IN_FLIGHT] {
                rates += &format!(", {calls} in flight {:.1}/s", rate(&client, model, text, calls).await);
            }
            println!("timing turbo:gliner, {what}, {model}: {}{rates}", stats(ms));
        }
    }
    server.stop().await;
}

#[tokio::test]
#[ignore = "needs an Intel NPU and GLINER2_PACKAGE; see docs/gliner2-relations.md"]
async fn relations_are_served_on_the_npu() {
    let package = package("GLINER2_PACKAGE");
    let (server, mut client) = serve().await;
    load_on_the_npu(&mut client, &package).await;
    load(&mut client, &package, "cpu", cpu_name(), 0, IN_FLIGHT as u32).await;

    let (mut found, mut worst, mut ms) = (0, 0f64, [Vec::new(), Vec::new()]);
    for (case, (_, labels, seeded)) in gliner2_cases().into_iter().enumerate() {
        let labels: Vec<_> = labels.iter().map(|l| label(l, "", "")).collect();
        let mut rows = Vec::new();
        for (model, ms) in ["cpu", "npu"].into_iter().zip(&mut ms) {
            for rep in 0..=REPS {
                let at = Instant::now();
                let (failed, done) =
                    run_relations(&mut client, model, seeded.clone(), labels.clone(), THRESHOLD as f32, false).await;
                assert!(failed.is_empty(), "case {case} on {model}: {failed:?}");
                if rep > 0 {
                    ms.push(at.elapsed().as_secs_f64() * 1e3);
                    continue;
                }
                let of_model = extract_rows(&done.graph).1;
                rows.push(of_model.into_iter().map(|(s, o, l, p)| ((s, o, l), f64::from(p))).collect::<Vec<_>>());
            }
        }
        assert!(!rows[0].is_empty(), "case {case}: no relation to compare");
        worst = worst.max(alike(&rows[0], &rows[1]));
        found += rows[0].len();
    }
    println!("{found} relations, largest difference of a probability {worst:.1e}");
    let [cpu, npu] = ms.map(stats);
    println!("timing turbo:zero-shot-relations: cpu {cpu}; npu {npu}");
    server.stop().await;
}
