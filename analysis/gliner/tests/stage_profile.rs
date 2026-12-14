//! Per-stage timing profile of a converted GLiNER package on the device
//! `TURBO_TEST_DEVICE` names (`cuda`, `levelzero`, `metal`, `cpu`), across the
//! `real_checkpoint_timing` shapes (64, 128 and 384 words at 4 and 32 labels).

use std::path::PathBuf;

use turbo_analysis_embed::{Device, EncoderOptions, Precision};
use turbo_gliner::{Decode, ExtractionSchema, Model, StageProfile, package::Manifest};

const LABELS: [&str; 32] = [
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
const TEXT: [&str; 8] = ["the", "cat", "sat", "on", "a", "mat", "and", "slept"];

fn env_path(name: &str) -> PathBuf {
    turbo_pins::require(PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("{name} names the directory"))))
}

fn required() -> Option<&'static str> {
    turbo_pins::device_required(&["cuda", "levelzero", "metal"])
}

fn options() -> EncoderOptions {
    let device = match std::env::var("TURBO_TEST_DEVICE").as_deref() {
        Err(_) | Ok("cpu") => Device::Cpu,
        Ok(d) => Device::Backend(d.to_owned()),
    };
    let precision = match std::env::var("TURBO_TEST_PRECISION").as_deref() {
        Err(_) | Ok("model") => Precision::Model,
        Ok("exact") => Precision::Exact,
        Ok(p) => panic!("TURBO_TEST_PRECISION={p}: model or exact"),
    };
    EncoderOptions { device, precision, ..EncoderOptions::default() }
}

fn load_device_model() -> Model {
    let package = env_path("GLINER_PACKAGE");
    let o = options();
    if let Some(b) = required() {
        assert!(!matches!(o.device, Device::Cpu), "{b} is required but TURBO_TEST_DEVICE names no device");
    }
    let model = match std::env::var_os("GLINER_ENCODER_BUNDLE") {
        Some(_) => Manifest::open_on(&package, &env_path("GLINER_ENCODER_BUNDLE"), &o).unwrap(),
        None => Manifest::open_package_on(&package, &o).unwrap(),
    };
    if let Some(b) = required() {
        assert_eq!(model.execution().unwrap().backend, b, "the session runs on the backend required");
    }
    model
}

fn stats(mut ms: Vec<f64>) -> String {
    ms.sort_by(f64::total_cmp);
    let n = ms.len();
    let at = |q: f64| ms[((q * (n - 1) as f64).round() as usize).min(n - 1)];
    format!("min {:.3} p50 {:.3} mean {:.3} p99 {:.3}", ms[0], at(0.5), ms.iter().sum::<f64>() / n as f64, at(0.99))
}

#[test]
#[ignore = "needs GLINER_PACKAGE (and optional GLINER_ENCODER_BUNDLE); see docs/gliner.md"]
fn real_checkpoint_stage_profile() {
    let model = load_device_model();
    let exec = model.execution().unwrap().clone();
    let reps: usize = std::env::var("GLINER_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(50);
    println!("gliner stage profile on {} {} ({}), reps={reps}", exec.backend, exec.device, exec.precision);
    for n in [64, 128, 384] {
        for labels in [4, 32] {
            let schema =
                ExtractionSchema::new(LABELS[..labels].iter().map(|s| s.to_string()).collect(), 0.5, Decode::Flat)
                    .unwrap();
            let text: Vec<&str> = (0..n).map(|i| TEXT[i % TEXT.len()]).collect();
            let packed = model.pack(&text, &schema).unwrap();
            let mut runs: Vec<StageProfile> = Vec::with_capacity(reps);
            for r in 0..=reps {
                let (decoded, prof) = model.profile_packed(&packed, &schema).unwrap();
                std::hint::black_box(decoded);
                if r > 0 {
                    runs.push(prof);
                }
            }
            let ids = packed.ids.len();
            println!("--- gliner words={n} labels={labels} ids={ids} ---");
            for (name, pick) in [
                ("encoder_d2h", (|p: &StageProfile| p.encoder_d2h_ms) as fn(&StageProfile) -> f64),
                ("projection", |p| p.projection_ms),
                ("bilstm", |p| p.bilstm_ms),
                ("boundary_mlp", |p| p.boundary_mlp_ms),
                ("span_rep", |p| p.span_rep_ms),
                ("span_score", |p| p.span_score_ms),
                ("device_heads", |p| p.device_heads_ms),
                ("decode", |p| p.decode_ms),
                ("total", |p| p.total_ms),
            ] {
                let vals: Vec<f64> = runs.iter().map(pick).collect();
                if vals.iter().any(|&v| v > 0.0) || matches!(name, "encoder_d2h" | "decode" | "total") {
                    println!("  {name:<14} {}", stats(vals));
                }
            }
        }
    }
}
