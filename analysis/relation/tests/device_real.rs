//! GLiNER2 relations and GLiREL on the real checkpoints with the encoder on
//! a device, against the CPU encoder of the same core bundle (#920): the
//! texts and labels of tests/fixtures/*/real.json, DEVICE_REPS times over:
//! every instance count and extracted relation equal, every logit within
//! `real_bound` of the CPU's, and every decision the CPU's margin holds (each
//! query's best span, each label's best pair) the same, those picking at
//! least two choices; then a release timing interleaved against the CPU
//! path. The device is the one device_support names.
//!
//! The CPU side is the encoder as production loads it, the DeBERTa package
//! `turbo-bundle deberta-convert` writes; the device side is the encoder's
//! FAMILY_DEBERTA_V2 core bundle bound to that package. The environment
//! names them: GLINER2_PACKAGE, GLINER2_BUNDLE and GLINER2_CHECKPOINT (the
//! checkpoint's directory, as `Gliner2Relations::load` reads it), and
//! GLIREL_PACKAGE (the package `turbo-bundle glirel-convert` writes, whose
//! encoder/ is the DeBERTa package), GLIREL_BUNDLE and GLIREL_SPM. DEVICE_REPS passes of each text
//! are timed, default 20. Run with
//! `cargo test --release -p turbo-relation --test device_real -- --ignored --nocapture`.

mod device_support;

use std::path::PathBuf;
use std::time::Instant;

use device_support::*;
use serde_json::Value;
use turbo_relation::encoder::{DebertaEncoder, EncoderStates};
use turbo_relation::gliner2::heads::sigmoid;
use turbo_relation::{gliner2, glirel};

fn row_metrics(cpu_enc: &DebertaEncoder, dev_enc: &DebertaEncoder, ids: &[u32]) -> (f32, f64) {
    let at: Vec<usize> = (0..ids.len()).collect();
    let (mut a, mut b) = (Vec::new(), Vec::new());
    cpu_enc.states(ids, &at, &mut a).unwrap();
    dev_enc.states(ids, &at, &mut b).unwrap();
    let width = cpu_enc.config().hidden;
    let mut max_diff = 0.0_f32;
    let mut min_cos = 1.0_f64;
    for (x, y) in a.chunks(width).zip(b.chunks(width)) {
        let (mut dot, mut nx, mut ny) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&u, &v) in x.iter().zip(y) {
            max_diff = max_diff.max((u - v).abs());
            dot += f64::from(u) * f64::from(v);
            nx += f64::from(u) * f64::from(u);
            ny += f64::from(v) * f64::from(v);
        }
        if nx > 0.0 && ny > 0.0 {
            min_cos = min_cos.min(dot / (nx.sqrt() * ny.sqrt()));
        }
    }
    (max_diff, min_cos)
}

fn raw_and_prob_diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    a.iter().zip(b).fold((0.0_f32, 0.0_f32), |(dl, dp), (&x, &y)| {
        if x == y { (dl, dp) } else { (dl.max((x - y).abs()), dp.max((sigmoid(x) - sigmoid(y)).abs())) }
    })
}

fn env(name: &str) -> PathBuf {
    turbo_pins::require(std::env::var_os(name).map(PathBuf::from).unwrap_or_else(|| panic!("set {name}")))
}

fn cases(name: &str) -> Vec<Value> {
    let path = format!("{}/tests/fixtures/{name}/real.json", env!("CARGO_MANIFEST_DIR"));
    let v: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    v["cases"].as_array().unwrap().clone()
}

fn strs(v: &Value) -> Vec<&str> {
    v.as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect()
}

fn reps() -> usize {
    std::env::var("DEVICE_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(20)
}

/// Each case's pass on both, interleaved, `reps` times: their times.
fn timed(reps: usize, cases: usize, mut cpu: impl FnMut(usize), mut device: impl FnMut(usize)) -> [Vec<f64>; 2] {
    let mut t = [Vec::new(), Vec::new()];
    for _ in 0..reps {
        for c in 0..cases {
            let s = Instant::now();
            cpu(c);
            t[0].push(s.elapsed().as_secs_f64() * 1e3);
            let s = Instant::now();
            device(c);
            t[1].push(s.elapsed().as_secs_f64() * 1e3);
        }
    }
    t
}

fn report(what: &str, on: &str, mut t: [Vec<f64>; 2]) {
    let p50 = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let ratio = p50(&mut t[0]) / p50(&mut t[1]);
    println!("{what}: cpu encoder {}", summary(&mut t[0]));
    println!("{what}: {on} {}", summary(&mut t[1]));
    println!("{what}: the cpu encoder's p50 over the device's: {ratio:.2}x");
}

/// The largest difference of a row and the lowest cosine between the CPU's
/// encoder and the device's over the cases' prompts, and what the device's
/// logits are held to. Both encoders are released on return, before the
/// relations open their own: an NPU may not have room for a second one.
fn gliner2_rows(cases: &[Value]) -> (f32, f64, f32) {
    let split = std::env::var_os("GLINER2_BUNDLE").is_some();
    let named = env("GLINER2_PACKAGE");
    let (package, checkpoint) =
        if split { (named, env("GLINER2_CHECKPOINT")) } else { (named.join("encoder"), named.clone()) };
    let device = match split {
        true => bound(&package, &env("GLINER2_BUNDLE")),
        false => DebertaEncoder::open(&checkpoint.join("encoder-bundle"), &options()).unwrap(),
    };
    let encoder = package_cpu(&package);
    let cpu = gliner2::Gliner2Relations::load_with(package_cpu(&package), &checkpoint, "real", "1").unwrap();
    let (mut worst, mut cosine) = (0f32, 1f64);
    for c in cases {
        let ids = cpu.pass(c["text"].as_str().unwrap(), &strs(&c["labels"])).unwrap().prompt.ids;
        let (d, cos) = row_metrics(&encoder, &device, &ids);
        (worst, cosine) = (worst.max(d), cosine.min(cos));
    }
    // The limits an NPU encoder is taken with (docs/npu.md).
    if device.execution().is_some_and(|x| x.backend == "npu") {
        assert!(worst < 0.025 && cosine >= 0.99999, "encoder rows {worst:e}, cosine {cosine:.9}");
    }
    (worst, cosine, real_bound(&device))
}

#[test]
#[ignore = "needs the real encoders as core bundles; run with --release -- --ignored"]
fn gliner2_relations_on_the_real_checkpoint() {
    let cases = cases("gliner2");
    let (row_worst, min_cos, rb) = gliner2_rows(&cases);
    let (cpu, on) = if std::env::var_os("GLINER2_BUNDLE").is_some() {
        let (bundle, package, checkpoint) = (env("GLINER2_BUNDLE"), env("GLINER2_PACKAGE"), env("GLINER2_CHECKPOINT"));
        let load = |e: DebertaEncoder| gliner2::Gliner2Relations::load_with(e, &checkpoint, "real", "1").unwrap();
        (load(package_cpu(&package)), load(bound(&package, &bundle)))
    } else {
        let pkg = env("GLINER2_PACKAGE");
        let opts = options();
        let cpu = gliner2::Gliner2Relations::load(&pkg.join("encoder"), &pkg, "real", "1").unwrap();
        let pkg_cpu = gliner2::Gliner2Relations::open_package(&pkg).unwrap();
        let on = gliner2::Gliner2Relations::open_package_on(&pkg, &opts).unwrap();
        let x = on.execution().expect("the backend table");
        if let Some(b) = required() {
            assert_eq!(x.backend, b, "the session runs on the backend required");
        }
        let a_logits: Vec<u32> = cpu.pass("Alice works at Acme.", &["works at"]).unwrap().labels[0]
            .logits
            .iter()
            .map(|x| x.to_bits())
            .collect();
        let b_logits: Vec<u32> = pkg_cpu.pass("Alice works at Acme.", &["works at"]).unwrap().labels[0]
            .logits
            .iter()
            .map(|x| x.to_bits())
            .collect();
        assert_eq!(a_logits, b_logits);
        (cpu, on)
    };
    let (mut worst_seen, mut raw_worst, mut prob_worst) = (0f32, 0f32, 0f32);
    let (mut held, mut found) = (Vec::new(), 0);
    for _ in 0..reps() {
        for (k, c) in cases.iter().enumerate() {
            let (text, labels) = (c["text"].as_str().unwrap(), strs(&c["labels"]));
            let (a, b) = (cpu.pass(text, &labels).unwrap(), on.pass(text, &labels).unwrap());
            let size = a.prompt.words.len() * a.width;
            for (l, (x, y)) in a.labels.iter().zip(&b.labels).enumerate() {
                assert_eq!(x.count, y.count, "case {k} label {l}: instance count");
                let d = worst_scaled(&x.logits, &y.logits, text);
                assert!(d <= rb, "case {k} label {l}: span logits {d}");
                worst_seen = worst_seen.max(d);
                let (rl, rp) = raw_and_prob_diff(&x.logits, &y.logits);
                raw_worst = raw_worst.max(rl);
                prob_worst = prob_worst.max(rp);
            }
            let rows = |p: &gliner2::Pass| -> Vec<Vec<f32>> {
                p.labels.iter().flat_map(|l| l.logits.chunks(size).map(<[f32]>::to_vec)).collect()
            };
            let (x, y) = (rows(&a), rows(&b));
            let (x, y): (Vec<&[f32]>, Vec<&[f32]>) =
                (x.iter().map(Vec::as_slice).collect(), y.iter().map(Vec::as_slice).collect());
            held.extend(same_decisions(&x, &y, rb, text));
            let ends = |v: Vec<gliner2::Extracted>| {
                v.into_iter().map(|x| (x.label, x.head.start, x.head.end, x.tail.start, x.tail.end)).collect::<Vec<_>>()
            };
            let (x, y) = (cpu.extract(text, &labels, 0.5).unwrap(), on.extract(text, &labels, 0.5).unwrap());
            found += x.len();
            assert_eq!(ends(x), ends(y), "case {k}: extracted relations");
        }
    }
    varied(&held, "gliner2 best spans");
    assert!(found > 0, "no relation extracted on either side");
    let worst = worst_seen;
    println!(
        "gliner2 relations: {} runs of {} cases, {} best spans held, {found} relations extracted alike",
        reps(),
        cases.len(),
        held.len()
    );
    let x = on.execution().unwrap().clone();
    let on_name = format!("{} {} ({})", x.backend, x.device, x.precision);
    println!(
        "gliner2 relations on {on_name}: encoder rows max_abs_diff {row_worst:e}, min_cosine {min_cos:.9}; \
         largest scaled logit diff {worst:e}, raw logit diff {raw_worst:e}, prob diff {prob_worst:e}"
    );
    let pass = |m: &gliner2::Gliner2Relations, c: usize| {
        std::hint::black_box(m.pass(cases[c]["text"].as_str().unwrap(), &strs(&cases[c]["labels"])).unwrap());
    };
    report(
        "gliner2 relations, one text a pass",
        &on_name,
        timed(reps(), cases.len(), |c| pass(&cpu, c), |c| pass(&on, c)),
    );
}

#[test]
#[ignore = "needs the real encoders as core bundles; run with --release -- --ignored"]
fn glirel_on_the_real_checkpoint() {
    let [cpu, on] = if std::env::var_os("GLIREL_BUNDLE").is_some() {
        let (bundle, package, spm) = (env("GLIREL_BUNDLE"), env("GLIREL_PACKAGE"), env("GLIREL_SPM"));
        glirel_pair(&package, &bundle, &spm)
    } else {
        let (package, spm) = (env("GLIREL_PACKAGE"), env("GLIREL_SPM"));
        let cpu = glirel::GlirelRelations::load(&package, &spm).unwrap();
        let pkg_cpu = glirel::GlirelRelations::open_package(&package).unwrap();
        let on = glirel::GlirelRelations::open_package_on(&package, &options()).unwrap();
        let x = on.execution().expect("the backend table");
        if let Some(b) = required() {
            assert_eq!(x.backend, b, "the session runs on the backend required");
        }
        let a = cpu.pass("Alice works at Acme.", &["founder"]).unwrap();
        let b = pkg_cpu.pass("Alice works at Acme.", &["founder"]).unwrap();
        assert_eq!(
            a.lstm().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.lstm().iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            a.types().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.types().iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        [cpu, on]
    };
    let (cpu_enc, dev_enc) = if std::env::var_os("GLIREL_BUNDLE").is_some() {
        let (bundle, package) = (env("GLIREL_BUNDLE"), env("GLIREL_PACKAGE"));
        (package_cpu(&package.join("encoder")), bound(&package.join("encoder"), &bundle))
    } else {
        let pkg = env("GLIREL_PACKAGE");
        (package_cpu(&pkg.join("encoder")), DebertaEncoder::open(&pkg.join("encoder-bundle"), &options()).unwrap())
    };
    let cases = cases("glirel");
    let (mut row_worst, mut min_cos, mut raw_worst, mut prob_worst) = (0f32, 1f64, 0f32, 0f32);
    for c in &cases {
        let a = cpu.pass(c["text"].as_str().unwrap(), &strs(&c["labels"])).unwrap();
        let (rd, rc) = row_metrics(&cpu_enc, &dev_enc, &a.prompt().ids);
        row_worst = row_worst.max(rd);
        min_cos = min_cos.min(rc);
    }
    let entities = |c: &Value| -> Vec<(usize, usize)> {
        let e = c["ner"].as_array().unwrap();
        e.iter().map(|e| (e[0].as_u64().unwrap() as usize, e[1].as_u64().unwrap() as usize)).collect()
    };
    let (mut worst_seen, mut held) = (0f32, Vec::new());
    let rb = real_bound(&dev_enc);
    for _ in 0..reps() {
        for (k, c) in cases.iter().enumerate() {
            let (text, labels) = (c["text"].as_str().unwrap(), strs(&c["labels"]));
            let (a, b) = (cpu.pass(text, &labels).unwrap(), on.pass(text, &labels).unwrap());
            let ents = entities(c);
            let pairs: Vec<(usize, usize)> =
                (0..ents.len()).flat_map(|h| (0..ents.len()).filter(move |&t| t != h).map(move |t| (h, t))).collect();
            let (x, y) = (cpu.logits(&a, &ents, &pairs).unwrap(), on.logits(&b, &ents, &pairs).unwrap());
            let d = worst_scaled(&x, &y, text);
            assert!(d <= rb, "case {k}: relation logits {d}");
            worst_seen = worst_seen.max(d);
            let (rl, rp) = raw_and_prob_diff(&x, &y);
            raw_worst = raw_worst.max(rl);
            prob_worst = prob_worst.max(rp);
            // Each pair's best label.
            let m = labels.len();
            let (p, q): (Vec<&[f32]>, Vec<&[f32]>) = (x.chunks(m).collect(), y.chunks(m).collect());
            held.extend(same_decisions(&p, &q, rb, text));
            let (x, y) =
                (cpu.extract(text, &ents, &labels, 0.5).unwrap(), on.extract(text, &ents, &labels, 0.5).unwrap());
            let keys = |v: Vec<glirel::Extracted>| v.into_iter().map(|r| (r.head, r.tail, r.label)).collect::<Vec<_>>();
            assert_eq!(keys(x), keys(y), "case {k}: extracted relations");
        }
    }
    varied(&held, "glirel pair labels");
    let worst = worst_seen;
    let x = on.execution().unwrap().clone();
    let on_name = format!("{} {} ({})", x.backend, x.device, x.precision);
    println!(
        "glirel on {on_name}: encoder rows max_abs_diff {row_worst:e}, min_cosine {min_cos:.9}; \
         largest scaled logit diff {worst:e}, raw logit diff {raw_worst:e}, prob diff {prob_worst:e}, {} pair labels held",
        held.len()
    );
    let pass = |m: &glirel::GlirelRelations, c: usize| {
        std::hint::black_box(m.pass(cases[c]["text"].as_str().unwrap(), &strs(&cases[c]["labels"])).unwrap());
    };
    report("glirel, one text a pass", &on_name, timed(reps(), cases.len(), |c| pass(&cpu, c), |c| pass(&on, c)));
}
