//! A sealed GLiNER package on a Hailo (#2923), against its own weights on
//! the CPU at full precision. GLINER_PACKAGE names the package, with a HEF
//! for the device TURBO_TEST_DEVICE names (docs/hailo.md). Ignored: they
//! need the chip and the checkpoint.
//!
//! ```sh
//! GLINER_PACKAGE=<package> TURBO_TEST_DEVICE=hailo cargo test --release -p turbo-gliner \
//!     --features turbo/hailo --test hailo -- --ignored --nocapture --test-threads=1
//! ```

use std::path::PathBuf;
use std::time::Instant;

use turbo_analysis_embed::{Device, EncoderOptions, Precision};
use turbo_gliner::{Candidate, Decode, ExtractionSchema, Model, decode, package::Manifest};

/// The lowest cosine allowed between a state the heads read and the CPU's.
/// Over TEXTS the small encoders' lowest are 0.985 and 0.964 on a Hailo-10H
/// and 0.958 and 0.937 on a Hailo-8, multilingual v2.1's are 0.901 and 0.900
/// (docs/hailo.md). A HEF gives the same states every time.
const LOWEST: f64 = 0.9;

const TEXTS: [&str; 10] = [
    "Barack Obama met Angela Merkel in Berlin on 3 May 2015 .",
    "Apple announced a new iPhone in Cupertino .",
    "The Paris climate accord was signed in December by most countries .",
    "Marie Curie worked in Warsaw and later in Paris .",
    "Toyota opened a plant in Kentucky in 1988 .",
    "Serena Williams won the final at Wimbledon on Saturday .",
    "The Amazon flows through Peru , Colombia and Brazil .",
    "Microsoft bought GitHub in June 2018 .",
    "The cat sat on a mat and slept .",
    "Barack Obama met Angela Merkel in Berlin on 3 May 2015 to discuss the Paris climate accord , while Apple \
     announced a new iPhone in Cupertino .",
];

fn package() -> PathBuf {
    let named = std::env::var("GLINER_PACKAGE").expect("GLINER_PACKAGE names a sealed package with a HEF");
    turbo_pins::require(PathBuf::from(named))
}

fn schema() -> ExtractionSchema {
    let labels = ["person", "organization", "location", "date"];
    ExtractionSchema::new(labels.map(String::from).to_vec(), 0.5, Decode::Flat).unwrap()
}

/// The package on the Hailo, and on the CPU at `precision` with windows of
/// the same length.
fn models(precision: Precision) -> (Model, Model) {
    let named = std::env::var("TURBO_TEST_DEVICE").unwrap_or_default();
    turbo_pins::check_test_device(Some(&named), Some("hailo")).unwrap();
    let on = |device, precision, max_seq| {
        let o = EncoderOptions { device, precision, max_seq, ..EncoderOptions::default() };
        Manifest::open_package_on(&package(), &o).unwrap()
    };
    let hailo = on(Device::Backend(named), Precision::Model, 0);
    let cpu = on(Device::Cpu, precision, hailo.context_limit() as u32);
    (cpu, hailo)
}

/// The words of `text`, as many as pack into one window.
fn window<'a>(m: &Model, text: &'a str, s: &ExtractionSchema) -> Vec<&'a str> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let n = (1..=words.len()).rev().find(|&n| m.pack(&words[..n], s).is_ok()).expect("a window that packs");
    words[..n].to_vec()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum::<f64>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

/// The session is the HEF's: on the Hailo, in I8, its window the frame the
/// HEF was compiled for. The states the heads read are near the CPU's, and
/// the entities are printed beside the CPU's.
#[test]
#[ignore = "needs a Hailo and GLINER_PACKAGE; see docs/hailo.md"]
fn a_package_runs_its_hef_near_the_cpu() {
    let (cpu, hailo) = models(Precision::Exact);
    let (e, placement) = (hailo.execution().unwrap(), hailo.session_placement().unwrap());
    let bundle = turbo::bundle::Bundle::open(&package().join("encoder-bundle")).unwrap();
    let hefs: Vec<_> = bundle.manifest.artifacts.iter().filter(|a| a.backends.iter().any(|b| b == "hailo")).collect();
    println!("{} on {} ({}), window {}", hailo.identity().id, e.device, e.precision, placement.max_seq);
    assert_eq!(e.backend, "hailo");
    assert_eq!(hailo.compute_dtype(), Some(turbo::TURBO_DTYPE_I8));
    assert!(hefs.iter().any(|a| a.fixed_seq == placement.max_seq), "the frame of one of {} HEFs", hefs.len());
    assert_eq!(hailo.context_limit(), placement.max_seq as usize);

    let s = schema();
    let id = |c: &Candidate| (c.start, c.end, c.label);
    let (mut lowest, mut largest, mut cosines) = (1f64, 0f32, Vec::new());
    let (mut both, mut only_cpu, mut only_hailo, mut logits) = (0, 0, 0, 0f32);
    for text in TEXTS {
        let words = window(&hailo, text, &s);
        let p = hailo.pack(&words, &s).unwrap();
        assert_eq!(cpu.pack(&words, &s).unwrap().ids, p.ids, "packed ids");
        let (x, y) = (cpu.states(&p, &s).unwrap(), hailo.states(&p, &s).unwrap());
        assert_eq!(x.len(), y.len());
        let width = x.len() / (p.prompts.len() + p.words.len());
        for (a, b) in x.chunks(width).zip(y.chunks(width)) {
            cosines.push(cosine(a, b));
            largest = a.iter().zip(b).map(|(u, v)| (u - v).abs()).fold(largest, f32::max);
        }
        let (want, got) = (cpu.score_packed(&p, &s).unwrap(), hailo.score_packed(&p, &s).unwrap());
        assert_eq!(want.len(), got.len());
        logits = want.iter().zip(&got).map(|(a, b)| (a.logit - b.logit).abs()).fold(logits, f32::max);
        let (want, got) = (decode(want, &s), decode(got, &s));
        for c in &want {
            let near = got.iter().find(|g| id(g) == id(c));
            both += usize::from(near.is_some());
            only_cpu += usize::from(near.is_none());
            println!(
                "  {:?}: {} {:.3}, hailo {:?}",
                &words[c.start..c.end],
                s.labels()[c.label],
                c.score,
                near.map(|g| g.score)
            );
        }
        for g in got.iter().filter(|g| !want.iter().any(|c| id(c) == id(g))) {
            only_hailo += 1;
            println!("  {:?}: {}, hailo alone {:.3}", &words[g.start..g.end], s.labels()[g.label], g.score);
        }
    }
    lowest = cosines.iter().copied().fold(lowest, f64::min);
    let mean = cosines.iter().sum::<f64>() / cosines.len() as f64;
    println!(
        "{} states: cosine to the CPU's mean {mean:.4}, lowest {lowest:.4}, largest difference {largest:.3}; largest \
         logit difference {logits:.3}; entities: {both} on both, {only_cpu} on the CPU alone, {only_hailo} on the Hailo alone",
        cosines.len()
    );
    assert!(lowest >= LOWEST, "a state at {lowest} to the CPU's");
}

/// A window longer than the HEF's frame is refused, by the packing and by a
/// run given one packed for a longer window, and never cut.
#[test]
#[ignore = "needs a Hailo and GLINER_PACKAGE; see docs/hailo.md"]
fn a_window_over_the_frame_is_refused() {
    let (_, hailo) = models(Precision::Model);
    let s = schema();
    let words = ["Berlin"; 200];
    let e = hailo.pack(&words, &s).expect_err("200 words in one window");
    assert_eq!(e, "max_sequence limit exceeded");
    let whole = Manifest::open_package_on(&package(), &EncoderOptions::default()).unwrap();
    assert!(whole.context_limit() > hailo.context_limit());
    let long = whole.pack(&words, &s).unwrap();
    let e = hailo.states(&long, &s).expect_err("a longer window's ids");
    assert_eq!(e, "max_sequence limit exceeded");
}

fn stats(mut ms: Vec<f64>) -> String {
    ms.sort_by(f64::total_cmp);
    let at = |q: f64| ms[((ms.len() - 1) as f64 * q).round() as usize];
    format!("p50 {:.2} p95 {:.2} mean {:.2} ms", at(0.5), at(0.95), ms.iter().sum::<f64>() / ms.len() as f64)
}

/// The encoder alone and a whole call, 50 runs each after five untimed, on
/// the Hailo and on the CPU at F32.
#[test]
#[ignore = "needs a Hailo and GLINER_PACKAGE; see docs/hailo.md"]
fn a_call_on_the_hailo_beside_the_cpu() {
    let (cpu, hailo) = models(Precision::Model);
    let s = schema();
    let words = window(&hailo, TEXTS[9], &s);
    let p = hailo.pack(&words, &s).unwrap();
    println!("{} words, 4 labels: {} of {} tokens", words.len(), p.ids.len(), hailo.context_limit());
    for (name, m) in [("hailo", &hailo), ("cpu", &cpu)] {
        let timed = |f: &dyn Fn()| -> Vec<f64> {
            (0..55)
                .map(|_| {
                    let t = Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .skip(5)
                .collect()
        };
        println!("{name} encoder: {}", stats(timed(&|| drop(std::hint::black_box(m.states(&p, &s).unwrap())))));
        println!("{name} whole call: {}", stats(timed(&|| drop(std::hint::black_box(m.predict(&words, &s).unwrap())))));
    }
}
