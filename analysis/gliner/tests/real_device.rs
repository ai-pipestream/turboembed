//! The real GLiNER checkpoint through the backend table against its own
//! package on the CPU (#883): GLINER_PACKAGE names the converted package
//! (gliner-convert) and GLINER_ENCODER_BUNDLE the core bundle sealed from
//! the same checkpoint's encoder (bundle/recipes/gliner-small-v2.1-encoder.json,
//! docs/gliner.md). The device is TURBO_TEST_DEVICE's (`cuda`, `levelzero`,
//! `metal`, `npu`, `cpu`) at TURBO_TEST_PRECISION (model or exact). With
//! TURBO_TEST_REQUIRE_CUDA, TURBO_TEST_REQUIRE_LEVELZERO, TURBO_TEST_REQUIRE_METAL or
//! TURBO_TEST_REQUIRE_NPU set, a test fails unless it runs on that backend. On the npu the package is one
//! `turbo-bundle npu-encoder` wrote, and a text longer than its encoder's frame is cut to it. Ignored:
//! they need the checkpoint.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use turbo_analysis::{Annotator, Document, Key, Span, Spans, View};
use turbo_analysis_embed::{Device, EncoderOptions, Precision};
use turbo_analysis_layers::{Entities, Sentences, Tokens};
use turbo_gliner::{Candidate, Decode, ExtractionSchema, GlinerAnnotator, Model, decode, package::Manifest};

/// The largest difference from the CPU path of a logit and of an encoder
/// row the heads read, and the lowest row cosine: F16 bounds for an encoder
/// that computes in F16, at FASTEST and in the npu's graph, else the F32
/// device bounds.
fn bounds(device: &Model) -> (f32, f32, f64) {
    if in_f16(device) { (4e-2, 2.5e-2, 0.99999) } else { (1e-4, 1e-4, 0.9999) }
}

fn in_f16(device: &Model) -> bool {
    options().precision == Precision::Fastest || device.compute_dtype() == Some(turbo::TURBO_DTYPE_F16)
}

/// `text`, or as much of it as packs into the encoder's sequence.
fn fitting<'a>(device: &Model, text: &[&'a str], s: &ExtractionSchema) -> Vec<&'a str> {
    let n = (1..=text.len()).rev().find(|&n| device.pack(&text[..n], s).is_ok()).expect("a word that packs");
    text[..n].to_vec()
}

/// Whether `logit` is within `margin` of the logit of the probability
/// `threshold`: a candidate so near may decode on one side only.
fn near_threshold(logit: f32, threshold: f32, margin: f32) -> bool {
    (logit - (threshold / (1.0 - threshold)).ln()).abs() < margin
}

/// Whether the device's decoded entities `got` are the CPU's `want`, but
/// for candidates within `margin` in logit of the threshold and, with
/// `ties`, greedy-NMS ties: an entity decoded on one side only must
/// overlap one decoded on the other side only whose CPU logit is within
/// `margin` of its own. `cpu` is every CPU candidate, for the CPU logit of
/// a device entity. Returns each tie, described.
fn decoded_alike(
    cpu: &[Candidate],
    want: &[Candidate],
    got: &[Candidate],
    threshold: f32,
    margin: f32,
    ties: bool,
) -> Result<Vec<String>, String> {
    let id = |c: &Candidate| (c.start, c.end, c.label);
    let cpu_logit = |c: &Candidate| cpu.iter().find(|x| id(x) == id(c)).map_or(c.logit, |x| x.logit);
    let far = |v: &[Candidate]| -> Vec<Candidate> {
        v.iter().filter(|c| !near_threshold(cpu_logit(c), threshold, margin)).cloned().collect()
    };
    let (w, g) = (far(want), far(got));
    let only = |a: &[Candidate], b: &[Candidate]| -> Vec<Candidate> {
        a.iter().filter(|c| !b.iter().any(|x| id(x) == id(c))).cloned().collect()
    };
    let (only_w, only_g) = (only(&w, &g), only(&g, &w));
    if only_w.is_empty() && only_g.is_empty() {
        return Ok(Vec::new());
    }
    if !ties {
        return Err(format!("CPU only {only_w:?}, device only {only_g:?}"));
    }
    let mut tied = Vec::new();
    for (side, mine, theirs) in [("CPU", &only_w, &only_g), ("device", &only_g, &only_w)] {
        for c in mine.iter() {
            let rival = theirs
                .iter()
                .find(|r| c.start < r.end && r.start < c.end && (cpu_logit(c) - cpu_logit(r)).abs() <= margin);
            match rival {
                Some(r) => tied.push(format!(
                    "{side} {:?} (CPU logit {:.5}) against {:?} (CPU logit {:.5})",
                    id(c),
                    cpu_logit(c),
                    id(r),
                    cpu_logit(r)
                )),
                None => return Err(format!("{side} only {:?} has no NMS rival within {margin} in CPU logit", id(c))),
            }
        }
    }
    Ok(tied)
}

/// The backend a TURBO_TEST_REQUIRE_* variable requires, if any.
fn required() -> Option<&'static str> {
    let set = |v: &str| std::env::var(v).is_ok_and(|v| !v.is_empty() && v != "0");
    [
        ("TURBO_TEST_REQUIRE_CUDA", "cuda"),
        ("TURBO_TEST_REQUIRE_LEVELZERO", "levelzero"),
        ("TURBO_TEST_REQUIRE_METAL", "metal"),
        ("TURBO_TEST_REQUIRE_NPU", "npu"),
    ]
    .into_iter()
    .find(|(v, _)| set(v))
    .map(|(_, b)| b)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let n = |v: &[f32]| v.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
    dot / (n(a) * n(b))
}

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
const SENTENCE: &str = "Barack Obama met Angela Merkel in Berlin on 3 May 2015 to discuss the Paris climate accord , \
                        while Apple announced a new iPhone in Cupertino .";

fn env_path(name: &str) -> PathBuf {
    turbo_pins::require(PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("{name} names the directory"))))
}

fn options() -> EncoderOptions {
    let device = match std::env::var("TURBO_TEST_DEVICE").as_deref() {
        Err(_) | Ok("cpu") => Device::Cpu,
        Ok(d) => Device::Backend(d.to_owned()),
    };
    let precision = match std::env::var("TURBO_TEST_PRECISION").as_deref() {
        Err(_) | Ok("model") => Precision::Model,
        Ok("exact") => Precision::Exact,
        Ok("fastest") => Precision::Fastest,
        Ok(p) => panic!("TURBO_TEST_PRECISION={p}: model, exact, or fastest"),
    };
    EncoderOptions { device, precision, ..EncoderOptions::default() }
}

/// The package on the CPU, and the same over the encoder bundle on the
/// device (either an explicit `GLINER_ENCODER_BUNDLE` or the package's
/// embedded `encoder-bundle/` via `Manifest::open_package_on`).
fn models() -> (Model, Model) {
    let package = env_path("GLINER_PACKAGE");
    let o = options();
    if let Some(b) = required() {
        assert!(!matches!(o.device, Device::Cpu), "{b} is required but TURBO_TEST_DEVICE names no device");
    }
    let cpu = Manifest::load(&package).unwrap();
    let device = match std::env::var_os("GLINER_ENCODER_BUNDLE") {
        Some(_) => Manifest::open_on(&package, &env_path("GLINER_ENCODER_BUNDLE"), &o).unwrap(),
        None => {
            let pkg_cpu =
                Manifest::open_package_on(&package, &EncoderOptions { device: Device::Cpu, ..o.clone() }).unwrap();
            let sample: Vec<&str> = SENTENCE.split(' ').collect();
            let s = schema(4);
            let p = cpu.pack(&sample, &s).unwrap();
            let a_bits: Vec<u32> = cpu.states(&p, &s).unwrap().into_iter().map(f32::to_bits).collect();
            let b_bits: Vec<u32> = pkg_cpu.states(&p, &s).unwrap().into_iter().map(f32::to_bits).collect();
            assert_eq!(a_bits, b_bits);
            let bits = |m: &Model| -> Vec<(usize, usize, usize, u32)> {
                m.score_packed(&p, &s)
                    .unwrap()
                    .into_iter()
                    .map(|c| (c.start, c.end, c.label, c.logit.to_bits()))
                    .collect()
            };
            assert_eq!(bits(&cpu), bits(&pkg_cpu));
            Manifest::open_package_on(&package, &o).unwrap()
        }
    };
    assert_eq!(cpu.lstm_device(), turbo::device::Device::Cpu);
    if let Some(b) = required() {
        assert_eq!(device.execution().unwrap().backend, b, "the session runs on the backend required");
    }
    if device.execution().unwrap().backend == "cuda" {
        assert_eq!(device.lstm_device(), turbo::device::Device::Cuda(0));
    }
    (cpu, device)
}

fn schema(labels: usize) -> ExtractionSchema {
    ExtractionSchema::new(LABELS[..labels].iter().map(|s| s.to_string()).collect(), 0.5, Decode::Flat).unwrap()
}

fn words(n: usize) -> Vec<&'static str> {
    (0..n).map(|i| TEXT[i % TEXT.len()]).collect()
}

#[test]
#[ignore = "needs GLINER_PACKAGE and GLINER_ENCODER_BUNDLE; see docs/gliner.md"]
fn the_real_checkpoint_on_the_backend_table_scores_as_its_package() {
    let (cpu, device) = models();
    let (bound, row_bound, min_cos) = bounds(&device);
    let execution = device.execution().unwrap().clone();
    let sentence: Vec<&str> = SENTENCE.split(' ').collect();
    let (mut worst, mut prob_worst, mut row_worst, mut lowest) = (0f32, 0f32, 0f32, 1f64);
    for (text, labels) in [(sentence.clone(), 4), (sentence, 32), (words(128), 4), (words(384), 32)] {
        let s = schema(labels);
        let text = fitting(&device, &text, &s);
        let p = cpu.pack(&text, &s).unwrap();
        assert_eq!(device.pack(&text, &s).unwrap().ids, p.ids, "packed ids");
        // The rows the heads read, compared directly.
        let (a, b) = (cpu.states(&p, &s).unwrap(), device.states(&p, &s).unwrap());
        assert_eq!(a.len(), b.len(), "states");
        let width = a.len() / (p.prompts.len() + p.words.len());
        assert_eq!(width * (p.prompts.len() + p.words.len()), a.len(), "a state a prompt or word");
        let mut rows = 0f32;
        for (x, y) in a.chunks(width).zip(b.chunks(width)) {
            let d = x.iter().zip(y).map(|(u, v)| (u - v).abs()).fold(0f32, f32::max);
            rows = rows.max(d);
            lowest = lowest.min(cosine(x, y));
        }
        println!("{} words, {labels} labels: rows within {rows:e}", text.len());
        row_worst = row_worst.max(rows);
        let (want, got) = (cpu.score_packed(&p, &s).unwrap(), device.score_packed(&p, &s).unwrap());
        assert_eq!(want.len(), got.len());
        for (a, b) in want.iter().zip(&got) {
            assert_eq!((a.start, a.end, a.label), (b.start, b.end, b.label));
            worst = worst.max((a.logit - b.logit).abs());
            prob_worst = prob_worst.max((a.score - b.score).abs());
        }
        // Decoded entities alike, except candidates within `bound` in logit
        // of the threshold and, in F16, greedy-NMS ties within `bound`.
        let (dec_w, dec_g) = (decode(want.clone(), &s), decode(got, &s));
        let ties = in_f16(&device);
        let tied = decoded_alike(&want, &dec_w, &dec_g, s.threshold(), bound, ties)
            .unwrap_or_else(|e| panic!("{} words, {labels} labels: decoded entities: {e}", text.len()));
        for t in tied {
            println!("gliner_small-v2.1 NMS tie ({} words, {labels} labels): {t}", text.len());
        }
    }
    println!(
        "gliner_small-v2.1 on {} {} ({}): marker and first-subword rows: largest difference {row_worst:e}, \
         lowest cosine {lowest:.9}; largest logit difference {worst:e}, largest probability difference {prob_worst:e}",
        execution.backend, execution.device, execution.precision
    );
    assert!(row_worst < row_bound && lowest >= min_cos, "rows: {row_worst:e}, cosine {lowest}");
    assert!(worst < bound, "largest logit difference {worst:e}");
}

/// The real checkpoint's windows as the rows of one run (#2915): the
/// package's own `encoder-bundle/` on the device with eight rows a run
/// against one row a run, inputs of several lengths so the rows of a run
/// are padded differently. Every logit within the bound, and the decoded
/// entities the same but for a candidate within the bound of the threshold.
#[test]
#[ignore = "needs GLINER_PACKAGE with an encoder-bundle; see docs/gliner.md"]
fn the_real_checkpoint_scores_a_run_of_windows_as_one_window_a_run() {
    let (package, o) = (env_path("GLINER_PACKAGE"), options());
    let open = |max_batch| Manifest::open_package_on(&package, &EncoderOptions { max_batch, ..o.clone() }).unwrap();
    let (alone, together) = (open(0), open(8));
    let (bound, _, _) = bounds(&alone);
    let execution = together.execution().expect("the backend table").clone();
    if let Some(b) = required() {
        assert_eq!(execution.backend, b, "the session runs on the backend required");
    }
    assert_eq!((alone.batch_limit(), together.batch_limit()), (1, 8));
    let s = schema(4);
    let sentence: Vec<&str> = SENTENCE.split(' ').collect();
    let long: Vec<&str> = sentence.iter().copied().cycle().take(384).collect();
    // The most words of each text that pack, so a long one runs near the
    // sessions' longest sequence.
    let pack = |text: &[&'static str]| {
        (1..=text.len()).rev().find_map(|n| alone.pack(&text[..n], &s).ok()).expect("a window that packs")
    };
    let texts = [&sentence[..], &long, &words(128), &sentence[..9], &long[5..200], &words(384), &long[11..90]];
    let packed: Vec<_> = texts.iter().map(|t| pack(t)).chain([pack(&sentence[3..]), pack(&long[2..300])]).collect();
    assert!(packed.len() > 8, "a full run and a part of one");
    let single: Vec<_> = packed.iter().map(|p| alone.score_packed(p, &s).unwrap()).collect();
    let run = together.score_batch(&packed.iter().collect::<Vec<_>>(), &s).unwrap();
    let (mut worst, mut entities) = (0f32, 0);
    for (w, (a, b)) in single.iter().zip(&run).enumerate() {
        assert_eq!(a.len(), b.len(), "window {w}");
        for (a, b) in a.iter().zip(b) {
            assert_eq!((a.start, a.end, a.label), (b.start, b.end, b.label), "window {w}");
            worst = worst.max((a.logit - b.logit).abs());
        }
    }
    println!(
        "gliner_small-v2.1 on {} {} ({}): {} windows, eight a run against one a run: largest logit difference \
         {worst:e}",
        execution.backend,
        execution.device,
        execution.precision,
        single.len()
    );
    assert!(worst < bound, "largest logit difference {worst:e}");
    for (w, (a, b)) in single.into_iter().zip(run).enumerate() {
        let near = |c: &Candidate| near_threshold(c.logit, s.threshold(), bound);
        let keep = |v: Vec<Candidate>| -> Vec<(usize, usize, usize)> {
            decode(v, &s).iter().filter(|c| !near(c)).map(|c| (c.start, c.end, c.label)).collect()
        };
        let (want, got) = (keep(a), keep(b));
        assert_eq!(want, got, "window {w}: decoded entities");
        entities += want.len();
    }
    assert!(entities > 8, "entities to compare: {entities}");
    println!("gliner_small-v2.1 windows: the same {entities} entities eight a run as one a run");
}

/// Short sentences for documents of one window each.
const SHORT: [&str; 8] = [
    "Barack Obama met Angela Merkel in Berlin on 3 May 2015 .",
    "Apple announced a new iPhone in Cupertino .",
    "The Paris climate accord was signed in December by most countries .",
    "Marie Curie worked in Warsaw and later in Paris .",
    "Toyota opened a plant in Kentucky in 1988 .",
    "Serena Williams won the final at Wimbledon on Saturday .",
    "The Amazon flows through Peru , Colombia and Brazil .",
    "Microsoft bought GitHub in June 2018 .",
];

/// `n` documents of one or two short sentences, a token a word.
fn short_documents(n: usize) -> Vec<(Document, Tokens)> {
    (0..n)
        .map(|i| {
            let text = match i % 3 {
                0 => SHORT[i % 8].to_owned(),
                _ => format!("{} {}", SHORT[i % 8], SHORT[(i / 8 + i + 3) % 8]),
            };
            let doc = Document::new(text.as_str());
            let view = doc.require(&Key::<View>::DEFAULT).unwrap();
            let mut spans = Spans::new(view.id());
            let mut at = 0u32;
            for word in text.split(' ') {
                spans.push(Span::new(at, at + word.len() as u32));
                at += word.len() as u32 + 1;
            }
            (doc, Tokens { spans, sentence: None })
        })
        .collect()
}

fn inputs(docs: &[(Document, Tokens)]) -> Vec<(&View, &Tokens, Option<&Sentences>)> {
    docs.iter().map(|(d, t)| (d.require(&Key::<View>::DEFAULT).unwrap(), t, None)).collect()
}

/// Short documents of one window each (#3696): the package's own
/// `encoder-bundle/` on the device, `annotate_batch` at eight rows a run
/// across documents against `annotate` on each document at one row a
/// run. Every logit within the bound, and the entities the same but for
/// one whose score is within the bound of the threshold.
#[test]
#[ignore = "needs GLINER_PACKAGE with an encoder-bundle; see docs/gliner.md"]
fn the_real_checkpoint_annotates_short_documents_eight_a_run_as_one_a_run() {
    let (package, o) = (env_path("GLINER_PACKAGE"), options());
    let open =
        |max_batch| Arc::new(Manifest::open_package_on(&package, &EncoderOptions { max_batch, ..o.clone() }).unwrap());
    let (alone, together) = (open(0), open(8));
    let (bound, _, _) = bounds(&alone);
    let execution = together.execution().expect("the backend table").clone();
    if let Some(b) = required() {
        assert_eq!(execution.backend, b, "the session runs on the backend required");
    }
    let s = schema(4);
    let docs = short_documents(19);
    let one = GlinerAnnotator::new(Arc::clone(&alone), s.clone());
    let want: Vec<_> = inputs(&docs).into_iter().map(|i| one.annotate(i).unwrap()).collect();
    let got = GlinerAnnotator::new(together, s.clone()).annotate_batch(inputs(&docs));
    let (mut worst, mut entities) = (0f32, 0);
    let mut kept = Vec::with_capacity(want.len());
    for (d, (got, (want, want_logits))) in got.into_iter().zip(&want).enumerate() {
        let (got, got_logits) = got.unwrap();
        // An entity whose logit is within the bound of the threshold's may
        // be kept on one side only; every other is on both, its logit
        // within the bound.
        let far = |e: &Entities, logits: &[f32]| -> Vec<(u32, u32, u16, f32)> {
            let (starts, ends) = e.spans.columns();
            (0..e.score.len())
                .filter(|&i| !near_threshold(logits[i], s.threshold(), bound))
                .map(|i| (starts[i], ends[i], e.kind[i].0, logits[i]))
                .collect()
        };
        let (a, b) = (far(want, &want_logits.logits), far(&got, &got_logits.logits));
        let at = |v: &[(u32, u32, u16, f32)]| v.iter().map(|&(s, e, k, _)| (s, e, k)).collect::<Vec<_>>();
        assert_eq!(at(&a), at(&b), "document {d}: entities");
        for (x, y) in a.iter().zip(&b) {
            worst = worst.max((x.3 - y.3).abs());
        }
        entities += a.len();
        kept.push(a.len());
    }
    println!(
        "gliner_small-v2.1 on {} {} ({}): {} short documents, eight windows a run across documents against \
         one a run: the same {entities} entities, largest logit difference {worst:e}",
        execution.backend,
        execution.device,
        execution.precision,
        docs.len()
    );
    assert!(worst < bound, "largest logit difference {worst:e}");
    assert!(kept.iter().filter(|&&n| n > 0).count() > docs.len() / 2, "entities in most documents: {kept:?}");
}

/// Documents a second for a batch of GLINER_DOCS short documents (default
/// 64) through `annotate_batch` on the device, one row a run against
/// eight rows a run across documents (#3696), interleaved, GLINER_REPS
/// batches each (default 20) after one untimed.
#[test]
#[ignore = "needs GLINER_PACKAGE with an encoder-bundle; see docs/gliner.md"]
fn real_checkpoint_short_documents_timing() {
    let (package, o) = (env_path("GLINER_PACKAGE"), options());
    let open =
        |max_batch| Arc::new(Manifest::open_package_on(&package, &EncoderOptions { max_batch, ..o.clone() }).unwrap());
    let models = [open(0), open(8)];
    let execution = models[1].execution().expect("the backend table").clone();
    if let Some(b) = required() {
        assert_eq!(execution.backend, b, "the session runs on the backend required");
    }
    let var = |name: &str, default: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    let (n, reps) = (var("GLINER_DOCS", 64), var("GLINER_REPS", 20));
    let docs = short_documents(n);
    let s = schema(4);
    let annotators: Vec<_> = models.iter().map(|m| GlinerAnnotator::new(Arc::clone(m), s.clone())).collect();
    let mut times = [Vec::new(), Vec::new()];
    for rep in 0..=reps {
        for (i, a) in annotators.iter().enumerate() {
            let t = Instant::now();
            let out = std::hint::black_box(a.annotate_batch(inputs(&docs)));
            let ms = t.elapsed().as_secs_f64() * 1e3;
            assert!(out.iter().all(Result::is_ok));
            if rep > 0 {
                times[i].push(ms);
            }
        }
    }
    for (rows, ms) in [1, 8].into_iter().zip(times) {
        let mean = ms.iter().sum::<f64>() / ms.len() as f64;
        println!(
            "timing {n} short documents, {rows} rows a run, {} {} ({}): {:.1} docs/s; batch ms {}",
            execution.backend,
            execution.device,
            execution.precision,
            n as f64 / mean * 1e3,
            stats(ms)
        );
    }
}

/// min, p50, mean and p99 of milliseconds.
fn stats(mut ms: Vec<f64>) -> String {
    ms.sort_by(f64::total_cmp);
    let n = ms.len();
    let at = |q: f64| ms[((q * (n - 1) as f64).round() as usize).min(n - 1)];
    format!("min {:.2} p50 {:.2} mean {:.2} p99 {:.2}", ms[0], at(0.5), ms.iter().sum::<f64>() / n as f64, at(0.99))
}

/// score_packed, and the encoder alone (states), on the package's CPU
/// encoder and on the device, GLINER_REPS runs each (default 50) after one
/// untimed. One device after the other: taken in turns, an Intel NPU that
/// waits for the CPU's calls answers at about half its speed.
#[test]
#[ignore = "needs GLINER_PACKAGE and GLINER_ENCODER_BUNDLE; see docs/gliner.md"]
fn real_checkpoint_timing() {
    let (cpu, device) = models();
    let execution = device.execution().unwrap().clone();
    let reps: usize = std::env::var("GLINER_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(50);
    for n in [64, 128, 384] {
        for labels in [4, 32] {
            let s = schema(labels);
            let text = fitting(&device, &words(n), &s);
            let (n, p) = (text.len(), cpu.pack(&text, &s).unwrap());
            // The full call, and the encoder alone (the rows the heads read),
            // on each side: the difference is the heads' share.
            let mut times = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for (i, m) in [&cpu, &device].into_iter().enumerate() {
                for run in 0..=reps {
                    let t = Instant::now();
                    std::hint::black_box(m.score_packed(&p, &s).unwrap());
                    let full = t.elapsed().as_secs_f64() * 1e3;
                    let t = Instant::now();
                    std::hint::black_box(m.states(&p, &s).unwrap());
                    let encoder = t.elapsed().as_secs_f64() * 1e3;
                    if run > 0 {
                        times[i].push(full);
                        times[2 + i].push(encoder);
                    }
                }
            }
            let [c, d, ce, de] = times;
            let ids = p.ids.len();
            let (backend, precision) = (&execution.backend, &execution.precision);
            println!("timing words={n} labels={labels} ids={ids} cpu score_packed: {}", stats(c));
            println!("timing words={n} labels={labels} ids={ids} cpu encoder: {}", stats(ce));
            println!("timing words={n} labels={labels} ids={ids} {backend} ({precision}) score_packed: {}", stats(d));
            println!("timing words={n} labels={labels} ids={ids} {backend} ({precision}) encoder: {}", stats(de));
        }
    }
}

/// A swap of an entity for an overlapping one within the margin is a tie,
/// and an extra entity the swap lets through is not: the CPU keeps [0,3)
/// over [0,1) and [1,3); the device, raising [0,1) by 0.02, keeps both
/// shorter spans.
#[test]
fn an_nms_tie_excuses_the_swapped_entity_and_not_an_extra_one() {
    let c = |start, end, logit: f32| Candidate { start, end, label: 0, logit, score: 1.0 / (1.0 + (-logit).exp()) };
    let cpu = [c(0, 3, 4.0), c(0, 1, 3.99), c(1, 3, 2.0)];
    let want = [c(0, 3, 4.0)];
    assert_eq!(decoded_alike(&cpu, &want, &want, 0.5, 3e-2, true), Ok(Vec::new()));
    let swapped = [c(0, 1, 4.01)];
    assert_eq!(decoded_alike(&cpu, &want, &swapped, 0.5, 3e-2, true).map(|t| t.len()), Ok(2));
    assert!(decoded_alike(&cpu, &want, &swapped, 0.5, 3e-2, false).is_err(), "no ties below FASTEST");
    let e = decoded_alike(&cpu, &want, &[c(0, 1, 4.01), c(1, 3, 2.0)], 0.5, 3e-2, true).unwrap_err();
    assert!(e.contains("device only (1, 3, 0)"), "{e}");
    // A candidate within the margin of the threshold's logit (0) may differ.
    let edge = [c(5, 6, 0.01)];
    assert_eq!(decoded_alike(&[c(5, 6, 0.01)], &[], &edge, 0.5, 3e-2, false), Ok(Vec::new()));
}
