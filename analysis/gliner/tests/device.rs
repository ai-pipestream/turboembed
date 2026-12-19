//! GLiNER through the backend table against the CPU encoder (#883): the
//! tiny DeBERTa-v2 bundle of testdata/tiny-deberta-bundle as the encoder,
//! with the heads of tests/fixtures and a small SentencePiece model, on the
//! device TURBO_TEST_DEVICE names (`cpu`, `levelzero`, `cuda`, `metal`; the CPU when
//! it is not set) at the precision TURBO_TEST_PRECISION names (model, exact,
//! or fastest). Every logit within the precision's bound of the CPU encoder's,
//! the decoded entities the same. With TURBO_TEST_REQUIRE_CUDA,
//! TURBO_TEST_REQUIRE_LEVELZERO or TURBO_TEST_REQUIRE_METAL set, the test fails unless it runs there.

use std::path::{Path, PathBuf};

use turbo::deberta::{Config as EncoderConfig, Encoder};
use turbo_analysis::ModelRef;
use turbo_analysis_embed::{Device, EncoderOptions, Precision};
use turbo_gliner::{Config, Decode, ExtractionSchema, Model, decode};

/// The largest logit difference and relative scale bound from the CPU
/// encoder: the F32 device bounds at MODEL/EXACT, and at FASTEST the F16
/// bound the core's DeBERTa-v2 FASTEST tests hold (cuda_deberta_fastest.rs).
fn bounds(p: Precision) -> (f32, f32) {
    if p == Precision::Fastest { (1.5e-2, 1.5e-2) } else { (1e-4, 1e-3) }
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn bundle() -> PathBuf {
    root().join("testdata/tiny-deberta-bundle")
}

/// The backend a TURBO_TEST_REQUIRE_* variable requires, if any.
fn required() -> Option<&'static str> {
    turbo_pins::device_required(&["cuda", "levelzero", "metal"])
}

fn options() -> EncoderOptions {
    let named = std::env::var("TURBO_TEST_DEVICE").ok();
    let req = required();
    turbo_pins::check_test_device(named.as_deref(), req).unwrap_or_else(|e| panic!("{e}"));
    let device = match named.as_deref() {
        None | Some("cpu") => Device::Cpu,
        Some(d) => Device::Backend(d.to_owned()),
    };
    let precision = match std::env::var("TURBO_TEST_PRECISION").as_deref() {
        Err(_) | Ok("model") => Precision::Model,
        Ok("exact") => Precision::Exact,
        Ok("fastest") => Precision::Fastest,
        Ok(p) => panic!("TURBO_TEST_PRECISION={p}: model, exact, or fastest"),
    };
    EncoderOptions { device, precision, ..EncoderOptions::default() }
}

fn expected_lstm_device(backend: &str) -> turbo::device::Device {
    match backend {
        "cuda" => turbo::device::Device::Cuda(0),
        "levelzero" => turbo::device::Device::LevelZero(0),
        "metal" => turbo::device::Device::Metal(0),
        _ => turbo::device::Device::Cpu,
    }
}

/// The heads fixture's configuration, over the tiny encoder of width 32,
/// its marker ids past the SentencePiece model's pieces and inside the
/// encoder's vocabulary.
fn config() -> Config {
    Config {
        hidden: 16,
        projection_factor: 4,
        prompt_factor: 4,
        out_project_mlp: true,
        token_level: false,
        prompt_projection: true,
        max_width: 3,
        entity_token: 30000,
        separator_token: 30001,
        cls_token: 101,
        eos_token: 102,
    }
}

fn heads() -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/heads.safetensors")).unwrap()
}

fn spm() -> Vec<u8> {
    std::fs::read(root().join("testdata/sentencepiece/unigram-identity.model")).unwrap()
}

fn identity() -> ModelRef {
    ModelRef { id: "turboembed/tiny-deberta".into(), revision: "1".into(), sha256: String::new() }
}

/// The CPU encoder on the bundle's own weights, its longest sequence the
/// bundle's 128.
fn cpu_model() -> Model {
    let ec = EncoderConfig {
        hidden: 32,
        intermediate: 64,
        heads: 4,
        layers: 2,
        vocabulary: 30522,
        max_sequence: 128,
        position_buckets: 8,
        max_relative_positions: 512,
        layer_norm_eps: 1e-7,
    };
    let bytes = std::fs::read(bundle().join("weights/model.safetensors")).unwrap();
    let encoder = Encoder::from_safetensors(ec, &bytes).unwrap().with_threads(1).unwrap();
    Model::new(encoder, config(), &heads(), &spm(), identity()).unwrap()
}

fn texts() -> Vec<Vec<&'static str>> {
    let long: Vec<&str> = "the quick brown fox jumps over the lazy dog while seven wizards quietly judge \
                           every boxing match on the long road to the city of light and back again"
        .split(' ')
        .cycle()
        .take(90)
        .collect();
    vec![
        vec!["Alice", "visited", "Paris", "in", "May", "."],
        vec!["Zoë"],
        "Apple and Microsoft announced a joint venture in Seattle on Tuesday".split(' ').collect(),
        long,
    ]
}

/// Verify that decoded entities match, or (when `allow_ties` is true) that
/// every candidate dropped on the device lost to an overlapping kept entity
/// whose reference logit is within `2 * max_diff`.
fn decoded_matches(
    label: &str,
    want_raw: Vec<turbo_gliner::Candidate>,
    got_raw: Vec<turbo_gliner::Candidate>,
    schema: &ExtractionSchema,
    max_diff: f64,
    allow_ties: bool,
) -> bool {
    let id = |c: &turbo_gliner::Candidate| (c.start, c.end, c.label);
    let (want_dec, got_dec) = (decode(want_raw.clone(), schema), decode(got_raw, schema));
    let want_ids: Vec<_> = want_dec.iter().map(id).collect();
    let got_ids: Vec<_> = got_dec.iter().map(id).collect();
    if want_ids == got_ids {
        return true;
    }
    assert!(allow_ties, "{label}: decoded entities\n  left: {want_ids:?}\n right: {got_ids:?}");
    let logit = |k: &(usize, usize, usize)| f64::from(want_raw.iter().find(|c| id(c) == *k).unwrap().logit);
    let kept: Vec<_> = got_ids.iter().map(|k| (*k, logit(k))).collect();
    let within = 2.0 * max_diff;
    for c in want_dec.iter().filter(|c| !kept.iter().any(|(k, _)| *k == id(c))) {
        let floor = f64::from(c.logit) - within;
        let lost = kept.iter().any(|&((start, end, _), l)| c.start < end && start < c.end && l >= floor);
        assert!(lost, "{label}: {c:?} left out, no overlapping entity within {within:e}");
    }
    false
}

#[test]
fn the_backend_table_scores_as_the_cpu_encoder() {
    let o = options();
    let (bound, relative) = bounds(o.precision);
    if let Some(b) = required() {
        assert!(!matches!(o.device, Device::Cpu), "{b} is required but TURBO_TEST_DEVICE names no device");
    }
    let device = Model::open_on(&bundle(), &o, config(), &heads(), &spm(), identity()).unwrap();
    let execution = device.execution().expect("the backend table").clone();
    if let Some(b) = required() {
        assert_eq!(execution.backend, b, "the session runs on the backend required");
    }
    let cpu = cpu_model();
    assert_eq!(cpu.lstm_device(), turbo::device::Device::Cpu);
    assert_eq!(device.lstm_device(), expected_lstm_device(&execution.backend));
    let want_lstm_precision = if execution.backend == "cuda" && o.precision == Precision::Fastest {
        turbo::device::Precision::Fastest
    } else {
        turbo::device::Precision::Model
    };
    assert_eq!(device.lstm_precision(), want_lstm_precision);
    let schemas = [
        ExtractionSchema::new(vec!["person".into(), "location".into(), "date".into()], 0.0, Decode::Flat).unwrap(),
        ExtractionSchema::new(vec!["organization".into(), "city".into()], 0.4, Decode::Nested).unwrap(),
    ];
    let (mut worst, mut largest, mut row_worst) = (0f32, 0f32, 0f32);
    for words in texts() {
        for schema in &schemas {
            // A long text cut to the most words that fit the encoder's
            // longest sequence, so a row runs near it.
            let n = (1..=words.len()).rev().find(|&n| cpu.pack(&words[..n], schema).is_ok()).unwrap();
            let words = &words[..n];
            let p = cpu.pack(words, schema).unwrap();
            assert_eq!(device.pack(words, schema).unwrap().ids, p.ids, "packed ids");
            // The rows the heads read, compared directly.
            let (x, y) = (cpu.states(&p, schema).unwrap(), device.states(&p, schema).unwrap());
            assert_eq!(x.len(), y.len());
            let d = x.iter().zip(&y).map(|(u, v)| (u - v).abs()).fold(0f32, f32::max);
            assert!(d < bound, "{words:?}: encoder rows differ by {d:e}");
            row_worst = row_worst.max(d);
            let (want, got) = (cpu.score_packed(&p, schema).unwrap(), device.score_packed(&p, schema).unwrap());
            assert_eq!(want.len(), got.len());
            // The heads fixture's logits are small, so each difference is
            // held to the set's scale too.
            let scale = want.iter().map(|c| c.logit.abs()).fold(0f32, f32::max);
            let mut case_worst = 0f64;
            for (a, b) in want.iter().zip(&got) {
                assert_eq!((a.start, a.end, a.label), (b.start, b.end, b.label));
                let d = (a.logit - b.logit).abs();
                assert!(
                    d < bound && d <= relative * scale,
                    "{words:?}: span {}..{} label {}: {} vs {}",
                    a.start,
                    a.end,
                    a.label,
                    a.logit,
                    b.logit
                );
                case_worst = case_worst.max((f64::from(a.logit) - f64::from(b.logit)).abs());
                worst = worst.max(d);
                largest = largest.max(a.logit.abs());
            }
            decoded_matches(&format!("{words:?}"), want, got, schema, case_worst, o.precision == Precision::Fastest);
        }
    }
    println!(
        "gliner on {} {} ({}): encoder rows: largest difference {row_worst:e}; largest logit difference from the \
         cpu encoder {worst:e}, of logits up to {largest:e}",
        execution.backend, execution.device, execution.precision
    );
}

/// A bundle of another family is refused by name.
#[test]
fn a_bert_bundle_is_not_a_gliner_encoder() {
    let e = Model::open_on(
        &root().join("testdata/tiny-bert-bundle"),
        &EncoderOptions::default(),
        config(),
        &heads(),
        &spm(),
        identity(),
    )
    .err()
    .unwrap();
    assert!(e.contains("not FAMILY_DEBERTA_V2"), "{e}");
}

/// Windows of several lengths as the rows of one run (#2915), on the
/// device TURBO_TEST_DEVICE names, against the same windows one a run:
/// every logit within the device bound. Two sessions each, so the second
/// is made on the device too. The annotator's cut of a document into runs
/// is held on the CPU (device_tests.rs).
///
/// The heads fixture's logits are small and every candidate is over the
/// threshold of 0, so which of two overlapping candidates the decode keeps
/// can turn on a difference far under the bound. The entities are
/// therefore held to what the logits allow: the run's entities are a
/// decode of the single windows' logits in which every candidate left out
/// lost to a kept one that overlaps it and scored no lower, within twice
/// the window's largest difference. Where no two overlapping candidates
/// are that close, that is the same entities exactly.
#[test]
fn a_run_of_windows_scores_as_one_window_a_run() {
    let o = options();
    let (bound, relative) = bounds(o.precision);
    let open = |max_batch| {
        let o = EncoderOptions { max_batch, ..o.clone() };
        Model::open_on(&bundle(), &o, config(), &heads(), &spm(), identity()).unwrap().with_sessions(2).unwrap()
    };
    let (alone, together) = (open(0), open(4));
    if let Some(b) = required() {
        assert_eq!(together.execution().expect("the backend table").backend, b);
    }
    assert_eq!((alone.batch_limit(), together.batch_limit()), (1, 4));
    assert_eq!(together.encoder_session_statuses().len(), 2);

    let schema =
        ExtractionSchema::new(vec!["person".into(), "location".into(), "date".into()], 0.0, Decode::Flat).unwrap();
    let text = "Alice visited Paris in May and Bob met Carol near Lake Geneva before the long winter .".repeat(40);
    let words: Vec<&str> = text.split_whitespace().collect();
    // The most words that fit the encoder's longest sequence, then windows
    // from that length down to a few words, so the rows of a run differ in
    // length and the last run is a part of one.
    let most = (1..=words.len()).rev().find(|&n| alone.pack(&words[..n], &schema).is_ok()).unwrap();
    let cuts = [
        (0, most),
        (5, most * 3 / 4),
        (11, most / 2),
        (3, most),
        (7, 9),
        (2, most - 1),
        (13, most / 3),
        (1, 4),
        (9, most),
        (4, most * 2 / 3),
    ];
    // A cut that starts later may hold fewer words in the same sequence.
    let pack = |&(at, n): &(usize, usize)| {
        (1..=n).rev().find_map(|n| alone.pack(&words[at..at + n], &schema).ok()).expect("a window that packs")
    };
    let packed: Vec<_> = cuts.iter().map(pack).collect();
    let lengths: std::collections::BTreeSet<_> = packed.iter().map(|p| p.ids.len()).collect();
    assert!(lengths.len() > 4, "windows of several lengths: {lengths:?}");
    assert!(packed.len() > 8 && packed.len() % 4 > 1, "{} windows: full runs and a part of one", packed.len());

    let single: Vec<_> = packed.iter().map(|p| alone.score_packed(p, &schema).unwrap()).collect();
    let run = together.score_batch(&packed.iter().collect::<Vec<_>>(), &schema).unwrap();
    assert_eq!(single.len(), run.len());
    // The logits first, so a failure of the entities below is read beside
    // the difference measured.
    let mut worst = Vec::with_capacity(single.len());
    for (w, (a, b)) in single.iter().zip(&run).enumerate() {
        assert_eq!(a.len(), b.len(), "window {w}");
        let scale = a.iter().map(|c| f64::from(c.logit.abs())).fold(0.0, f64::max);
        // In f64, where the difference of two f32 logits is exact.
        let mut d = 0f64;
        for (a, b) in a.iter().zip(b) {
            assert_eq!((a.start, a.end, a.label), (b.start, b.end, b.label), "window {w}");
            d = d.max((f64::from(a.logit) - f64::from(b.logit)).abs());
        }
        assert!(
            d < f64::from(bound) && d <= f64::from(relative) * scale,
            "window {w}: logits differ by {d:e}, of logits up to {scale:e}"
        );
        worst.push(d);
    }
    let largest = worst.iter().copied().fold(0.0, f64::max);
    println!("gliner windows, four a run against one a run: largest logit difference {largest:e}");

    let mut same = 0;
    for (w, ((a, b), &d)) in single.iter().zip(&run).zip(&worst).enumerate() {
        assert!(decode(b.clone(), &schema).len() > 1, "window {w}: entities to compare");
        if decoded_matches(&format!("window {w}"), a.clone(), b.clone(), &schema, d, true) {
            same += 1;
        }
    }
    println!(
        "gliner windows: the same entities in {same} of {} windows; in the others each candidate left out lost to \
         an entity over it within twice the window's logit difference",
        single.len()
    );
}
