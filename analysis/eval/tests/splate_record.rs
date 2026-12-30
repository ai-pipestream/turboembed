//! Check documentation against the committed trained receipt, and the
//! receipt writer against that record.
//!
//! The committed record is emitted directly by the writer: checkpoints
//! are named by source commit, bundles by manifest SHA-256, and the
//! run, cross-encoder, fit, ColBERT protocol and build settings are
//! recorded with the tables. The writer tests rebuild the archived
//! sets from the recipes and the record's own numbers and require the
//! writer to produce every field the archive holds except `run`,
//! `build` and the bundle digests, which name the writer run's own
//! invocation, compile settings and opened bundles; those are
//! checked for presence and form instead of value.
//!
//! The full-size record (docs/splate.md 5.4) goes through the same
//! checks, and is held to the original's settings: the same config,
//! checkpoints and adapter fit on the sets both hold, the potion bundle
//! the original opened, and pins for the three bundles made again.
use serde_json::Value;
use turbo::manifest::Model;
use turbo::sparse::SparseOptions;
use turbo_analysis::ModelRef;
use turbo_eval::splate::receipt::{self, PinnedBundle, ReceiptBundles, ReceiptRun};
use turbo_eval::splate::{TrainedConfig, TrainedProvenance};

const DOC: &str = include_str!("../../../docs/splate.md");
const RECORD: &str = include_str!("../records/splate-trained-913/splate-trained-913.json");
/// The full-size run of docs/splate.md 5.4: every recorded set whole.
const FULL: &str = include_str!("../records/splate-trained-913/splate-trained-913-full.json");
const PINS: &str = include_str!("../../pins/models.txt");

fn cells(line: &str) -> Vec<&str> {
    line.trim_matches('|').split('|').map(str::trim).collect()
}

fn arms(table: &Value) -> Vec<Vec<f64>> {
    table["markdown"]
        .as_str()
        .unwrap()
        .lines()
        .filter(|line| line.starts_with("| Arm ") && !line.starts_with("| Arm |"))
        .map(|line| cells(line)[1..].iter().map(|v| v.parse().unwrap()).collect())
        .collect()
}

/// Each set's summary table under `{title} `{set}`` matches the
/// record's tables: nDCG@10 / Recall@100 per depth and search p50 at
/// C=100.
fn summary_cells_match(record: &str, title: &str) {
    let record: Value = serde_json::from_str(record).unwrap();
    for set in record["sets"].as_array().unwrap() {
        let name = set["set"].as_str().unwrap();
        let heading = format!("{title} `{name}`");
        let section = DOC.split_once(&heading).unwrap().1.split("### ").next().unwrap();
        let summaries: Vec<_> =
            section.lines().filter(|s| s.starts_with("| Arm ") && !s.starts_with("| Arm |")).collect();
        assert_eq!(summaries.len(), 4);
        for (depth, table) in set["tables"].as_array().unwrap().iter().enumerate() {
            let rows = arms(table);
            assert_eq!(rows.len(), 4);
            for (arm, row) in rows.iter().enumerate() {
                let summary = cells(summaries[arm]);
                let metrics: Vec<f64> = summary[depth + 1].split('/').map(|s| s.trim().parse().unwrap()).collect();
                // Receipt columns: C, R@1, R@5, R@10, R@100, nDCG@10, ...
                assert_eq!(metrics, [row[5], row[4]], "{name}, arm {}, depth {depth}", arm + 1);
                if depth == 3 {
                    let ms: f64 = summary[5].trim_end_matches(" ms").parse().unwrap();
                    assert!((ms - row[9] / 1000.0).abs() <= 0.005, "{name}: search latency rounding");
                }
            }
        }
    }
}

#[test]
fn trained_summary_cells_match_the_original_record() {
    summary_cells_match(RECORD, "Trained run on");
}

#[test]
fn full_size_summary_cells_match_the_full_record() {
    summary_cells_match(FULL, "Full-size run on");
}

/// One line per set and metric where Arm 2 beats Arm 3 at some depth,
/// naming those depths, in the form the decision text must state.
fn arm_two_wins(record: &str) -> Vec<String> {
    let record: Value = serde_json::from_str(record).unwrap();
    let mut lines = Vec::new();
    for set in record["sets"].as_array().unwrap() {
        let name = set["set"].as_str().unwrap();
        for (metric, column) in [("nDCG@10", 5), ("Recall@100", 4)] {
            let winning_depths: Vec<_> = set["tables"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|table| {
                    let rows = arms(table);
                    rows[1][column] > rows[2][column]
                })
                .map(|table| format!("C={}", table["c"]))
                .collect();
            if !winning_depths.is_empty() {
                lines.push(format!("- `{name}` {metric}: Arm 2 leads at {}.", winning_depths.join(", ")));
            }
        }
    }
    lines
}

#[test]
fn decision_discloses_each_arm_two_quality_win() {
    let decision = DOC.split_once("### 5.3").unwrap().1.split_once("### 5.4").unwrap().0;
    for disclosure in arm_two_wins(RECORD) {
        assert!(decision.contains(&disclosure), "missing receipt evidence: {disclosure}");
    }
}

#[test]
fn the_full_size_section_lists_exactly_the_arm_two_wins() {
    let section = DOC.split_once("#### 5.4.4").unwrap().1;
    let stated: Vec<_> = section.lines().filter(|l| l.contains(": Arm 2 leads at ")).collect();
    assert_eq!(stated, arm_two_wins(FULL));
}

const SPARSE: &str = include_str!("../../../bundle/recipes/opensearch-neural-sparse-encoding-v1.json");
const COLBERT: &str = include_str!("../../../bundle/recipes/colbertv2.json");
const STATIC: &str = include_str!("../../../bundle/recipes/potion/potion-base-8M.json");
const CROSS_ENCODER: &str = include_str!("../../../bundle/recipes/ms-marco-minilm-l6-v2-rerank.json");

/// Fields the writer adds that the archived run did not capture.
const NEW_SET_FIELDS: [&str; 1] = ["bundles"];
const NEW_TOP_FIELDS: [&str; 2] = ["config", "build"];

fn model(recipe: &str) -> Model {
    let v: Value = serde_json::from_str(recipe).unwrap();
    serde_json::from_value(v["manifest"]["model"].clone()).unwrap()
}

fn pin(recipe: &str, digest: char) -> PinnedBundle {
    PinnedBundle::from_model(&model(recipe), &digest.to_string().repeat(64)).unwrap()
}

fn bundles() -> ReceiptBundles {
    ReceiptBundles {
        sparse: pin(SPARSE, 'a'),
        colbert: pin(COLBERT, 'b'),
        static_model: pin(STATIC, 'c'),
        cross_encoder: pin(CROSS_ENCODER, 'd'),
    }
}

/// What `encode_trained` returns for an archived set; the `ModelRef`s
/// carry the recipe revision, as the bundle's manifest does.
fn provenance(set: &Value) -> TrainedProvenance {
    let r = |recipe: &str| {
        let m = model(recipe);
        ModelRef { id: m.id, revision: m.revision, sha256: String::new() }
    };
    let n = |k: &str| set[k].as_u64().unwrap() as usize;
    TrainedProvenance {
        sparse_model: r(SPARSE),
        colbert_model: r(COLBERT),
        static_model: r(STATIC),
        token_dim: n("token_dim"),
        static_dim: n("static_dim"),
        vocab_size: n("vocab"),
        fit_docs_used: n("fit_docs"),
        fit_tokens: n("fit_tokens"),
        fit_terms: n("fit_terms"),
        fit_misaligned_docs: n("fit_misaligned_docs"),
        // The run's unrounded error; the writer keeps six places.
        fit_mse: set["fit_mse"].as_f64().unwrap() + 3.0e-8,
    }
}

fn tables(set: &Value) -> Vec<(usize, String)> {
    set["tables"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| (t["c"].as_u64().unwrap() as usize, t["markdown"].as_str().unwrap().to_owned()))
        .collect()
}

/// Every key of `archived` is in `written` with the same value, and
/// `written` holds no key beyond those and `new`.
fn covers(archived: &Value, written: &Value, new: &[&str], at: &str) {
    let (a, w) = (archived.as_object().unwrap(), written.as_object().unwrap());
    for (k, v) in a {
        // `run` and `build` name the writer run's own invocation and
        // compile settings, and the bundle digests name the bundles
        // that run opened (the test's are synthetic): presence is
        // required below, values are checked for form by the caller.
        if k == "sets" || k == "run" || k == "build" || k == "bundles" {
            continue;
        }
        assert_eq!(w.get(k), Some(v), "{at}: {k}");
    }
    for k in w.keys() {
        assert!(a.contains_key(k) || new.contains(&k.as_str()), "{at}: unexpected field {k}");
    }
    for k in new {
        assert!(w.contains_key(*k), "{at}: {k} missing");
    }
}

/// The writer, given an archived record's own numbers, writes every
/// field it holds but `run`, `build` and the bundle digests.
fn writer_reproduces(record: &str, rounds: usize) {
    let archived: Value = serde_json::from_str(record).unwrap();
    let pinned = bundles();
    let mut sets = Vec::new();
    for set in archived["sets"].as_array().unwrap() {
        let name = set["set"].as_str().unwrap();
        let docs = set["docs"].as_u64().unwrap() as usize;
        let queries = set["queries"].as_u64().unwrap() as usize;
        let written = receipt::set_record(name, docs, queries, &pinned, &provenance(set), &tables(set));
        covers(set, &written, &NEW_SET_FIELDS, name);
        assert_eq!(written["tables"], set["tables"], "{name}: tables");
        assert_eq!(written["bundles"]["colbert"], "b".repeat(64), "{name}: manifest digest");
        for (slot, digest) in set["bundles"].as_object().unwrap() {
            let digest = digest.as_str().unwrap();
            assert!(
                digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                "{name}: archived {slot} digest is not 64-digit lowercase hex: {digest}"
            );
        }
        sets.push(written);
    }
    let encoder = TrainedConfig::default();
    let doc_cut = SparseOptions { top_k: 64, floor: 0.05 };
    let query_cut = SparseOptions { top_k: 24, floor: 0.05 };
    let run = ReceiptRun {
        device: "cpu",
        rounds,
        cross_encoder_threads: 4,
        encoder: &encoder,
        doc_cut: &doc_cut,
        query_cut: &query_cut,
    };
    let written = receipt::record(&run, sets);
    covers(&archived, &written, &NEW_TOP_FIELDS, "record");
    let config = &written["config"];
    assert_eq!(config["max_doc_tokens"], 256);
    assert_eq!(config["max_query_tokens"], 64);
    assert_eq!(config["doc_cut"]["floor"], 0.05);
    assert_eq!(config["query_cut"]["top_k"], 24);
}

#[test]
fn the_writer_reproduces_every_archived_field_but_run_build_and_digests() {
    writer_reproduces(RECORD, 3);
}

#[test]
fn the_writer_reproduces_the_full_record_too() {
    writer_reproduces(FULL, 1);
}

#[test]
fn the_receipt_names_the_source_commit_not_the_recipe_revision() {
    for recipe in [SPARSE, COLBERT, STATIC, CROSS_ENCODER] {
        let m = model(recipe);
        let p = PinnedBundle::from_model(&m, "").unwrap();
        assert_eq!(p.pinned(), format!("{}@{}", m.id, m.source.commit));
        assert_ne!(p.commit, m.revision, "{}", m.id);
    }
}

#[test]
fn a_model_without_a_source_commit_is_refused() {
    let mut m = model(COLBERT);
    let upper = "c1e84128e85ef755c096a95bdb06b47793b13acf".to_ascii_uppercase();
    for bad in ["1", "", "c1e84128", &"g".repeat(40), &upper] {
        m.source.commit = bad.to_owned();
        let e = PinnedBundle::from_model(&m, "").unwrap_err();
        assert!(e.contains("40-digit lowercase hex commit"), "{bad}: {e}");
    }
}

#[test]
fn debug_writer_does_not_claim_a_release_run() {
    let encoder = TrainedConfig::default();
    let cut = SparseOptions { top_k: 1, floor: 0.0 };
    let run = ReceiptRun {
        device: "cpu",
        rounds: 1,
        cross_encoder_threads: 7,
        encoder: &encoder,
        doc_cut: &cut,
        query_cut: &cut,
    };
    let written = receipt::record(&run, Vec::new());
    assert!(!written["run"].as_str().unwrap().contains("--release"));
    assert_eq!(written["build"]["profile"], env!("TURBO_EVAL_PROFILE"));
    assert_eq!(written["build"]["opt_level"], env!("TURBO_EVAL_OPT_LEVEL"));
    assert_eq!(written["build"]["debug_info"], env!("TURBO_EVAL_DEBUG"));
    assert_eq!(written["build"]["debug_assertions"], cfg!(debug_assertions));
    assert_eq!(written["config"]["cross_encoder_threads"], 7);
}

#[test]
fn opened_bundle_provenance_has_the_actual_manifest_digest() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle");
    let bundle = turbo::bundle::Bundle::open(&dir).unwrap();
    let pinned = PinnedBundle::open(&dir).unwrap();
    assert_eq!(pinned.manifest_sha256, bundle.manifest_sha256);
    assert_eq!(pinned.commit, bundle.manifest.model.source.commit);
    assert_ne!(pinned.commit, bundle.manifest.model.revision);
}

/// Depth by arm by receipt column for one set of a record.
fn depths(set: &Value) -> Vec<Vec<Vec<f64>>> {
    set["tables"].as_array().unwrap().iter().map(arms).collect()
}

/// `n` with a comma between each group of three digits, as the docs
/// write counts.
fn grouped(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, d) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(d);
    }
    out
}

#[test]
fn the_full_record_reruns_the_original_settings_on_every_set_whole() {
    let (original, full): (Value, Value) = (serde_json::from_str(RECORD).unwrap(), serde_json::from_str(FULL).unwrap());
    let section = DOC.split_once("### 5.4").unwrap().1;
    assert_eq!(full["config"], original["config"]);
    assert_eq!((full["rounds"].as_u64(), full["device"].as_str()), (Some(1), Some("cpu")));
    assert!(section.contains("one round, CPU device"));
    let names: Vec<_> = full["sets"].as_array().unwrap().iter().map(|s| s["set"].as_str().unwrap()).collect();
    assert_eq!(names, ["scifact", "nfcorpus", "arguana"]);
    let first = &original["sets"][0];
    for set in full["sets"].as_array().unwrap() {
        let name = set["set"].as_str().unwrap();
        let (docs, queries) = (set["docs"].as_u64().unwrap(), set["queries"].as_u64().unwrap());
        let stated = format!("`{name}` ({} docs, {} queries)", grouped(docs), grouped(queries));
        assert!(section.contains(&stated), "5.4 lacks {stated}");
        for k in ["sparse", "colbert", "static", "cross_encoder", "token_dim", "static_dim", "vocab", "fit_docs"] {
            assert_eq!(set[k], first[k], "{name}: {k}");
        }
        assert_eq!(set["bundles"], full["sets"][0]["bundles"], "{name}: one bundle set for the whole run");
        let Some(old) = original["sets"].as_array().unwrap().iter().find(|s| s["set"] == set["set"]) else {
            continue;
        };
        // The rebuilt bundles fit the adapter exactly as the recorded ones did.
        for k in ["fit_mse", "fit_tokens", "fit_terms", "fit_misaligned_docs"] {
            assert_eq!(set[k], old[k], "{name}: {k}");
        }
        assert!(docs >= old["docs"].as_u64().unwrap() && queries > old["queries"].as_u64().unwrap(), "{name}");
    }
    let (new, old) = (&full["sets"][0]["bundles"], &first["bundles"]);
    assert_eq!(new["static"], old["static"], "the potion bundle is the recorded one");
    for slot in ["sparse", "colbert", "cross_encoder"] {
        let digest = new[slot].as_str().unwrap();
        assert_ne!(new[slot], old[slot], "{slot} was rebuilt");
        assert!(PINS.contains(&format!("blobs/sha256/{digest}")), "{slot} {digest} is not pinned");
        assert!(section.contains(&format!("`{}`", &digest[..8])), "5.4 does not name the {slot} bundle {digest}");
    }
}

#[test]
fn the_full_size_claims_hold_on_every_set() {
    let full: Value = serde_json::from_str(FULL).unwrap();
    let mut widest = 0.0f64;
    for set in full["sets"].as_array().unwrap() {
        let name = set["set"].as_str().unwrap();
        let depths = depths(set);
        // Receipt columns: C, R@1, R@5, R@10, R@100, nDCG@10, ...
        let c10 = &depths[0];
        assert!((0..4).filter(|&a| a != 2).all(|a| c10[2][5] > c10[a][5]), "{name}: Arm 3 leads nDCG@10 at C=10");
        for rows in &depths {
            assert!(rows[2][4] > rows[1][4], "{name} C={}: Arm 3 beats Arm 2 on Recall@100", rows[0][0]);
            assert!(rows[3][5] < rows[0][5] && rows[3][4] < rows[0][4], "{name} C={}: Arm 4 trails BM25", rows[0][0]);
            widest = widest.max(rows[1][5] - rows[2][5]);
        }
    }
    let stated = format!("by at most {widest:.4}");
    assert!(DOC.split_once("#### 5.4.4").unwrap().1.contains(&stated), "5.4.4 lacks `{stated}`");
}
