//! The MultiCoNER v2 English peer records in
//! `records/peer-analysis-1521/` (#1521, #1606): each adds up over its
//! six coarse groups against one pinned gold, and the README states the
//! GLiNER row and the five-group comparison as the records hold them.
use std::path::PathBuf;

use serde_json::Value;

const GOLD_SHA256: &str = "200c831eebb31201c19894149a3b4a1bb0a1f3a2651af67811970c485822a498";
const PEERS: [(&str, &str); 3] = [("spacy", "spaCy"), ("stanza", "Stanza"), ("gliner", "GLiNER")];
const KINDS: [&str; 6] = ["CW", "GRP", "LOC", "MED", "PER", "PROD"];

fn read(name: &str) -> String {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("records/peer-analysis-1521");
    std::fs::read_to_string(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// The one system of a peer's record.
fn system(peer: &str) -> Value {
    let record: Value = serde_json::from_str(&read(&format!("{peer}-multiconer-en-test.json"))).unwrap();
    assert_eq!(record["gold_sha256"], GOLD_SHA256, "{peer}");
    assert_eq!((record["sentences"].as_u64(), record["tokens"].as_u64()), (Some(249_980), Some(3_773_671)), "{peer}");
    let systems = record["systems"].as_array().unwrap();
    assert_eq!(systems.len(), 1, "{peer}");
    systems[0].clone()
}

fn count(v: &Value, k: &str) -> u64 {
    v[k].as_u64().unwrap()
}

/// Exact-span F1 in percent from correct, selected and target counts.
fn f1(correct: u64, selected: u64, target: u64) -> f64 {
    if selected + target == 0 { 0.0 } else { 200.0 * correct as f64 / (selected + target) as f64 }
}

/// Correct, selected and target summed over the groups `keep` admits.
fn totals(system: &Value, keep: impl Fn(&str) -> bool) -> (u64, u64, u64) {
    let rows = system["per_type"].as_array().unwrap().iter().filter(|t| keep(t["kind"].as_str().unwrap()));
    rows.fold((0, 0, 0), |(c, s, t), r| (c + count(r, "correct"), s + count(r, "selected"), t + count(r, "target")))
}

#[test]
fn every_record_adds_up_over_its_groups_against_one_gold() {
    let first = system(PEERS[0].0);
    for (peer, _) in PEERS {
        let s = system(peer);
        let rows = s["per_type"].as_array().unwrap();
        let kinds: Vec<_> = rows.iter().map(|t| t["kind"].as_str().unwrap()).collect();
        assert_eq!(kinds, KINDS, "{peer}");
        for (row, theirs) in rows.iter().zip(first["per_type"].as_array().unwrap()) {
            assert_eq!(row["target"], theirs["target"], "{peer} {}: one gold, one target", row["kind"]);
            let score = row["score"].as_f64().unwrap();
            let want = f1(count(row, "correct"), count(row, "selected"), count(row, "target"));
            assert!((score - want).abs() < 1e-9, "{peer} {}: {score} is not {want}", row["kind"]);
        }
        let e = &s["entities"];
        assert_eq!(totals(&s, |_| true), (count(e, "correct"), count(e, "selected"), count(e, "target")), "{peer}");
        assert_eq!(count(e, "target"), 377_805, "{peer}");
        let (score, low, high) =
            (e["score"].as_f64().unwrap(), e["low"].as_f64().unwrap(), e["high"].as_f64().unwrap());
        assert!((score - f1(count(e, "correct"), count(e, "selected"), count(e, "target"))).abs() < 1e-9, "{peer}");
        assert!(low <= score && score <= high, "{peer}: {low} <= {score} <= {high}");
    }
}

#[test]
fn only_gliner_selects_med() {
    for (peer, _) in PEERS {
        let s = system(peer);
        let med = s["per_type"].as_array().unwrap().iter().find(|t| t["kind"] == "MED").unwrap();
        assert_eq!(count(med, "selected") > 0, peer == "gliner", "{peer}: MED selected {}", med["selected"]);
    }
}

#[test]
fn the_readme_states_the_gliner_row_and_the_five_group_comparison() {
    let text = read("README.md").split_whitespace().collect::<Vec<_>>().join(" ");
    let head = "- `gliner-multiconer-en-test.json`:";
    let bullet = text.split_once(head).expect("README has no GLiNER MultiCoNER bullet").1;
    let (bullet, after) =
        bullet.split_once("Because MED is reachable only for GLiNER").expect("no five-group paragraph");
    let comparison = after.split_once("Reading note:").unwrap().0;
    let g = system("gliner");
    let e = &g["entities"];
    let mut want = vec![format!(
        "Entities {:.2} F1 ({} correct of {} selected)",
        e["score"].as_f64().unwrap(),
        e["correct"],
        e["selected"]
    )];
    let row = |kind: &str| g["per_type"].as_array().unwrap().iter().find(|t| t["kind"] == kind).unwrap().clone();
    let score = |kind: &str| row(kind)["score"].as_f64().unwrap();
    want.push(format!("PER {:.2}", score("PER")));
    want.push(format!("LOC {:.2}", score("LOC")));
    want.push(format!(
        "MED {:.2} ({} correct of {} selected)",
        score("MED"),
        row("MED")["correct"],
        row("MED")["selected"]
    ));
    want.push(format!(
        "CW {:.2} ({} selected against {} gold)",
        score("CW"),
        row("CW")["selected"],
        row("CW")["target"]
    ));
    for w in want {
        assert!(bullet.contains(&w), "the GLiNER bullet lacks `{w}`");
    }
    for (peer, name) in PEERS {
        let (c, s, t) = totals(&system(peer), |k| k != "MED");
        let mut stated = format!("{:.2} for {name}", f1(c, s, t));
        if peer == "gliner" {
            stated.push_str(&format!(" ({c} correct of {s} selected against {t} gold)"));
        }
        assert!(comparison.contains(&stated), "the five-group paragraph lacks `{stated}`");
    }
}
