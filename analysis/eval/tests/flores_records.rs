//! The FLORES+ devtest language records of #1606 and what the
//! peer-analysis README says about them. The gold and prediction files
//! are never committed (CC BY-SA 4.0, evaluation only), so this holds the
//! records to themselves and to the README: every system's count is the
//! sum of its per-language counts over the same 73 codes of 1012 texts,
//! its score is that count over the texts, inside its interval, and the
//! README gives each gold digest, score, count, interval and weakest code
//! as the record holds them.

use std::path::Path;

use serde_json::Value;

/// Each record and the gold file it scores.
const RECORDS: [(&str, &str); 2] = [
    ("language-flores-plus-devtest.json", "flores-plus-devtest-73.tsv"),
    ("language-flores-plus-devtest-short.json", "flores-plus-devtest-73-short.tsv"),
];

/// The rows, in record order: the two peers and our closed-set baseline.
const SYSTEMS: [&str; 3] = ["lingua-2.2.0", "glotlid-3", "turbo-script-fallback"];

const CODES: usize = 73;
const PER_CODE: u64 = 1012;

fn read(name: &str) -> String {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("records/peer-analysis-1521").join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

fn count(v: &Value) -> u64 {
    v.as_u64().unwrap_or_else(|| panic!("not a count: {v}"))
}

/// The README with every run of whitespace as one space, so a figure the
/// text wraps across lines still matches.
fn readme() -> String {
    read("README.md").split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The README's bullet for record `file`: from its name to the next
/// record's bullet or the image ids after the last one, so each figure is
/// looked for in the paragraph about its own record.
fn paragraph<'a>(text: &'a str, file: &str) -> &'a str {
    let head = format!("- `{file}`:");
    let start = text.find(&head).unwrap_or_else(|| panic!("README has no bullet for {file}"));
    let rest = &text[start + head.len()..];
    let end = [rest.find("- `language-"), rest.find("Local image ids")].into_iter().flatten().min();
    &rest[..end.unwrap_or_else(|| panic!("the bullet for {file} has no end"))]
}

#[test]
fn each_record_adds_up_over_its_codes() {
    for (file, gold) in RECORDS {
        let r: Value = serde_json::from_str(&read(file)).unwrap();
        assert_eq!(r["gold_file"], gold, "{file}");
        let texts = count(&r["texts"]);
        assert_eq!(texts, CODES as u64 * PER_CODE, "{file}");
        let codes: Vec<&str> = r["languages"].as_array().unwrap().iter().map(|c| c.as_str().unwrap()).collect();
        assert_eq!(codes.len(), CODES, "{file}");
        assert!(codes.windows(2).all(|w| w[0] < w[1]), "{file}: codes sorted and distinct");
        let systems = r["systems"].as_array().unwrap();
        let names: Vec<&str> = systems.iter().map(|s| s["system"].as_str().unwrap()).collect();
        assert_eq!(names, SYSTEMS, "{file}");
        for s in systems {
            let name = s["system"].as_str().unwrap();
            let per = s["per_language"].as_array().unwrap();
            let per_codes: Vec<&str> = per.iter().map(|p| p["code"].as_str().unwrap()).collect();
            assert_eq!(per_codes, codes, "{file} {name}");
            assert!(per.iter().all(|p| count(&p["total"]) == PER_CODE), "{file} {name}");
            let l = &s["language"];
            let correct = count(&l["correct"]);
            assert_eq!(per.iter().map(|p| count(&p["correct"])).sum::<u64>(), correct, "{file} {name}");
            assert_eq!((count(&l["selected"]), count(&l["target"])), (texts, texts), "{file} {name}");
            let score = num(&l["score"]);
            assert!((score - 100.0 * correct as f64 / texts as f64).abs() < 1e-9, "{file} {name}");
            assert!(num(&l["low"]) <= score && score <= num(&l["high"]), "{file} {name}");
        }
    }
}

#[test]
fn the_readme_states_each_record_as_it_is() {
    let all = readme();
    for (file, _) in RECORDS {
        let r: Value = serde_json::from_str(&read(file)).unwrap();
        let text = paragraph(&all, file);
        let sha = r["gold_sha256"].as_str().unwrap();
        assert!(text.contains(sha), "{file}: gold SHA-256 {sha} is not in its README bullet");
        for s in r["systems"].as_array().unwrap() {
            let l = &s["language"];
            let row = format!("{:.2} ({}", num(&l["score"]), count(&l["correct"]));
            assert!(text.contains(&row), "{file} {}: README lacks `{row}`", s["system"]);
            let interval = format!("{:.2} to {:.2}", num(&l["low"]), num(&l["high"]));
            assert!(text.contains(&interval), "{file} {}: README lacks `{interval}`", s["system"]);
        }
    }
}

#[test]
fn the_readme_names_the_peers_weakest_codes_on_full_texts() {
    let all = readme();
    let text = paragraph(&all, RECORDS[0].0);
    let r: Value = serde_json::from_str(&read(RECORDS[0].0)).unwrap();
    for s in &r["systems"].as_array().unwrap()[..2] {
        let mut per: Vec<&Value> = s["per_language"].as_array().unwrap().iter().collect();
        per.sort_by(|a, b| num(&a["score"]).total_cmp(&num(&b["score"])));
        for p in &per[..3] {
            let named = format!("`{}` {:.2}", p["code"].as_str().unwrap(), num(&p["score"]));
            assert!(text.contains(&named), "{}: README lacks `{named}`", s["system"]);
        }
    }
}
