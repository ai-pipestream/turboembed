//! The checks of #2596 for a new Nemotron-PII head against the catalog
//! head (version 1): the 20 person and 22 city single sentences, the three
//! person-name memos, the frozen shared-name holdout, and class F1 on the
//! `Nemotron-PII` test split from the candidate's own training receipt.
//! Every failed check is listed; the run fails if any is.

use std::path::{Path, PathBuf};

use serde_json::Value;
use turbo_analysis::{Analyzer, Document};
use turbo_analysis_layers::Pii;

/// The kinds the holdout labels, in report order.
pub const HOLDOUT_KINDS: [&str; 2] = ["city", "first-name"];

/// The `Nemotron-PII` classes whose test F1 a candidate must keep.
pub const CLASSES: [&str; 4] = ["city", "company_name", "first_name", "last_name"];

/// Gold, found and correct spans of one kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub gold: usize,
    pub found: usize,
    pub correct: usize,
}

impl Counts {
    pub fn f1(self) -> f64 {
        if self.gold + self.found == 0 { 0.0 } else { 2.0 * self.correct as f64 / (self.gold + self.found) as f64 }
    }
}

fn human_eval() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../pii/tests/data/human-eval")
}

/// The holdout scores by exact span: strict, by exact kind; and with a
/// `last-name` answer counted as a person, as the person sentences and
/// the memos already count it. The checks use the second; both print.
pub struct Holdout {
    pub strict: [Counts; 2],
    pub person: [Counts; 2],
}

/// Scores the analyzer's mentions on the holdout, one document a line.
pub fn holdout(analyzer: &Analyzer, mode: &str) -> Holdout {
    let dir = human_eval();
    let text = std::fs::read_to_string(dir.join("shared-names-holdout.txt")).unwrap();
    let labels = std::fs::read_to_string(dir.join("labels-shared-names-holdout.tsv")).unwrap();
    let mut gold: Vec<(usize, usize, usize)> = Vec::new();
    for row in labels.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = row.split('\t').collect();
        let kind = HOLDOUT_KINDS.iter().position(|k| *k == f[3]).unwrap_or_else(|| panic!("kind in {row}"));
        let (start, end): (usize, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap());
        assert_eq!(&text[start..end], f[4], "{row}");
        gold.push((start, end, kind));
    }
    let mut counts = [Counts::default(); 2];
    for &(_, _, kind) in &gold {
        counts[kind].gold += 1;
    }
    let mut person = counts;
    let mut base = 0;
    for line in text.split_inclusive('\n') {
        let mut docs = vec![Document::new(line.trim_end_matches('\n'))];
        for r in analyzer.run(&mut docs) {
            r.unwrap();
        }
        let pii = docs[0].get::<Pii>().unwrap();
        for m in pii.mentions() {
            let Some(name) = pii.kind_name(m.kind) else { continue };
            let (start, end) = (base + m.span.start as usize, base + m.span.end as usize);
            if let Some(kind) = HOLDOUT_KINDS.iter().position(|h| *h == name) {
                counts[kind].found += 1;
                counts[kind].correct += usize::from(gold.contains(&(start, end, kind)));
            }
            let as_person = if name == "last-name" { "first-name" } else { name };
            if let Some(kind) = HOLDOUT_KINDS.iter().position(|h| *h == as_person) {
                person[kind].found += 1;
                person[kind].correct += usize::from(gold.contains(&(start, end, kind)));
            }
        }
        base += line.len();
    }
    let f1 = |c: [Counts; 2]| HOLDOUT_KINDS.iter().zip(c.map(Counts::f1)).collect::<Vec<_>>();
    println!("holdout ({mode}): strict {:?}, last-name as person {:?}", f1(counts), f1(person));
    Holdout { strict: counts, person }
}

/// The per-class test F1 in a `turbo-train-head` receipt of the
/// `Nemotron-PII` test split.
pub fn class_f1(path: &Path) -> [f64; 4] {
    let receipt: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let eval = &receipt["eval"];
    assert_eq!(eval["split"], "test", "{}: not a test-split receipt", path.display());
    let corpus = receipt["corpus"]["id"].as_str().unwrap_or_default();
    assert!(corpus.starts_with("nemotron-pii"), "{}: corpus {corpus:?}", path.display());
    CLASSES.map(|c| {
        eval["model"]["spans"]["per_type"][c]["f1"]
            .as_f64()
            .unwrap_or_else(|| panic!("{}: no F1 for {c}", path.display()))
    })
}

/// The temperature of a dev-split calibration record.
pub fn dev_temperature(path: &Path) -> f32 {
    let record: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(record["split"], "dev", "{}: calibration must come from dev", path.display());
    record["temperature"].as_f64().unwrap_or_else(|| panic!("{}: no temperature", path.display())) as f32
}

/// What one head read, for the checks.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// (head alone, with Places) of the 20 person sentences.
    pub people: (usize, usize),
    /// The same of the 22 city sentences.
    pub cities: (usize, usize),
    /// The same of the 8 reported city subjects.
    pub reported: (usize, usize),
    /// (false, missed) cities with Places on each memo.
    pub memos: [(usize, usize); 3],
    /// Holdout F1 with Places, by [`HOLDOUT_KINDS`], a `last-name` answer
    /// counted as a person.
    pub holdout: [f64; 2],
    /// The same, by exact kind; printed, not checked.
    pub holdout_strict: [f64; 2],
    /// Test F1 by [`CLASSES`].
    pub classes: [f64; 4],
}

/// The checks of #2596 that `candidate` fails against `catalog`.
pub fn failures(catalog: &Report, candidate: &Report) -> Vec<String> {
    let mut out = Vec::new();
    let mut check = |ok: bool, what: String| {
        if !ok {
            out.push(what);
        }
    };
    let (c, n) = (catalog, candidate);
    check(n.people.0 >= c.people.0, format!("person sentences, head alone: {} below {}", n.people.0, c.people.0));
    check(n.people.1 >= c.people.1, format!("person sentences, with Places: {} below {}", n.people.1, c.people.1));
    check(n.reported.1 >= 7, format!("reported city subjects with Places: {} of 8, at least 7", n.reported.1));
    check(n.cities.1 >= 20, format!("city sentences with Places: {} of 22, at least 20", n.cities.1));
    for (i, (old, new)) in c.memos.iter().zip(&n.memos).enumerate() {
        check(new.0 <= old.0, format!("memo {}: {} false cities, catalog {}", i + 1, new.0, old.0));
        check(new.1 <= old.1, format!("memo {}: {} missed cities, catalog {}", i + 1, new.1, old.1));
    }
    for (k, kind) in HOLDOUT_KINDS.iter().enumerate() {
        let (old, new) = (c.holdout[k], n.holdout[k]);
        check(new >= old, format!("holdout {kind} F1 with Places: {new:.4} below {old:.4}"));
    }
    for (k, class) in CLASSES.iter().enumerate() {
        let (old, new) = (c.classes[k], n.classes[k]);
        check(new >= old, format!("Nemotron-PII test {class} F1: {new:.4} below {old:.4}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The catalog and the v2 refit, as the training record and #2596 give them.
    fn recorded() -> (Report, Report) {
        let catalog = Report {
            people: (10, 10),
            cities: (4, 7),
            reported: (0, 0),
            memos: [(4, 0), (5, 0), (5, 0)],
            holdout: [0.5, 0.5],
            holdout_strict: [0.5, 0.5],
            classes: [0.7382, 0.5425, 0.9243, 0.8905],
        };
        let refit = Report {
            people: (9, 9),
            cities: (19, 20),
            reported: (6, 7),
            memos: [(4, 0), (3, 0), (4, 1)],
            holdout: [0.5, 0.5],
            holdout_strict: [0.5, 0.5],
            classes: [0.7287, 0.5111, 0.9258, 0.8872],
        };
        (catalog, refit)
    }

    #[test]
    fn the_held_refit_fails_on_people_memo_3_and_three_classes() {
        let (catalog, refit) = recorded();
        let f = failures(&catalog, &refit);
        let has = |s: &str| f.iter().any(|x| x.contains(s));
        assert!(has("person sentences, head alone") && has("person sentences, with Places"), "{f:?}");
        assert!(has("memo 3: 1 missed"), "{f:?}");
        assert!(has("test city F1") && has("test company_name F1") && has("test last_name F1"), "{f:?}");
        assert!(!has("first_name") && !has("memo 1") && !has("memo 2"), "{f:?}");
        assert_eq!(f.len(), 6, "{f:?}");
    }

    #[test]
    fn a_candidate_equal_to_the_catalog_with_the_city_gains_passes() {
        let (catalog, _) = recorded();
        let candidate = Report { cities: (19, 20), reported: (6, 7), ..catalog.clone() };
        assert_eq!(failures(&catalog, &candidate), Vec::<String>::new());
    }

    #[test]
    fn the_city_bars_are_fixed_not_relative() {
        let (catalog, _) = recorded();
        let candidate = Report { cities: (19, 19), reported: (6, 6), ..catalog.clone() };
        let f = failures(&catalog, &candidate);
        assert_eq!(f.len(), 2, "{f:?}");
    }

    #[test]
    fn a_holdout_drop_fails() {
        let (catalog, _) = recorded();
        let candidate = Report { cities: (19, 20), reported: (6, 7), holdout: [0.49, 0.5], ..catalog.clone() };
        assert_eq!(failures(&catalog, &candidate), vec!["holdout city F1 with Places: 0.4900 below 0.5000"]);
    }

    #[test]
    fn f1_of_counts() {
        assert_eq!(Counts { gold: 4, found: 4, correct: 2 }.f1(), 0.5);
        assert_eq!(Counts::default().f1(), 0.0);
    }
}
