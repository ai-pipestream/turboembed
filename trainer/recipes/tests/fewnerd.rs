//! The Few-NERD reader on an authored file in the mirror's layout.
//!
//! `tests/data/fewnerd/supervised/train-00000-of-00001.parquet` was
//! written by pyarrow 27.0.0, with the mirror's columns:
//!
//! ```text
//! import sys
//! import pyarrow as pa, pyarrow.parquet as pq
//! rows = [
//!     (["Tom", "Hanks", "starred", "."], [50, 50, 0, 0]),
//!     (["Paris", "is", "big"], [21, 0, 0]),
//!     (["Alien", "was", "a", "film"], [2, 0, 0, 0]),
//!     (["Curie", "worked", "in", "Paris"], [56, 0, 0, 21]),
//!     (["Bob", "met", "IBM", "and", "Apple"], [54, 0, 28, 0, 28]),
//!     (["Spielberg", "Hanks"], [53, 50]),
//!     (["Nike", "Air"], [62, 62]),
//! ]
//! coarse = lambda t: [0 if x == 0 else 1 for x in t]
//! table = pa.table({
//!     "id": pa.array([str(i) for i in range(len(rows))], pa.string()),
//!     "tokens": pa.array([r[0] for r in rows], pa.list_(pa.string())),
//!     "ner_tags": pa.array([coarse(r[1]) for r in rows], pa.list_(pa.int64())),
//!     "fine_ner_tags": pa.array([r[1] for r in rows], pa.list_(pa.int64())),
//! })
//! pq.write_table(table, sys.argv[1], compression="snappy")
//! ```
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use turbo::manifest::LicenseClass;
use turbo_trainer_recipes::fewnerd::{FINE, RULES, Read, TYPES, excluded, label, read, sentence};
use turbo_trainer_recipes::open_span::{entity_types, read_open_span_corpus};
use turbo_trainer_recipes::{corpora, fixed_entity_types, multiconer, read_corpus, wnut17};

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fewnerd")
}

fn records() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("records")
}

fn guidelines(name: &str) -> BTreeMap<String, String> {
    serde_json::from_slice(&std::fs::read(records().join(name)).unwrap()).unwrap()
}

#[test]
fn every_fine_type_is_removed_mapped_or_left_out_by_name() {
    assert_eq!(FINE[0], "O");
    let mut left_out = Vec::new();
    for f in &FINE[1..] {
        assert!(!(excluded(f).is_some() && label(f).is_some()), "{f} is both removed and mapped");
        if excluded(f).is_none() && label(f).is_none() {
            left_out.push(*f);
        }
    }
    assert_eq!(
        left_out,
        [
            "event-other",
            "organization-other",
            "organization-showorganization",
            "other-biologything",
            "other-livingthing",
            "other-medical",
            "person-other"
        ]
    );
    let removed: Vec<&str> = FINE.iter().copied().filter(|f| excluded(f).is_some()).collect();
    assert_eq!(removed.iter().filter(|f| f.starts_with("location-")).count(), 7);
    assert_eq!(removed.iter().filter(|f| f.starts_with("building-")).count(), 8);
    let rest: Vec<&str> =
        removed.into_iter().filter(|f| !f.starts_with("location-") && !f.starts_with("building-")).collect();
    assert_eq!(
        rest,
        [
            "art-broadcastprogram",
            "art-film",
            "art-other",
            "art-painting",
            "person-scholar",
            "product-game",
            "product-other"
        ]
    );
    assert_eq!(RULES, ["location", "VisualWork", "Scientist", "Clothing"]);
}

#[test]
fn the_labels_are_current_ones_or_new_ones_with_guidelines() {
    let mapped: BTreeSet<&str> = FINE.iter().filter_map(|f| label(f)).collect();
    let types: BTreeSet<&str> = TYPES.iter().copied().collect();
    assert_eq!(mapped, types);
    assert_eq!(types.len(), TYPES.len());
    assert!(TYPES.len() <= turbo_gliner::MAX_LABELS);
    assert_eq!(fixed_entity_types("fewnerd"), Some(&TYPES[..]));
    assert!(corpora().iter().any(|c| c == "fewnerd"));
    let current = guidelines("open-span-guidelines-v1.json");
    let with_new = guidelines("open-span-guidelines-fewnerd-v1.json");
    // The new file is the current one plus one guideline for each new label.
    for (k, v) in &current {
        assert_eq!(with_new.get(k), Some(v), "{k}");
    }
    let held = ["location", "VisualWork", "Scientist", "Clothing"];
    let known: BTreeSet<&str> =
        multiconer::COARSE.iter().flat_map(|(_, fine)| fine.iter().copied()).chain(wnut17::TYPES).collect();
    for t in TYPES {
        assert!(!held.contains(&t), "{t} is a held-out kind");
        if known.contains(t) {
            assert!(current.contains_key(t), "{t} has a current guideline");
        } else {
            assert!(!current.contains_key(t), "{t} is new");
            assert!(with_new[t].starts_with(&format!("{}: ", t.replace('-', " "))), "{t}: {}", with_new[t]);
        }
    }
    let new: BTreeSet<&str> = with_new.keys().filter(|k| !current.contains_key(*k)).map(String::as_str).collect();
    assert_eq!(new, types.iter().copied().filter(|t| !known.contains(t)).collect());
}

#[test]
fn reads_the_authored_file() {
    let corpus = read_corpus("fewnerd", &data(), true).unwrap();
    assert!(!corpus.record.recorded);
    assert_eq!(corpus.record.class().unwrap(), LicenseClass::ShareAlike);
    assert_eq!(corpus.record.files[0].path, "supervised/train-00000-of-00001.parquet");
    assert_eq!(corpus.record.train.sentences, 3);
    assert_eq!(corpus.record.skipped, 4);
    assert!(
        corpus.record.split.contains(
            "4 of 7 sentences removed for a span of a held-out kind: location 2, VisualWork 1, Scientist 1, Clothing 1"
        ),
        "{}",
        corpus.record.split
    );
    assert!(corpus.splits.dev.is_empty() && corpus.splits.test.is_empty());
    let labels: Vec<Vec<&str>> =
        corpus.splits.train.iter().map(|s| s.labels.iter().map(String::as_str).collect()).collect();
    assert_eq!(
        labels,
        [
            vec!["B-Artist", "I-Artist", "O", "O"],
            vec!["O", "O", "B-corporation", "O", "B-corporation"],
            vec!["B-Artist", "B-Artist"],
        ]
    );
    let open = read_open_span_corpus("fewnerd", &data(), true).unwrap();
    assert_eq!(entity_types(&open).unwrap(), TYPES);
    let e = read(&data(), false).unwrap_err().to_string();
    assert!(e.contains("not the recorded release"), "{e}");
}

#[test]
fn malformed_sentences_are_refused_by_row() {
    let w = |v: &[&str]| v.iter().map(|x| (*x).to_owned()).collect::<Vec<_>>();
    let path = "supervised/train-00000-of-00001.parquet: row 3:";
    for (words, tags, why) in [
        (w(&["a", "b"]), vec![0], "2 tokens and 1 tags"),
        (w(&[]), vec![], "0 tokens and 0 tags"),
        (w(&["a", ""]), vec![0, 0], "an empty token"),
        (w(&["a"]), vec![67], "tag 67"),
        (w(&["a"]), vec![-1], "tag -1"),
    ] {
        let e = sentence(3, words, &tags).unwrap_err().to_string();
        assert_eq!(e, format!("{path} {why}"));
    }
    let r = sentence(0, w(&["Hanks", "Paris"]), &[50, 21]).unwrap();
    assert_eq!(r, Read::Removed(vec!["location"]));
}

/// The pinned file, from a local copy of the mirror folder named by
/// `TURBO_FEWNERD_DIR`.
#[test]
#[ignore = "needs the Few-NERD train file"]
fn the_release_file_matches_its_pin() {
    let dir = PathBuf::from(std::env::var("TURBO_FEWNERD_DIR").expect("TURBO_FEWNERD_DIR"));
    let corpus = read(&dir, false).unwrap();
    assert!(corpus.record.recorded);
    assert_eq!((corpus.record.train.sentences, corpus.record.skipped), (70_006, 61_761));
    let found: BTreeSet<String> = corpus
        .splits
        .train
        .iter()
        .flat_map(|s| s.labels.iter().filter_map(|l| l.strip_prefix("B-")))
        .map(str::to_owned)
        .collect();
    assert_eq!(found, TYPES.iter().map(|t| (*t).to_owned()).collect());
}
