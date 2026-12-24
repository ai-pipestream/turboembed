use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use super::*;

/// The names of the memos that score the head, which stay held out.
const MEMO_NAMES: [&str; 15] = [
    "Paris", "Madison", "Columbus", "Salem", "Dayton", "Adelaide", "Raleigh", "Verona", "Kingston", "Milan", "Vienna",
    "Kobe", "Denton", "Windsor", "Irvine",
];

const MEMOS: [&str; 3] = ["places-person-names.txt", "places-person-names-2.txt", "places-person-names-3.txt"];

fn human_eval() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../analysis/pii/tests/data/human-eval")
}

/// The single sentences of the real-head gate and the name each scores,
/// read from the gate's source so a sentence added there is checked here.
fn gate_sentences() -> Vec<(String, String)> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../analysis/tagger/tests/pii_shared_name_sentences.rs");
    let source = std::fs::read_to_string(path).unwrap();
    let lines: Vec<(String, String)> = source
        .lines()
        .filter_map(|l| {
            let l = l.trim().strip_prefix("(\"")?.strip_suffix("\"),")?;
            let (sentence, name) = l.split_once("\", \"")?;
            Some((sentence.to_owned(), name.to_owned()))
        })
        .collect();
    assert_eq!(lines.len(), 42, "the gate's 20 person and 22 city sentences");
    lines
}

/// Every capitalized word of the gate sentences, which covers the names
/// they score and any other name in them.
fn gate_words() -> BTreeSet<String> {
    gate_sentences()
        .iter()
        .flat_map(|(s, _)| {
            s.split(|c: char| !c.is_alphabetic())
                .filter(|w| w.chars().next().is_some_and(char::is_uppercase))
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn the_lists_are_sorted_distinct_and_hold_no_name_of_the_memos_or_the_gate() {
    let gate = gate_words();
    for (_, name) in gate_sentences() {
        assert!(gate.contains(&name), "{name}");
    }
    for list in [&SHARED[..], &PEOPLE[..], &CITIES[..]] {
        assert!(list.windows(2).all(|w| w[0] < w[1]), "sorted and distinct: {list:?}");
        assert!(list.iter().all(|n| !MEMO_NAMES.contains(n)));
        assert!(list.iter().all(|n| !gate.contains(*n)), "a gate name in {list:?}");
    }
    assert!(SHARED.iter().all(|n| !PEOPLE.contains(n) && !CITIES.contains(n)));
    assert!(PEOPLE.iter().all(|n| !CITIES.contains(n)));
}

#[test]
fn each_part_has_names_and_templates_of_every_kind() {
    for part in [Part::Train, Part::Dev, Part::Holdout] {
        let l = Lists::of(part);
        assert!(l.shared.len() >= 3, "{part:?}: a document draws three shared names");
        for list in [&l.people, &l.cities, &l.person_sentences, &l.city_sentences] {
            assert!(!list.is_empty(), "{part:?}");
        }
        // Two-name templates need two names besides the pool.
        assert!(l.people.len() >= 2 && l.cities.len() >= 2, "{part:?}");
    }
}

/// The names of each kind in one part's documents, by label.
fn names_of(docs: &[Document]) -> (BTreeSet<&'static str>, BTreeSet<&'static str>) {
    let (mut people, mut cities) = (BTreeSet::new(), BTreeSet::new());
    for (text, names) in docs {
        for &(s, e, label) in names {
            let all = SHARED.iter().chain(&PEOPLE).chain(&CITIES);
            let name = *all.clone().find(|n| ***n == text[s..e]).expect("a listed name");
            if label == "city" {
                cities.insert(name)
            } else {
                people.insert(name)
            };
        }
    }
    (people, cities)
}

#[test]
fn the_parts_share_no_name_and_every_shared_name_stands_in_both_roles() {
    let counts = [(Part::Train, TRAIN_DOCUMENTS), (Part::Dev, DEV_DOCUMENTS), (Part::Holdout, HOLDOUT_DOCUMENTS)];
    let mut seen: Vec<BTreeSet<&str>> = Vec::new();
    for (part, count) in counts {
        let docs = generate(part, count);
        let (people, cities) = names_of(&docs);
        let l = Lists::of(part);
        let own: BTreeSet<&str> = l.shared.iter().chain(&l.people).chain(&l.cities).copied().collect();
        let used: BTreeSet<&str> = people.union(&cities).copied().collect();
        assert!(used.is_subset(&own), "{part:?} uses a name of another part");
        assert!(l.shared.iter().all(|n| people.contains(n) && cities.contains(n)), "{part:?}");
        for earlier in &seen {
            assert!(earlier.is_disjoint(&used));
        }
        seen.push(used);
    }
}

#[test]
fn the_parts_share_no_template() {
    let parts = [Part::Train, Part::Dev, Part::Holdout].map(Lists::of);
    for (i, a) in parts.iter().enumerate() {
        for b in &parts[i + 1..] {
            for t in a.person_sentences.iter().chain(&a.city_sentences) {
                assert!(!b.person_sentences.contains(t) && !b.city_sentences.contains(t), "{t}");
            }
        }
    }
}

#[test]
fn every_name_is_labelled_and_nothing_else_is() {
    let (train, dev) = documents().unwrap();
    assert_eq!((train.len(), dev.len()), (TRAIN_DOCUMENTS, DEV_DOCUMENTS));
    let known = |w: &str| SHARED.contains(&w) || PEOPLE.contains(&w) || CITIES.contains(&w);
    let (mut person, mut city) = (0usize, 0usize);
    for s in train.iter().chain(&dev) {
        assert_eq!(s.words.len(), s.labels.len());
        for (w, l) in s.words.iter().zip(&s.labels) {
            match l.as_str() {
                "B-first_name" => person += 1,
                "B-city" => city += 1,
                "O" => assert!(!known(w), "an unlabelled name {w} in {:?}", s.words),
                other => panic!("label {other}"),
            }
            assert_eq!(l != "O", known(w), "{w} in {:?}", s.words);
        }
    }
    // The roles are of like size.
    assert!(person.abs_diff(city) * 5 < person + city, "{person} people, {city} cities");
}

#[test]
fn the_documents_are_the_same_on_every_run_and_differ_between_splits() {
    let (train, dev) = documents().unwrap();
    let (again, _) = documents().unwrap();
    assert_eq!(train[0].words, again[0].words);
    assert_eq!(train[TRAIN_DOCUMENTS - 1].words, again[TRAIN_DOCUMENTS - 1].words);
    assert_ne!(train[0].words, dev[0].words);
}

#[test]
fn no_sentence_of_the_memos_is_a_template() {
    for file in MEMOS {
        let memo = std::fs::read_to_string(human_eval().join(file)).unwrap().replace('\n', " ");
        for t in PERSON_SENTENCES.iter().chain(&CITY_SENTENCES) {
            // The words after the name, as far as the next slot.
            let tail = t.rsplit('}').next().unwrap().trim_end_matches('.');
            assert!(tail.len() < 8 || !memo.contains(tail), "{file} has {tail:?}");
        }
    }
}

#[test]
fn no_gate_sentence_has_the_frame_of_a_template() {
    for (sentence, _) in gate_sentences() {
        for t in PERSON_SENTENCES.iter().chain(&CITY_SENTENCES) {
            // The words before the first slot and after the last one.
            let (head, rest) = t.split_once('{').unwrap();
            let tail = rest.rsplit('}').next().unwrap();
            assert!(!(sentence.starts_with(head) && sentence.ends_with(tail)), "{sentence:?} fits {t:?}");
        }
    }
}

#[test]
fn the_checked_in_holdout_is_the_generated_one() {
    let (text, labels) = holdout_files();
    let dir = human_eval();
    let hint = "regenerate with `cargo test -p turbo-trainer-recipes write_the_holdout -- --ignored`";
    assert_eq!(std::fs::read_to_string(dir.join(HOLDOUT_TEXT)).unwrap(), text, "{hint}");
    assert_eq!(std::fs::read_to_string(dir.join(HOLDOUT_LABELS)).unwrap(), labels, "{hint}");
    let rows = labels.lines().skip(1).count();
    let spans: usize = generate(Part::Holdout, HOLDOUT_DOCUMENTS).iter().map(|(_, n)| n.len()).sum();
    assert_eq!(rows, spans);
    for row in labels.lines().skip(1) {
        let f: Vec<&str> = row.split('\t').collect();
        let (s, e): (usize, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap());
        assert_eq!(&text[s..e], f[4], "{row}");
    }
}

#[test]
#[ignore = "writes the holdout files; run after a deliberate change to the lists"]
fn write_the_holdout() {
    let (text, labels) = holdout_files();
    let dir = human_eval();
    std::fs::write(dir.join(HOLDOUT_TEXT), text).unwrap();
    std::fs::write(dir.join(HOLDOUT_LABELS), labels).unwrap();
}
