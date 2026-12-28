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

const ALL_SHARED: [&[&str]; 2] = [&SHARED, &HOLDOUT_SHARED];
const ALL_NAMES: [&[&str]; 6] = [&SHARED, &PEOPLE, &CITIES, &HOLDOUT_SHARED, &HOLDOUT_PEOPLE, &HOLDOUT_CITIES];

fn all_templates() -> impl Iterator<Item = &'static &'static str> {
    PERSON_SENTENCES.iter().chain(&CITY_SENTENCES).chain(&HOLDOUT_PERSON_SENTENCES).chain(&HOLDOUT_CITY_SENTENCES)
}

#[test]
fn the_lists_are_sorted_distinct_and_hold_no_name_of_the_memos_or_the_gate() {
    let gate = gate_words();
    for (_, name) in gate_sentences() {
        assert!(gate.contains(&name), "{name}");
    }
    for list in ALL_NAMES {
        assert!(list.windows(2).all(|w| w[0] < w[1]), "sorted and distinct: {list:?}");
        assert!(list.iter().all(|n| !MEMO_NAMES.contains(n)));
        assert!(list.iter().all(|n| !gate.contains(*n)), "a gate name in {list:?}");
    }
    // No name is in two lists.
    let mut seen = BTreeSet::new();
    for n in ALL_NAMES.iter().flat_map(|l| l.iter()) {
        assert!(seen.insert(*n), "{n} is in two lists");
    }
    let mut seen = BTreeSet::new();
    for t in all_templates() {
        assert!(seen.insert(*t), "{t} is in two lists");
    }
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
            let name = *ALL_NAMES.iter().flat_map(|l| l.iter()).find(|n| ***n == text[s..e]).expect("a listed name");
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
    let known = |w: &str| ALL_NAMES.iter().any(|l| l.contains(&w));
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
        for t in all_templates() {
            // The words after the name, as far as the next slot.
            let tail = t.rsplit('}').next().unwrap().trim_end_matches('.');
            assert!(tail.len() < 8 || !memo.contains(tail), "{file} has {tail:?}");
        }
    }
}

#[test]
fn no_gate_sentence_has_the_frame_of_a_template() {
    for (sentence, _) in gate_sentences() {
        for t in all_templates() {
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
    // The holdout is frozen: a change to its lists or to the generator
    // that alters it is a new holdout under a new file name, with its own
    // row in the README, never a rewrite of these files.
    let frozen = "the frozen holdout no longer matches its pinned lists and generator";
    assert_eq!(std::fs::read_to_string(dir.join(HOLDOUT_TEXT)).unwrap(), text, "{frozen}");
    assert_eq!(std::fs::read_to_string(dir.join(HOLDOUT_LABELS)).unwrap(), labels, "{frozen}");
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
fn adding_or_removing_an_entry_moves_no_other() {
    let parts = |list: &[&'static str]| list.iter().map(|e| (*e, Part::of(e))).collect::<Vec<_>>();
    let before = parts(&SHARED);
    let mut grown = vec!["Abbeville"];
    grown.extend(SHARED);
    let after = parts(&grown);
    assert_eq!(&after[1..], &before[..]);
    let shrunk = parts(&SHARED[1..]);
    assert_eq!(&shrunk[..], &before[1..]);
    // The holdout lists are constants of their own, so no edit of the
    // training and development lists reaches them.
    for list in ALL_SHARED {
        assert!(list.len() >= 3);
    }
}

#[test]
fn the_development_part_has_enough_of_each_kind() {
    let l = Lists::of(Part::Dev);
    assert!(l.shared.len() >= 3 && l.people.len() >= 2 && l.cities.len() >= 2);
    assert!(l.person_sentences.len() >= 4 && l.city_sentences.len() >= 4);
}

/// Lower-case words with every slot, and `name`, written as `{}`.
fn masked(sentence: &str, name: Option<&str>) -> Vec<String> {
    let mut s = sentence.to_lowercase().replace("{2}", "{}");
    if let Some(n) = name {
        s = s.replace(&n.to_lowercase(), "{}");
    }
    s.split_whitespace().map(|w| w.trim_matches(|c: char| ".,;:!?\"".contains(c)).to_owned()).collect()
}

/// Whether two word lists differ by at most one word changed, added or left out.
fn within_one_word(a: &[String], b: &[String]) -> bool {
    let head = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let (a, b) = (&a[head..], &b[head..]);
    let tail = a.iter().rev().zip(b.iter().rev()).take_while(|(x, y)| x == y).count();
    a.len() - tail <= 1 && b.len() - tail <= 1
}

#[test]
fn the_corpus_gets_only_its_own_parts() {
    let (train, dev) = documents().unwrap();
    for (part, count, got) in [(Part::Train, TRAIN_DOCUMENTS, &train), (Part::Dev, DEV_DOCUMENTS, &dev)] {
        let want = generate(part, count);
        assert_eq!(got.len(), want.len());
        for (row, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.words, to_sentence("check", row, w).unwrap().words, "{part:?} {row}");
        }
    }
    // No training or development document holds a holdout name.
    let holdout: BTreeSet<&str> =
        HOLDOUT_SHARED.iter().chain(&HOLDOUT_PEOPLE).chain(&HOLDOUT_CITIES).copied().collect();
    for s in train.iter().chain(&dev) {
        assert!(s.words.iter().all(|w| !holdout.contains(w.as_str())), "{:?}", s.words);
    }
}

#[test]
fn a_document_uses_only_the_sentences_of_its_part() {
    let tail = |t: &str| t.rsplit('}').next().unwrap().trim_end_matches('.').to_owned();
    let parts = [Part::Train, Part::Dev, Part::Holdout];
    for part in parts {
        let docs = generate(part, 6_000);
        for other in parts.into_iter().filter(|p| *p != part) {
            let l = Lists::of(other);
            for t in l.person_sentences.iter().chain(&l.city_sentences) {
                let t = tail(t);
                assert!(t.len() < 12 || docs.iter().all(|(d, _)| !d.contains(&t)), "{part:?} has {t:?} of {other:?}");
            }
        }
    }
}

#[test]
fn no_template_is_one_word_from_a_gate_sentence() {
    let mut near = Vec::new();
    for (sentence, name) in gate_sentences() {
        for t in all_templates() {
            if within_one_word(&masked(&sentence, Some(&name)), &masked(t, None)) {
                near.push((sentence.clone(), *t));
            }
        }
    }
    assert!(near.is_empty(), "{near:?}");
}

#[test]
fn no_two_parts_have_templates_one_word_apart() {
    let parts = [Part::Train, Part::Dev, Part::Holdout].map(Lists::of);
    let mut near = Vec::new();
    for (i, a) in parts.iter().enumerate() {
        for b in &parts[i + 1..] {
            for t in a.person_sentences.iter().chain(&a.city_sentences) {
                for u in b.person_sentences.iter().chain(&b.city_sentences) {
                    if within_one_word(&masked(t, None), &masked(u, None)) {
                        near.push((*t, *u));
                    }
                }
            }
        }
    }
    assert!(near.is_empty(), "{near:?}");
}

#[test]
fn no_memo_has_the_words_around_a_templates_name() {
    let mut found = Vec::new();
    for file in MEMOS {
        let memo = std::fs::read_to_string(human_eval().join(file)).unwrap().to_lowercase();
        let memo = memo.split_whitespace().collect::<Vec<_>>().join(" ");
        for t in all_templates() {
            let t = t.to_lowercase();
            let sides =
                [t.split('{').next().unwrap().trim(), t.rsplit('}').next().unwrap().trim_end_matches('.').trim()];
            for side in sides {
                if side.split_whitespace().count() >= 3 && memo.contains(side) {
                    found.push((file, side.to_owned()));
                }
            }
        }
    }
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn no_listed_name_is_a_scored_name_in_another_case() {
    let held: BTreeSet<String> =
        gate_words().iter().map(|w| w.to_lowercase()).chain(MEMO_NAMES.iter().map(|w| w.to_lowercase())).collect();
    for name in ALL_NAMES.iter().flat_map(|l| l.iter()) {
        assert!(name.split(|c: char| !c.is_alphabetic()).all(|w| !held.contains(&w.to_lowercase())), "{name}");
    }
}

#[test]
fn the_frozen_holdout_keeps_its_lists() {
    let frozen = "the holdout is frozen: a different holdout is a new file, not an edit of these lists";
    let shared = [
        "Abilene", "Adrian", "Alma", "Camden", "Chester", "Eugene", "Jasper", "Logan", "Lourdes", "Lowell", "Marietta",
        "Nelson", "Shelby", "Stanley", "Warren",
    ];
    assert_eq!(HOLDOUT_SHARED, shared, "{frozen}");
    assert_eq!(HOLDOUT_PEOPLE, ["Anika", "Hannah", "Mateo", "Rosa"], "{frozen}");
    assert_eq!(HOLDOUT_CITIES, ["Accra", "Hanoi", "Omaha", "Tampa"], "{frozen}");
    let templates: Vec<&str> = HOLDOUT_PERSON_SENTENCES.iter().chain(&HOLDOUT_CITY_SENTENCES).copied().collect();
    let digest = templates.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, t| {
        t.bytes().chain([0]).fold(h, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
    });
    assert_eq!(digest, 11_763_333_270_597_404_454, "{frozen}; templates {templates:?}");
}
