//! #2398 and #2410 with the trained head: single sentences on names a
//! person and a city share, the name once a person and once a city.
//! Gate the catalog head and the unreleased refit at their measured quality,
//! then compare the eight city subjects from #2410 and all three person memos.
//! Set TURBO_NEMOTRON_PII_BUNDLE (catalog) and TURBO_NEMOTRON_PII_REFIT_BUNDLE
//! (refit). Both must name the exact bundles measured in the training record.
//! Run each at its own recorded calibration, not one shared temperature.
//!
//! `candidate_checks` (#2596) runs every check a new candidate must pass
//! against the catalog head; see `pii_candidate.rs` in `common`.

#[path = "common/pii_candidate.rs"]
mod pii_candidate;
#[path = "common/pii_memo.rs"]
mod pii_memo;

use std::path::{Path, PathBuf};

use turbo_analysis::{Analyzer, Document, Layer};
use turbo_analysis_embed::EncoderOptions;
use turbo_analysis_layers::{Pii, PiiCandidates};
use turbo_pii::{Pack, PiiDetector};
use turbo_tagger::{NEMOTRON_PII_TEMPERATURE, PiiTagger};
use turbo_tokenize::SimpleTokenizer;

/// Sentences that mean a person, and the name.
const PEOPLE: [(&str, &str); 20] = [
    ("Paris won the race on Saturday.", "Paris"),
    ("Columbus drove home after the shift.", "Columbus"),
    ("They called Salem twice before lunch.", "Salem"),
    ("Austin finished the report early.", "Austin"),
    ("Florence baked a cake for the office.", "Florence"),
    ("Sofia missed the bus this morning.", "Sofia"),
    ("Charlotte forgot her keys again.", "Charlotte"),
    ("Victoria was promoted in March.", "Victoria"),
    ("Sydney plays the cello.", "Sydney"),
    ("Orlando is on leave until Friday.", "Orlando"),
    ("I had lunch with Austin yesterday.", "Austin"),
    ("Dallas and Houston both passed the exam.", "Dallas"),
    ("Denver is late again.", "Denver"),
    ("Phoenix called in sick.", "Phoenix"),
    ("Savannah wants the day off.", "Savannah"),
    ("Please send the form to Madison by noon.", "Madison"),
    ("Dayton answered the phone.", "Dayton"),
    ("Milan lost his badge.", "Milan"),
    ("Valencia will cover the late shift.", "Valencia"),
    ("My manager is Santiago.", "Santiago"),
];

/// Sentences that mean a city, and the name.
const REPORTED: [(&str, &str); 8] = [
    ("Paris is lovely in the spring.", "Paris"),
    ("Madison passed a new zoning rule.", "Madison"),
    ("Salem is where the old office was.", "Salem"),
    ("Milan has two football clubs.", "Milan"),
    ("Victoria lies on the southern tip of the island.", "Victoria"),
    ("Austin has grown quickly over the past decade.", "Austin"),
    ("Sydney hosted the games in 2000.", "Sydney"),
    ("Orlando draws millions of tourists.", "Orlando"),
];

/// The other city cases in the original 22-sentence evaluation.
const OTHER: [(&str, &str); 14] = [
    ("Columbus hosts the fair every August.", "Columbus"),
    ("Salem voted on the measure last week.", "Salem"),
    ("Charlotte is a banking hub.", "Charlotte"),
    ("Sofia was founded thousands of years ago.", "Sofia"),
    ("We visited Florence last summer.", "Florence"),
    ("Dallas and Houston are four hours apart.", "Houston"),
    ("Denver sits a mile above sea level.", "Denver"),
    ("Dayton built the first airplanes.", "Dayton"),
    ("They left Salem at dawn.", "Salem"),
    ("Phoenix reached 115 degrees.", "Phoenix"),
    ("We saw Columbus from the plane.", "Columbus"),
    ("The Dayton office still holds the files.", "Dayton"),
    ("Valencia floods most winters.", "Valencia"),
    ("The flight to Santiago was delayed.", "Santiago"),
];

/// How many of `sentences` get a `wanted` reading on their name: from
/// the head alone as its likeliest candidate, and as a mention of the
/// head with the Places pack.
fn count(tagger: &Analyzer, with_rules: &Analyzer, sentences: &[(&str, &str)], wanted: &[&str]) -> (usize, usize) {
    let (mut head, mut both) = (0, 0);
    for &(text, name) in sentences {
        let at = text.find(name).unwrap() as u32;
        let on_name = |start: u32, end: u32| start == at && end == at + name.len() as u32;
        let mut docs = vec![Document::new(text)];
        for r in tagger.run(&mut docs) {
            r.unwrap();
        }
        let candidates = docs[0].get::<PiiCandidates>().unwrap();
        let mut scored: Vec<(f32, &str)> = candidates
            .candidates()
            .filter(|c| on_name(c.span.start, c.span.end))
            .filter_map(|c| Some((c.score?.value, candidates.kind_name(c.kind)?)))
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut docs = vec![Document::new(text)];
        for r in with_rules.run(&mut docs) {
            r.unwrap();
        }
        let pii = docs[0].get::<Pii>().unwrap();
        pii.check().unwrap();
        let mentions: Vec<&str> = pii
            .mentions()
            .filter(|m| on_name(m.span.start, m.span.end))
            .filter_map(|m| pii.kind_name(m.kind))
            .collect();
        let right_head = scored.first().is_some_and(|&(p, k)| p >= 0.5 && wanted.contains(&k));
        let right_both = mentions.len() == 1 && wanted.contains(&mentions[0]);
        head += usize::from(right_head);
        both += usize::from(right_both);
        println!(
            "  {} {} {text:<52} head {scored:?} with rules {mentions:?}",
            u8::from(right_head),
            u8::from(right_both)
        );
    }
    (head, both)
}

// Dev-only calibration in the #2398 refit receipt. The unshipped v2
// bundle does not contain a temperature; set it explicitly in this evaluation.
const REFIT_TEMPERATURE: f32 = 1.080_714_2;

const MEMOS: [(&str, &str, usize); 3] = [
    ("places-person-names.txt", "labels-places-person.tsv", 13),
    ("places-person-names-2.txt", "labels-places-person-2.tsv", 8),
    ("places-person-names-3.txt", "labels-places-person-3.tsv", 8),
];

/// What one bundle read on one memo.
#[derive(Clone, Debug, Default)]
struct MemoScore {
    false_cities: usize,
    missed: usize,
    /// Missed city uses that no `city` candidate covers either.
    unread: Vec<String>,
}

type MemoErrors = [MemoScore; 3];

fn memo_errors(analyzer: &Analyzer, mode: &str) -> MemoErrors {
    MEMOS.map(|(file, labels, expected_gold)| {
        let memo = pii_memo::read(analyzer, file, labels);
        assert_eq!(memo.gold_count, expected_gold, "{file}: the held-out gold changed");
        let score = MemoScore { false_cities: memo.false_cities.len(), missed: memo.missed.len(), unread: memo.unread };
        println!(
            "{file} ({mode}): {} true, {} false, {} missed, no city candidate for {:?}",
            expected_gold - score.missed,
            score.false_cities,
            score.missed,
            score.unread
        );
        score
    })
}

/// The #2410 memo gate on the with-Places run of memos 1 and 2. Both bundles
/// must keep every city reading, the catalog must stay within its recorded
/// errors, and the refit must not regress against it. Memo 3 and the
/// head-only run are printed only.
fn memo_gate(catalog: &MemoErrors, refit: &MemoErrors) {
    for (who, scores) in [("catalog", catalog), ("refit", refit)] {
        for (i, s) in scores[..2].iter().enumerate() {
            assert!(s.unread.is_empty(), "{who} {}: lost city readings {:?}", MEMOS[i].0, s.unread);
        }
    }
    for (i, (old, new)) in catalog[..2].iter().zip(&refit[..2]).enumerate() {
        let (old, new) = ((old.false_cities, old.missed), (new.false_cities, new.missed));
        assert!(old.0 <= [4, 5][i] && old.1 == 0, "catalog memo {} exceeded its measured errors: {old:?}", i + 1);
        assert!(new.0 <= old.0 && new.1 <= old.1, "memo {} regressed: (false, missed) {old:?} -> {new:?}", i + 1);
        assert!(new.0 <= [4, 3][i] && new.1 == 0, "refit memo {} exceeded its measured errors: {new:?}", i + 1);
    }
}

/// Counts from the user-facing head plus Places, alongside the head in isolation.
struct Scores {
    people: (usize, usize),
    cities: (usize, usize),
    reported: (usize, usize),
    memo_head: MemoErrors,
    memo_places: MemoErrors,
}

/// The head alone and the head with the Places pack, from the bundle `var`
/// names, whose manifest digest must be `expected` where one is given.
fn open_bundle(var: &str, expected: Option<&str>, temperature: f32) -> (Analyzer, Analyzer) {
    let path = std::env::var_os(var).unwrap_or_else(|| panic!("{var} must name the measured PII bundle"));
    let bundle_dir = turbo_pins::require(Path::new(&path));
    let (_, digest) = turbo_pins::digest(&bundle_dir).unwrap();
    match expected {
        Some(expected) => assert_eq!(digest, expected, "{var} contains the wrong pinned bundle"),
        None => println!("{var}: bundle manifest {digest}"),
    }
    let open = || {
        PiiTagger::open(&bundle_dir, None, &EncoderOptions::default())
            .unwrap()
            .with_temperature(temperature)
            .unwrap()
            .with_score_threshold(0.50)
            .unwrap()
    };
    let head = Analyzer::builder().add(SimpleTokenizer::default()).add(open()).build().unwrap();
    let with_rules = Analyzer::builder()
        .add(SimpleTokenizer::default())
        .add(open().with_rules(PiiDetector::pack(Pack::Places)))
        .build()
        .unwrap();
    (head, with_rules)
}

fn scores(var: &str, temperature: f32, head: &Analyzer, with_rules: &Analyzer) -> Scores {
    let people = count(head, with_rules, &PEOPLE, &["first-name", "last-name"]);
    let reported = count(head, with_rules, &REPORTED, &["city"]);
    let other = count(head, with_rules, &OTHER, &["city"]);
    let cities = (reported.0 + other.0, reported.1 + other.1);
    println!("{var} temperature {temperature}:");
    let memo_head = memo_errors(head, "head only");
    let memo_places = memo_errors(with_rules, "with Places");
    println!("{var}: people {people:?}/20, cities {cities:?}/22, reported {reported:?}/8");
    Scores { people, cities, reported, memo_head, memo_places }
}

fn measure(var: &str, expected: &str, temperature: f32) -> Scores {
    let (head, with_rules) = open_bundle(var, Some(expected), temperature);
    scores(var, temperature, &head, &with_rules)
}

fn at_least(actual: (usize, usize), floor: (usize, usize), which: &str) {
    assert!(actual.0 >= floor.0 && actual.1 >= floor.1, "{which}: (head, with Places) {actual:?} below {floor:?}");
}

#[test]
#[ignore = "requires the pinned catalog and refitted Nemotron PII bundles"]
fn single_sentences_on_names_a_person_and_a_city_share() {
    let baseline = measure(
        "TURBO_NEMOTRON_PII_BUNDLE",
        "19d3fb87daac08f0361390809b747af638bc2dbb93e447695c3f5609fc735b6d",
        NEMOTRON_PII_TEMPERATURE,
    );
    let refit = measure(
        "TURBO_NEMOTRON_PII_REFIT_BUNDLE",
        "dd73330bc8bef5bc0f1b9c7b6c004cfbf6713fa1dadcc03a6238a159b6ddc3b7",
        REFIT_TEMPERATURE,
    );
    at_least(baseline.people, (10, 10), "catalog people");
    at_least(baseline.cities, (4, 7), "catalog cities");
    at_least(refit.people, (9, 9), "refit people");
    at_least(refit.cities, (19, 20), "refit cities");
    at_least(refit.reported, (6, 7), "refit reported subjects");
    assert!(refit.reported.1 > baseline.reported.1, "the refit must retain more reported city subjects with Places");
    let pairs = |m: &MemoErrors| m.clone().map(|s| (s.false_cities, s.missed));
    println!(
        "memo errors (false, missed): {:?} -> {:?} (head only)",
        pairs(&baseline.memo_head),
        pairs(&refit.memo_head)
    );
    println!(
        "memo errors (false, missed): {:?} -> {:?} (with Places)",
        pairs(&baseline.memo_places),
        pairs(&refit.memo_places)
    );
    memo_gate(&baseline.memo_places, &refit.memo_places);
}

/// The #2596 checks for a new candidate against the catalog head. Set
/// `TURBO_NEMOTRON_PII_BUNDLE` (catalog), `TURBO_NEMOTRON_PII_CANDIDATE_BUNDLE`,
/// `TURBO_NEMOTRON_PII_CANDIDATE_CALIBRATION` (its dev `calibration.json`)
/// and `TURBO_NEMOTRON_PII_CANDIDATE_RECEIPT` (its test-split receipt).
#[test]
#[ignore = "requires the pinned catalog bundle and a candidate bundle with its receipts"]
fn candidate_checks() {
    let var = |name: &str| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} must be set")));
    let report = |var: &str, expected: Option<&str>, temperature: f32, receipt: &Path| {
        let (head, with_rules) = open_bundle(var, expected, temperature);
        let s = scores(var, temperature, &head, &with_rules);
        pii_candidate::holdout(&head, "head only");
        let places = pii_candidate::holdout(&with_rules, "with Places");
        pii_candidate::Report {
            people: s.people,
            cities: s.cities,
            reported: s.reported,
            memos: s.memo_places.map(|m| (m.false_cities, m.missed)),
            holdout: places.person.map(pii_candidate::Counts::f1),
            holdout_strict: places.strict.map(pii_candidate::Counts::f1),
            classes: pii_candidate::class_f1(receipt),
        }
    };
    let catalog_receipt =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../trainer/recipes/records/nemotron-pii-1888/head.json");
    let catalog = report(
        "TURBO_NEMOTRON_PII_BUNDLE",
        Some("19d3fb87daac08f0361390809b747af638bc2dbb93e447695c3f5609fc735b6d"),
        NEMOTRON_PII_TEMPERATURE,
        &catalog_receipt,
    );
    let temperature = pii_candidate::dev_temperature(&var("TURBO_NEMOTRON_PII_CANDIDATE_CALIBRATION"));
    let candidate =
        report("TURBO_NEMOTRON_PII_CANDIDATE_BUNDLE", None, temperature, &var("TURBO_NEMOTRON_PII_CANDIDATE_RECEIPT"));
    println!("catalog {catalog:?}\ncandidate {candidate:?}");
    let strict = |r: &pii_candidate::Report| r.holdout_strict;
    println!(
        "holdout strict F1 (city, first-name): catalog {:?}, candidate {:?}",
        strict(&catalog),
        strict(&candidate)
    );
    let failed = pii_candidate::failures(&catalog, &candidate);
    for f in &failed {
        println!("FAIL {f}");
    }
    assert!(failed.is_empty(), "{} check(s) failed", failed.len());
    println!("PASS: the candidate meets every #2596 check");
}

/// The with-Places memo errors recorded in nemotron-pii-serving-2596.
fn recorded() -> (MemoErrors, MemoErrors) {
    let at = |false_cities, missed| MemoScore { false_cities, missed, unread: Vec::new() };
    ([at(4, 0), at(5, 0), at(5, 0)], [at(4, 0), at(3, 0), at(4, 1)])
}

#[test]
fn memo_gate_passes_the_recorded_counts() {
    let (catalog, mut refit) = recorded();
    refit[2].unread = vec!["Vienna".to_owned()];
    memo_gate(&catalog, &refit);
}

#[test]
#[should_panic(expected = "catalog places-person-names.txt: lost city readings")]
fn memo_gate_fails_a_catalog_that_loses_a_reading() {
    let (mut catalog, refit) = recorded();
    catalog[0].missed = 2;
    catalog[0].unread = vec!["Madison".to_owned(), "Madison".to_owned()];
    memo_gate(&catalog, &refit);
}

#[test]
#[should_panic(expected = "catalog memo 1 exceeded its measured errors")]
fn memo_gate_fails_a_catalog_that_misses_cities() {
    let (mut catalog, refit) = recorded();
    catalog[0].missed = 2;
    memo_gate(&catalog, &refit);
}

#[test]
#[should_panic(expected = "catalog memo 1 exceeded its measured errors")]
fn memo_gate_fails_a_catalog_above_its_first_false_city_cap() {
    let (mut catalog, refit) = recorded();
    catalog[0].false_cities = 5;
    memo_gate(&catalog, &refit);
}

#[test]
#[should_panic(expected = "catalog memo 2 exceeded its measured errors")]
fn memo_gate_fails_a_catalog_above_its_second_false_city_cap() {
    let (mut catalog, refit) = recorded();
    catalog[1].false_cities = 6;
    memo_gate(&catalog, &refit);
}

#[test]
#[should_panic(expected = "refit places-person-names-2.txt: lost city readings")]
fn memo_gate_fails_a_refit_that_loses_a_reading() {
    let (catalog, mut refit) = recorded();
    refit[1].missed = 1;
    refit[1].unread = vec!["Milan".to_owned()];
    memo_gate(&catalog, &refit);
}

#[test]
#[should_panic(expected = "memo 1 regressed")]
fn memo_gate_fails_a_refit_that_regresses_within_its_cap() {
    let (mut catalog, refit) = recorded();
    catalog[0].false_cities = 3;
    memo_gate(&catalog, &refit);
}

#[test]
#[should_panic(expected = "refit memo 2 exceeded its measured errors")]
fn memo_gate_fails_a_refit_above_its_cap_despite_improving_on_catalog() {
    let (catalog, mut refit) = recorded();
    refit[1].false_cities = 4;
    memo_gate(&catalog, &refit);
}
