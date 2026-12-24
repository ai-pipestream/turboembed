//! The CrossNER reader on authored files in the publisher's layout.
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use turbo::manifest::LicenseClass;
use turbo_trainer_recipes::corpus::Sentence;
use turbo_trainer_recipes::crossner::{DOMAINS, RULES, excluded, find, parse, read};
use turbo_trainer_recipes::open_span::{entity_types, read_open_span_corpus};
use turbo_trainer_recipes::{corpora, fixed_entity_types, read_corpus};

/// Five sentences: a researcher and a country, a film under misc, a
/// city, two kept.
const AI: &str = "Kurzweil\tB-researcher\nbuilt\tO\nit\tO\nin\tO\nthe\tO\nUnited\tB-country\nStates\tI-country\n.\tO\n\n\
The\tO\nfilm\tO\nBlade\tB-misc\nRunner\tI-misc\nwas\tO\nshown\tO\n.\tO\n\n\
NeurIPS\tB-conference\nmet\tO\nin\tO\nMontreal\tB-location\n.\tO\n\n\
The\tO\nKurzweil\tB-product\nReader\tI-product\nreads\tO\naloud\tO\n.\tO\n\n\
NeurIPS\tB-conference\naccepted\tO\nthe\tO\npaper\tO\n.\tO\n\n";

fn fixture(name: &str, file: &str, text: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("crossner-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let path = dir.join(file);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
    dir
}

fn kinds(s: &Sentence) -> Vec<String> {
    s.labels.iter().filter_map(|l| l.strip_prefix("B-")).map(str::to_owned).collect()
}

#[test]
fn every_label_of_a_held_out_kind_falls_under_a_rule() {
    assert_eq!(RULES, ["location", "Scientist", "misc"]);
    assert_eq!(excluded("location"), Some("location"));
    assert_eq!(excluded("country"), Some("location"));
    assert_eq!(excluded("scientist"), Some("Scientist"));
    assert_eq!(excluded("researcher"), Some("Scientist"));
    assert_eq!(excluded("misc"), Some("misc"));
    assert_eq!(excluded("politician"), None);
    assert_eq!(excluded("O"), None);
}

#[test]
fn each_domain_declares_its_kept_labels_and_fits_one_label_batch() {
    let ids: Vec<&str> = DOMAINS.iter().map(|d| d.id).collect();
    assert_eq!(ids, ["crossner-ai", "crossner-literature", "crossner-music", "crossner-politics", "crossner-science"]);
    for d in &DOMAINS {
        let kept: BTreeSet<&str> = d.labels.iter().copied().filter(|l| excluded(l).is_none()).collect();
        let declared: BTreeSet<&str> = d.types.iter().copied().collect();
        assert_eq!(declared.len(), d.types.len(), "{}: a type is listed twice", d.id);
        assert_eq!(declared, kept, "{}: types are the source labels less the excluded ones", d.id);
        assert!(d.types.len() <= turbo_gliner::MAX_LABELS, "{}", d.id);
        assert!(corpora().iter().any(|c| c == d.id), "{} is registered", d.id);
        assert_eq!(fixed_entity_types(d.id), Some(d.types));
    }
}

#[test]
fn sentences_with_a_held_out_kind_are_removed_whole() {
    let dir = fixture("read", "ai/train.txt", AI);
    let corpus = read_corpus("crossner-ai", &dir, true).unwrap();
    assert!(!corpus.record.recorded, "an authored file is never the release");
    assert_eq!(corpus.record.class().unwrap(), LicenseClass::ShareAlike);
    assert_eq!(corpus.record.files.len(), 1);
    assert_eq!(corpus.record.files[0].path, "ai/train.txt");
    assert_eq!((corpus.record.train.sentences, corpus.record.train.words), (2, 11));
    assert_eq!(corpus.record.skipped, 3);
    assert!(
        corpus.record.split.contains(
            "3 of 5 sentences removed for a span of a held-out kind: location or country 2, \
             scientist or researcher 1, misc 1"
        ),
        "{}",
        corpus.record.split
    );
    assert!(corpus.splits.dev.is_empty() && corpus.splits.test.is_empty());
    assert_eq!(corpus.record.dev.sentences + corpus.record.test.sentences, 0);
    let left: Vec<Vec<String>> = corpus.splits.train.iter().map(kinds).collect();
    assert_eq!(left, [vec!["product".to_owned()], vec!["conference".to_owned()]]);
    let open = read_open_span_corpus("crossner-ai", &dir, true).unwrap();
    let types = entity_types(&open).unwrap();
    assert!(!types.iter().any(|t| ["location", "Scientist", "country", "misc"].contains(&t.as_str())));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn an_unpinned_file_is_refused_unless_asked_for() {
    let dir = fixture("pin", "ai/train.txt", AI);
    let e = read(find("crossner-ai").unwrap(), &dir, false).unwrap_err().to_string();
    assert!(e.contains("not the recorded release"), "{e}");
    assert!(read_corpus("crossner-ai", &dir.join("missing"), true).is_err());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn malformed_lines_are_refused_by_line() {
    let ai = find("crossner-ai").unwrap();
    for (text, why) in [
        ("Rome\tB-film\n", "unknown BIO label"),
        ("Rome\tB-city\n", "unknown BIO label"),
        ("Rome\tX-location\n", "unknown BIO label"),
        ("Rome\tlocation\n", "invalid BIO label"),
        ("Rome\n", "expected token and BIO label"),
        ("Rome\tB-location\textra\n", "expected nonempty token and BIO label"),
        ("\tB-location\n", "expected nonempty token and BIO label"),
        ("in\tO\nRome\tI-location\n", "I label does not continue"),
        ("Rome\tB-location\n\nItaly\tI-location\n", "I label does not continue"),
        ("Rome\tB-country\nItaly\tI-location\n", "I label does not continue"),
    ] {
        let e = parse(ai, text.as_bytes()).unwrap_err().to_string();
        assert!(e.contains(why), "{text:?}: {e}");
        assert!(e.starts_with("ai/train.txt:"), "{e}");
    }
    assert!(parse(ai, b"\xff\tO\n").is_err());
    let dir = fixture("empty", "ai/train.txt", "\n\n");
    assert!(read_corpus("crossner-ai", &dir, true).unwrap_err().to_string().contains("no sentences"));
    let dir2 = fixture("all-held", "ai/train.txt", "Rome\tB-location\n\n");
    let e = read_corpus("crossner-ai", &dir2, true).unwrap_err().to_string();
    assert!(e.contains("every sentence has a span of a held-out kind"), "{e}");
    fs::remove_dir_all(dir).unwrap();
    fs::remove_dir_all(dir2).unwrap();
}

/// The pinned release, read from a local copy of the publisher's
/// `ner_data` folder named by `TURBO_CROSSNER_DIR`.
#[test]
#[ignore = "needs the CrossNER train files"]
fn release_files_match_their_pins() {
    let dir = PathBuf::from(std::env::var("TURBO_CROSSNER_DIR").expect("TURBO_CROSSNER_DIR"));
    let mut kept = 0;
    for (d, (sentences, left)) in DOMAINS.iter().zip([(100, 49), (100, 51), (100, 64), (200, 90), (200, 62)]) {
        let corpus = read_corpus(d.id, &dir, false).unwrap();
        assert!(corpus.record.recorded, "{}", d.id);
        assert_eq!(corpus.record.train.sentences, left, "{}", d.id);
        assert_eq!(corpus.record.skipped, sentences - left, "{}", d.id);
        let found: BTreeSet<String> = corpus.splits.train.iter().flat_map(kinds).collect();
        assert!(found.iter().all(|k| d.types.contains(&k.as_str())), "{}: {found:?}", d.id);
        kept += left;
    }
    assert_eq!(kept, 316);
}
