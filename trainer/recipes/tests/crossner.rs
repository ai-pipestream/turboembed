//! The CrossNER reader on authored files in the publisher's layout.
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use turbo::manifest::LicenseClass;
use turbo_trainer_recipes::corpus::Sentence;
use turbo_trainer_recipes::crossner::{DOMAINS, find, parse, read, rename};
use turbo_trainer_recipes::open_span::{entity_types, filter_sentences, read_open_span_corpus};
use turbo_trainer_recipes::{corpora, fixed_entity_types, read_corpus};

const AI: &str = "Kurzweil\tB-researcher\nbuilt\tO\nthe\tO\nKurzweil\tB-product\nReader\tI-product\nin\tO\nthe\tO\nUnited\tB-country\nStates\tI-country\n.\tO\n\n\
The\tO\nfilm\tO\nBlade\tB-misc\nRunner\tI-misc\nwas\tO\nshown\tO\nat\tO\nNeurIPS\tB-conference\nin\tO\nMontreal\tB-location\n.\tO\n\n";

fn fixture(name: &str, file: &str, text: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("crossner-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let path = dir.join(file);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
    dir
}

fn spans(s: &Sentence) -> Vec<(usize, String)> {
    s.labels.iter().enumerate().filter(|(_, l)| l.starts_with("B-")).map(|(i, l)| (i, l[2..].to_owned())).collect()
}

#[test]
fn renames_reach_the_held_out_kinds_and_drop_misc() {
    assert_eq!(rename("country"), Some("location"));
    assert_eq!(rename("scientist"), Some("Scientist"));
    assert_eq!(rename("researcher"), Some("Scientist"));
    assert_eq!(rename("misc"), None);
    assert_eq!(rename("politician"), Some("politician"));
}

#[test]
fn each_domain_declares_its_renamed_labels_and_fits_one_label_batch() {
    let ids: Vec<&str> = DOMAINS.iter().map(|d| d.id).collect();
    assert_eq!(ids, ["crossner-ai", "crossner-literature", "crossner-music", "crossner-politics", "crossner-science"]);
    for d in &DOMAINS {
        let renamed: BTreeSet<&str> = d.labels.iter().filter_map(|l| rename(l)).collect();
        let declared: BTreeSet<&str> = d.types.iter().copied().collect();
        assert_eq!(declared.len(), d.types.len(), "{}: a type is listed twice", d.id);
        assert_eq!(declared, renamed, "{}: types are the renamed source labels", d.id);
        assert!(d.types.len() <= turbo_gliner::MAX_LABELS, "{}", d.id);
        for gone in ["country", "misc", "scientist", "researcher"] {
            assert!(!d.types.contains(&gone), "{}: {gone}", d.id);
        }
        assert!(corpora().iter().any(|c| c == d.id), "{} is registered", d.id);
        assert_eq!(fixed_entity_types(d.id), Some(d.types));
    }
}

#[test]
fn reads_the_train_file_with_renamed_spans_and_no_dev_or_test() {
    let dir = fixture("read", "ai/train.txt", AI);
    let corpus = read_corpus("crossner-ai", &dir, true).unwrap();
    assert!(!corpus.record.recorded, "an authored file is never the release");
    assert_eq!(corpus.record.class().unwrap(), LicenseClass::ShareAlike);
    assert_eq!(corpus.record.files.len(), 1);
    assert_eq!(corpus.record.files[0].path, "ai/train.txt");
    assert_eq!((corpus.record.train.sentences, corpus.record.train.words), (2, 21));
    assert!(corpus.splits.dev.is_empty() && corpus.splits.test.is_empty());
    assert_eq!(corpus.record.dev.sentences + corpus.record.test.sentences, 0);
    let [first, second] = &corpus.splits.train[..] else { panic!("two sentences") };
    assert_eq!(spans(first), [(0, "Scientist".to_owned()), (3, "product".to_owned()), (7, "location".to_owned())]);
    assert_eq!(first.labels[8], "I-location");
    assert_eq!(spans(second), [(7, "conference".to_owned()), (9, "location".to_owned())]);
    assert_eq!(second.labels[2..4], ["O", "O"], "misc spans train as outside");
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
fn holding_out_location_and_scientist_removes_the_renamed_spans() {
    let dir = fixture("hold", "ai/train.txt", AI);
    let corpus = read_open_span_corpus("crossner-ai", &dir, true).unwrap();
    let types = entity_types(&corpus).unwrap();
    assert!(types.iter().any(|t| t == "location") && types.iter().any(|t| t == "Scientist"));
    let seen: Vec<String> = types.into_iter().filter(|t| t != "location" && t != "Scientist").collect();
    let kept = filter_sentences(&corpus.splits.train, &seen);
    let left: Vec<String> = kept.iter().flat_map(spans).map(|(_, k)| k).collect();
    assert_eq!(left, ["product", "conference"]);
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
    fs::remove_dir_all(dir).unwrap();
}

/// The pinned release, read from a local copy of the publisher's
/// `ner_data` folder named by `TURBO_CROSSNER_DIR`.
#[test]
#[ignore = "needs the CrossNER train files"]
fn release_files_match_their_pins() {
    let dir = PathBuf::from(std::env::var("TURBO_CROSSNER_DIR").expect("TURBO_CROSSNER_DIR"));
    let mut total = 0;
    for (d, sentences) in DOMAINS.iter().zip([100, 100, 100, 200, 200]) {
        let corpus = read_corpus(d.id, &dir, false).unwrap();
        assert!(corpus.record.recorded, "{}", d.id);
        assert_eq!(corpus.record.train.sentences, sentences, "{}", d.id);
        let found: BTreeSet<String> = corpus.splits.train.iter().flat_map(spans).map(|(_, k)| k).collect();
        let declared: BTreeSet<String> = d.types.iter().map(|t| (*t).to_owned()).collect();
        assert_eq!(found, declared, "{}: every declared type occurs", d.id);
        total += sentences;
    }
    assert_eq!(total, 700);
}
