//! Train sentences of one corpus that match a dev or test sentence of
//! another corpus in a `train-gliner` mix are removed.

use std::fs;
use std::path::PathBuf;

use turbo_trainer_recipes::corpus::{Corpus, Sentence};
use turbo_trainer_recipes::open_span::read_open_span_corpus;
use turbo_trainer_recipes::open_span_mix::{remove_cross_split_matches, text_key};

fn texts(c: &Corpus) -> Vec<String> {
    c.splits.train.iter().map(|s| s.words.join(" ")).collect()
}

#[test]
fn text_keys_ignore_case_and_spacing() {
    let s =
        |w: &[&str]| Sentence { words: w.iter().map(|x| (*x).to_owned()).collect(), labels: vec!["O".into(); w.len()] };
    assert_eq!(text_key(&s(&["New", "York", "."])), "newyork.");
    assert_eq!(text_key(&s(&["new york", "."])), text_key(&s(&["NEW", "YORK."])));
    assert_ne!(text_key(&s(&["new", "york"])), text_key(&s(&["new", "york", "."])));
}

#[test]
fn train_sentences_scored_on_another_corpus_are_removed() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("open-span-mix-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let (wnut, multi) = (dir.join("wnut"), dir.join("multi"));
    let en = multi.join("EN-English");
    fs::create_dir_all(&wnut).unwrap();
    fs::create_dir_all(&en).unwrap();
    // WNUT: "bob" is a MultiCoNER dev sentence; "New York" and "Eve
    // Paris" are WNUT dev and test sentences.
    fs::write(wnut.join("wnut17train.conll"), "bob\tB-person\n\nhi\tO\nmom\tO\n\n").unwrap();
    fs::write(wnut.join("emerging.dev.conll"), "New\tB-location\nYork\tI-location\n\n").unwrap();
    fs::write(wnut.join("emerging.test.annotated"), "Eve\tB-person\nParis\tB-location\n\n").unwrap();
    // MultiCoNER: "new york" and "eve paris" match WNUT's dev and test;
    // "eve" matches its own test sentence and stays.
    let row = |id: u32, body: &str| format!("# id {id}\tdomain=en\n{body}\n");
    let train = [
        row(1, "new _ _ B-HumanSettlement\nyork _ _ I-HumanSettlement\n"),
        row(2, "eve _ _ B-OtherPER\nparis _ _ B-HumanSettlement\n"),
        row(3, "eve _ _ B-OtherPER\n"),
        row(4, "ann _ _ B-OtherPER\n"),
    ];
    fs::write(en.join("en_train.conll"), train.concat()).unwrap();
    fs::write(en.join("en_dev.conll"), row(5, "bob _ _ B-OtherPER\n")).unwrap();
    fs::write(en.join("en_test.conll"), row(6, "eve _ _ B-OtherPER\n")).unwrap();
    let mut corpora = vec![
        read_open_span_corpus("wnut17", &wnut, true).unwrap(),
        read_open_span_corpus("multiconer2-en", &multi, true).unwrap(),
    ];
    let before: Vec<usize> = corpora.iter().map(|c| c.record.skipped).collect();
    assert_eq!(remove_cross_split_matches(&mut corpora), [1, 2]);
    assert_eq!(texts(&corpora[0]), ["hi mom"]);
    assert_eq!(texts(&corpora[1]), ["eve", "ann"]);
    for (c, (b, n)) in corpora.iter().zip(before.into_iter().zip([1, 2])) {
        assert_eq!(c.record.skipped, b + n, "{}", c.record.id);
        assert_eq!(c.record.train.sentences, c.splits.train.len(), "{}", c.record.id);
        assert!(c.record.split.ends_with(&format!(
            "; {n} train sentences removed for matching, ignoring case and spacing, a dev or test sentence of another corpus in the mix"
        )));
    }
    // A second pass finds nothing more, and a corpus alone loses nothing.
    assert_eq!(remove_cross_split_matches(&mut corpora), [0, 0]);
    let mut alone = vec![read_open_span_corpus("multiconer2-en", &multi, true).unwrap()];
    let split = alone[0].record.split.clone();
    assert_eq!(remove_cross_split_matches(&mut alone), [0]);
    assert_eq!(alone[0].record.split, split);
    fs::remove_dir_all(dir).unwrap();
}
