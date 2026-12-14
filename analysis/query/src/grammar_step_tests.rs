//! The skip check loses no quantity: on every Recognizers-Text input of a
//! language, a skipped query is one the grammar reads no quantity in.

use std::path::PathBuf;

use turbo_analysis::{Analyzer, Document, Layer, ViewId};

use super::{GRAMMARS, skip};

fn inputs(lang: &str) -> Vec<String> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../grammar/tests/data/recognizers-text").join(lang);
    let mut files = Vec::new();
    for kind in std::fs::read_dir(&dir).unwrap() {
        for file in std::fs::read_dir(kind.unwrap().path()).unwrap() {
            files.push(file.unwrap().path());
        }
    }
    files.sort();
    let mut out = Vec::new();
    for file in files {
        let text = std::fs::read_to_string(&file).unwrap();
        let cases: serde_json::Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).unwrap();
        for case in cases.as_array().unwrap() {
            out.push(case["Input"].as_str().unwrap().to_owned());
        }
    }
    out
}

fn check(lang: &str, sent: &str, skips: fn(&Document) -> bool, grammar: usize) -> (usize, usize) {
    let texts = inputs(lang);
    assert!(texts.len() > 100, "{lang}: {} inputs", texts.len());
    let analyzer = Analyzer::builder().add(crate::QueryTokenizer::new(sent)).build().unwrap();
    let mut docs: Vec<Document> = texts.iter().map(|t| Document::new(t.as_str())).collect();
    for r in analyzer.run(&mut docs) {
        r.unwrap();
    }
    let (mut skipped, mut read, mut lost) = (0, 0, Vec::new());
    for (text, doc) in texts.iter().zip(&docs) {
        let found = GRAMMARS[grammar].find_quantities(text, ViewId::SOURCE).unwrap();
        read += usize::from(!found.is_empty());
        if skips(doc) {
            skipped += 1;
            if !found.is_empty() {
                lost.push(text);
            }
        }
    }
    assert!(lost.is_empty(), "{lang}: skipped but holding a quantity: {lost:?}");
    (skipped, read)
}

#[test]
fn a_skipped_query_holds_no_quantity() {
    let counts = [
        check("English", "en", skip::<0>, 0),
        check("Spanish", "es", skip::<1>, 1),
        check("Dutch", "nl", skip::<2>, 2),
        check("Italian", "it", skip::<3>, 3),
        check("Portuguese", "pt", skip::<4>, 4),
    ];
    for (skipped, read) in counts {
        assert!(read > 0, "{counts:?}");
        assert!(skipped > 0, "{counts:?}");
    }
}
