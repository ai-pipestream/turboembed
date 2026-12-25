//! The Snowball stemmers over the whole reference vocabularies of
//! https://github.com/snowballstem/snowball-data. The stemmers come from
//! two versions of Snowball (snowball/README.md), and a vocabulary changes
//! with its algorithm, so the test takes two checkouts:
//!
//! | Variable | snowball-data commit | Languages |
//! |---|---|---|
//! | `TURBO_SNOWBALL_DATA` | `da07690d20ce69ee16b5fb95796f92090cc9b4a1`, the one that matches the Snowball commit OpenNLP's classes were generated from | all but French and Italian |
//! | `TURBO_SNOWBALL_DATA_3_2_1` | `019921c3a41c2b70063ee3feb215a00c8e594597`, the last before Snowball 3.2.1 (snowball-data has no tags) | French and Italian |
//!
//! Every word must stem to its line of `output.txt`. At any other commit the
//! test fails where Snowball changed since, and prints how many words differ
//! per language and the first few of them. The languages of a variable that
//! is not set are not checked, and the test says so.

use std::fs;
use std::path::Path;
use std::process::Command;

use turbo_stem::{SnowballAlgorithm, SnowballStemmer, Stemmer};

/// A file of the checkout, read through `gzip -dc` when only its `.gz`
/// form is there (arabic).
fn read(dir: &Path, name: &str) -> String {
    let path = dir.join(name);
    if path.exists() {
        return fs::read_to_string(&path).unwrap();
    }
    let gz = dir.join(format!("{name}.gz"));
    let out = Command::new("gzip").arg("-dc").arg(&gz).output().unwrap_or_else(|e| panic!("{}: {e}", gz.display()));
    assert!(out.status.success(), "gzip -dc {}", gz.display());
    String::from_utf8(out.stdout).unwrap()
}

/// The variable that names the checkout the language is checked against.
fn variable(a: SnowballAlgorithm) -> &'static str {
    match a {
        SnowballAlgorithm::French | SnowballAlgorithm::Italian => "TURBO_SNOWBALL_DATA_3_2_1",
        _ => "TURBO_SNOWBALL_DATA",
    }
}

#[test]
fn snowball_matches_the_reference_vocabularies() {
    let mut report = Vec::new();
    let mut total = 0;
    for a in SnowballAlgorithm::ALL {
        let Some(data) = std::env::var_os(variable(a)) else {
            report.push(format!("{}: not checked, {} is not set", a.java_name(), variable(a)));
            continue;
        };
        let dir = Path::new(&data).join(a.java_name().to_lowercase());
        let (voc, output) = (read(&dir, "voc.txt"), read(&dir, "output.txt"));
        let (voc, output): (Vec<&str>, Vec<&str>) = (voc.lines().collect(), output.lines().collect());
        assert_eq!(voc.len(), output.len(), "{}", dir.display());
        let stemmer = SnowballStemmer::new(a);
        let mut out = Vec::new();
        let mut differ = Vec::new();
        for (word, want) in voc.iter().zip(&output) {
            let units: Vec<u16> = word.encode_utf16().collect();
            stemmer.stem_utf16(&units, &mut out);
            let got = String::from_utf16_lossy(&out);
            if got != *want {
                differ.push(format!("{word} -> {got}, Snowball {want}"));
            }
        }
        total += differ.len();
        report.push(format!(
            "{}: {} of {} differ {:?}",
            a.java_name(),
            differ.len(),
            voc.len(),
            &differ[..differ.len().min(5)]
        ));
    }
    eprintln!("{}", report.join("\n"));
    assert_eq!(total, 0, "words differ from the reference; the counts are above");
}
