//! The workbench's sample texts are compiled into the demo binary
//! (`turbo-web/build.rs`), so each one is a bundled dataset: docs/licences.md
//! names it on a row with the SHA-256 of its committed bytes, and a
//! Project Gutenberg text keeps the full licence the Project Gutenberg
//! trademark terms require of a copy that keeps the name.

use std::fs;
use std::path::Path;

const TEXTS: &str = "static/samples/texts";

fn licences() -> String {
    fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/licences.md")).unwrap()
}

/// The licence rows that are missing or name another digest, one line per
/// sample text.
fn unlisted(licences: &str, samples: &[(String, Vec<u8>)]) -> Vec<String> {
    let mut missing = Vec::new();
    for (name, bytes) in samples {
        let path = format!("`demo/{TEXTS}/{name}`");
        let digest = turbo_sha256::sha256(bytes).to_hex();
        let pinned = format!("{path} {} bytes, SHA-256 `{digest}`", thousands(bytes.len()));
        let rows: Vec<&str> = licences.lines().filter(|l| l.starts_with('|') && l.contains(&path)).collect();
        match rows.as_slice() {
            [] => missing.push(format!("{name}: no row in docs/licences.md names {path}")),
            [row] if !row.contains(&pinned) => {
                missing.push(format!("{name}: its row does not give {} bytes and SHA-256 {digest}", bytes.len()))
            }
            [_] => {}
            _ => missing.push(format!("{name}: more than one row names {path}")),
        }
        let text = String::from_utf8_lossy(bytes);
        if text.contains("Project Gutenberg") && !text.contains("START: FULL LICENSE") {
            missing.push(format!("{name}: names Project Gutenberg without its full licence"));
        }
    }
    missing
}

/// `757484` as `757,484`, the way the licence rows write sizes.
fn thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn samples() -> Vec<(String, Vec<u8>)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(TEXTS);
    let mut samples: Vec<(String, Vec<u8>)> = fs::read_dir(dir)
        .unwrap()
        .map(|e| {
            let path = e.unwrap().path();
            (path.file_name().unwrap().to_str().unwrap().to_owned(), fs::read(&path).unwrap())
        })
        .collect();
    samples.sort();
    samples
}

#[test]
fn every_sample_text_has_a_licence_row_with_its_digest() {
    let samples = samples();
    assert!(samples.len() >= 4, "{samples:?}");
    let missing = unlisted(&licences(), &samples);
    assert!(missing.is_empty(), "{missing:#?}");
}

/// The digests pin the committed bytes, so a checkout must not rewrite
/// them: without `-text`, a Windows clone with `core.autocrlf` turns the
/// LF line ends into CRLF, the digests stop matching and `turbo-web/build.rs`
/// compiles other bytes into the binary.
#[test]
fn sample_texts_are_checked_out_byte_for_byte() {
    let attributes = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.gitattributes")).unwrap();
    let rule = format!("demo/{TEXTS}/** -text");
    assert!(attributes.lines().any(|l| l.trim() == rule), "{rule:?} missing from .gitattributes");
}

#[test]
fn a_sample_without_a_row_or_with_other_bytes_is_caught() {
    let licences = licences();
    let mut samples = samples();
    // A new text nobody recorded.
    samples.push(("added.txt".to_owned(), b"A text from somewhere.\n".to_vec()));
    // A recorded text whose bytes changed.
    let constitution = samples.iter_mut().find(|(n, _)| n == "constitution.txt").unwrap();
    constitution.1.push(b'\n');
    // A Project Gutenberg text that lost its licence.
    let alice = samples.iter_mut().find(|(n, _)| n == "alice_in_wonderland.txt").unwrap();
    let cut = String::from_utf8(alice.1.clone()).unwrap().replace("START: FULL LICENSE", "");
    alice.1 = cut.into_bytes();
    let missing = unlisted(&licences, &samples);
    assert_eq!(missing.len(), 4, "{missing:#?}");
    assert!(missing.iter().any(|m| m.starts_with("added.txt: no row")), "{missing:#?}");
    assert!(missing.iter().any(|m| m.starts_with("constitution.txt: its row does not give 47514 bytes")));
    assert!(missing.iter().any(|m| m.starts_with("alice_in_wonderland.txt: its row does not give")));
    assert!(missing.iter().any(|m| m.starts_with("alice_in_wonderland.txt: names Project Gutenberg without")));
    assert_eq!(thousands(47_513), "47,513");
    assert_eq!(thousands(65), "65");
    assert_eq!(thousands(1_000), "1,000");
}
