//! Verifies the time annotator fingerprint and its source inputs.

#[path = "../source_digest.rs"]
mod source_digest;

use std::fs;
use std::path::{Path, PathBuf};
use turbo_analysis::Annotator;
use turbo_grammar::TimeAnnotator;

fn src() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

/// A fresh scratch directory under the target directory.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn copy_tree(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}

#[test]
fn the_time_version_is_the_digest_of_the_grammar_sources() {
    let grammar = Path::new(env!("CARGO_MANIFEST_DIR"));
    let digest = source_digest::digest("", &[grammar.join("src"), grammar.join("../unicode/src")]).unwrap();
    assert_eq!(source_digest::grammar_roots(grammar), [grammar.join("src"), grammar.join("../unicode/src")]);
    assert_eq!(TimeAnnotator::VERSION, digest);
    assert_eq!(digest.len(), 16);
    assert!(digest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()), "{digest}");
}

#[test]
fn any_source_change_moves_the_digest_and_line_endings_do_not() {
    let root = scratch("time_version_sources");
    copy_tree(&src(), &root);
    let base = source_digest::digest("", std::slice::from_ref(&root)).unwrap();
    assert_eq!(base, source_digest::digest("", &[src()]).unwrap(), "a copy hashes like the original");

    let times = root.join("times.rs");
    let text = fs::read_to_string(&times).unwrap();

    // One changed byte in a rule file.
    fs::write(&times, text.replacen("turbo-grammar:times", "turbo-grammar:timez", 1)).unwrap();
    assert_ne!(source_digest::digest("", std::slice::from_ref(&root)).unwrap(), base);

    // A CRLF checkout of the same text.
    fs::write(&times, text.replace('\n', "\r\n")).unwrap();
    assert_eq!(source_digest::digest("", std::slice::from_ref(&root)).unwrap(), base);

    // A renamed file, and an added one.
    fs::write(&times, &text).unwrap();
    fs::rename(&times, root.join("times2.rs")).unwrap();
    assert_ne!(source_digest::digest("", std::slice::from_ref(&root)).unwrap(), base);
    fs::rename(root.join("times2.rs"), &times).unwrap();
    fs::write(root.join("extra.rs"), "").unwrap();
    assert_ne!(source_digest::digest("", std::slice::from_ref(&root)).unwrap(), base);

    // Hidden files, such as an editor's swap file, are not sources.
    fs::remove_file(root.join("extra.rs")).unwrap();
    fs::write(root.join(".times.rs.swp"), "x").unwrap();
    assert_eq!(source_digest::digest("", std::slice::from_ref(&root)).unwrap(), base);
}

#[test]
fn the_digest_depends_on_root_order() {
    let a = scratch("time_version_root_a");
    let b = scratch("time_version_root_b");
    fs::write(a.join("x.rs"), "a").unwrap();
    fs::write(b.join("x.rs"), "b").unwrap();
    let ab = source_digest::digest("", &[a.clone(), b.clone()]).unwrap();
    assert_ne!(ab, source_digest::digest("", &[b, a]).unwrap());
}
