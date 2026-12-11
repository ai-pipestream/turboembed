//! `TimeAnnotator::VERSION` is the source fingerprint of this crate and of
//! every crate it depends on by path: a change to any of those sources
//! moves it, and no pull request picks a number.

#[path = "../source_digest.rs"]
mod source_digest;

use source_digest::Root;
use std::fs;
use std::path::{Path, PathBuf};
use turbo_analysis::Annotator;
use turbo_grammar::TimeAnnotator;

fn manifest_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn roots() -> Vec<Root> {
    source_digest::dependency_roots(manifest_dir()).unwrap().0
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

/// `roots` with the root called `name` swapped for `path`.
fn swapped(roots: &[Root], name: &str, path: &Path) -> Vec<Root> {
    roots.iter().map(|(n, p)| (n.clone(), if n == name { path.to_owned() } else { p.clone() })).collect()
}

#[test]
fn the_time_version_is_the_fingerprint_of_the_grammar_and_its_dependencies() {
    let digest = source_digest::digest(&roots()).unwrap();
    assert_eq!(TimeAnnotator::VERSION, digest);
    assert_eq!(digest.len(), 16);
    assert!(digest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()), "{digest}");
}

/// The lexer's letter and mark classes come from `turbo-unicode`, and
/// `DateTime` from `turbo-analysis-layers`: a change there can change what
/// the grammar finds, so their sources are covered too.
#[test]
fn the_fingerprint_covers_every_crate_the_grammar_depends_on_by_path() {
    let names: Vec<_> = roots().into_iter().map(|(name, _)| name).collect();
    assert_eq!(names[0], "grammar");
    for dependency in ["core", "layers", "unicode", "sha256", "calibration"] {
        assert!(names.iter().any(|n| n == dependency), "{dependency} missing from {names:?}");
    }
}

#[test]
fn a_change_in_a_dependency_moves_the_fingerprint() {
    let roots = roots();
    let base = source_digest::digest(&roots).unwrap();
    let unicode = &roots.iter().find(|(name, _)| name == "unicode").unwrap().1;
    let copy = scratch("time_version_unicode");
    copy_tree(unicode, &copy);
    assert_eq!(source_digest::digest(&swapped(&roots, "unicode", &copy)).unwrap(), base);
    let lib = copy.join("lib.rs");
    let mut text = fs::read_to_string(&lib).unwrap();
    text.push_str("\n// one more line\n");
    fs::write(&lib, text).unwrap();
    assert_ne!(source_digest::digest(&swapped(&roots, "unicode", &copy)).unwrap(), base);
}

#[test]
fn any_source_change_moves_the_fingerprint_and_line_endings_do_not() {
    let roots = roots();
    let base = source_digest::digest(&roots).unwrap();
    let root = scratch("time_version_sources");
    copy_tree(&roots[0].1, &root);
    let with = |roots: &[Root]| source_digest::digest(&swapped(roots, "grammar", &root)).unwrap();
    assert_eq!(with(&roots), base, "a copy hashes like the original");

    let times = root.join("times.rs");
    let text = fs::read_to_string(&times).unwrap();

    // One changed byte in a rule file.
    fs::write(&times, text.replacen("turbo-grammar:times", "turbo-grammar:timez", 1)).unwrap();
    assert_ne!(with(&roots), base);

    // A CRLF checkout of the same text.
    fs::write(&times, text.replace('\n', "\r\n")).unwrap();
    assert_eq!(with(&roots), base);

    // A renamed file, and an added one.
    fs::write(&times, &text).unwrap();
    fs::rename(&times, root.join("times2.rs")).unwrap();
    assert_ne!(with(&roots), base);
    fs::rename(root.join("times2.rs"), &times).unwrap();
    fs::write(root.join("extra.rs"), "").unwrap();
    assert_ne!(with(&roots), base);

    // Hidden files, such as an editor's swap file, are not sources.
    fs::remove_file(root.join("extra.rs")).unwrap();
    fs::write(root.join(".times.rs.swp"), "x").unwrap();
    assert_eq!(with(&roots), base);
}

/// Every directory under `dir`, itself included.
fn directories(dir: &Path, out: &mut Vec<PathBuf>) {
    out.push(dir.to_owned());
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_dir() {
            directories(&entry.path(), out);
        }
    }
}

/// The rule that sets a time's grain is two directories down
/// (`time/resolve/points.rs`). A new grain there, such as the day grain
/// of a shifted date or the second grain of the end of a day, changes the
/// rows the annotator writes, so it has to be a new version: the
/// fingerprint reads every directory of the sources, however deep.
#[test]
fn a_change_in_any_directory_of_the_sources_moves_the_fingerprint() {
    let roots = roots();
    let base = source_digest::digest(&roots).unwrap();
    let root = scratch("time_version_directories");
    copy_tree(&roots[0].1, &root);
    let with = |roots: &[Root]| source_digest::digest(&swapped(roots, "grammar", &root)).unwrap();

    let mut dirs = Vec::new();
    directories(&root, &mut dirs);
    assert!(dirs.contains(&root.join("time").join("resolve")), "{dirs:?}");
    let mut changed = 0;
    for dir in &dirs {
        let mut files: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_file()).collect();
        files.sort();
        let Some(file) = files.first() else { continue };
        let bytes = fs::read(file).unwrap();
        fs::write(file, [bytes.as_slice(), b"\n// one more line\n"].concat()).unwrap();
        assert_ne!(with(&roots), base, "a change to {} is not in the fingerprint", file.display());
        fs::write(file, bytes).unwrap();
        changed += 1;
    }
    assert!(changed > 20, "expected a file in most of {} directories, changed {changed}", dirs.len());
    assert_eq!(with(&roots), base, "every file is back as it was");

    // The resolver itself: one grain for another.
    let points = root.join("time").join("resolve").join("points.rs");
    let text = fs::read_to_string(&points).unwrap();
    assert!(text.contains("TimeGrain::Day"), "the shifted date's grain is set in points.rs");
    fs::write(&points, text.replacen("TimeGrain::Day", "TimeGrain::Week", 1)).unwrap();
    assert_ne!(with(&roots), base);
    fs::write(&points, &text).unwrap();

    // The same file one directory up is another source tree.
    fs::rename(&points, root.join("time").join("points.rs")).unwrap();
    assert_ne!(with(&roots), base);

    // Identical twins: moving one twin to a new directory changes only its
    // path, never the basename or the bytes, so the digest must move.
    for dir in ["d1", "d2"] {
        let dir = root.join(dir);
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("x.rs"), "twin\n").unwrap();
    }
    let twins = with(&roots);
    let d3 = root.join("d3");
    fs::create_dir(&d3).unwrap();
    fs::rename(root.join("d2").join("x.rs"), d3.join("x.rs")).unwrap();
    assert_ne!(with(&roots), twins, "moving a twin file must move the fingerprint");
}

#[test]
fn the_fingerprint_depends_on_root_names_and_order() {
    let a = scratch("time_version_root_a");
    let b = scratch("time_version_root_b");
    fs::write(a.join("x.rs"), "a").unwrap();
    fs::write(b.join("x.rs"), "b").unwrap();
    let ab = [("a".to_owned(), a.clone()), ("b".to_owned(), b.clone())];
    let ba = [("b".to_owned(), b.clone()), ("a".to_owned(), a.clone())];
    let renamed = [("c".to_owned(), a), ("b".to_owned(), b)];
    let digest = source_digest::digest(&ab).unwrap();
    assert_ne!(digest, source_digest::digest(&ba).unwrap());
    assert_ne!(digest, source_digest::digest(&renamed).unwrap());
}

#[test]
fn dependency_tables_are_read_and_others_are_not() {
    let dir = scratch("time_version_manifests");
    let make = |name: &str, manifest: &str| {
        let crate_dir = dir.join(name);
        fs::create_dir_all(crate_dir.join("src")).unwrap();
        fs::write(crate_dir.join("Cargo.toml"), manifest).unwrap();
    };
    make(
        "top",
        "[package]\nname = \"top\"\n\n[dependencies]\n# path = \"../commented\"\nxpath = { path = \"../plain\" }\n\
         \n[target.'cfg(unix)'.dependencies]\nunixy = { path = \"../unixy\" }\n\n[dependencies.tabled]\npath = \"../tabled\"\n\
         \n[dev-dependencies]\ntesty = { path = \"../testy\" }\n\n[build-dependencies]\nbuildy = { path = \"../buildy\" }\n",
    );
    for name in ["plain", "unixy", "tabled", "testy", "buildy", "commented"] {
        let deps = if name == "plain" { "[dependencies]\ntop = { path = \"../top\" }\n" } else { "" };
        make(name, &format!("[package]\nname = \"{name}\"\n\n{deps}"));
    }
    let (roots, manifests) = source_digest::dependency_roots(&dir.join("top")).unwrap();
    let names: Vec<_> = roots.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["top", "plain", "unixy", "tabled"]);
    assert_eq!(manifests.len(), 4);
}
