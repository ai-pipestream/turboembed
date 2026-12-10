//! The list of intended differences that wait on OpenNLP (#2479,
//! `turbo_goldens::expect::upstream`) stays true to the tree: every golden
//! an entry names is checked in and still holds the old output, every
//! waiver an entry names is a function that names the entry, and no file
//! waives by the list without being named. The goldens are read here as
//! records of what they hold; nothing compares the port with them.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use turbo_goldens::expect::jvm_token_spans;
use turbo_goldens::expect::upstream::{
    ALL, BILOU_DECODE, IntendedDivergence, KEEP_EVERY_LINE_BREAK, SIMPLE_KEEP_NEW_LINES, TRACKING_ISSUE, inputs,
};
use turbo_goldens::{Golden, data_dir, segmentation_shapes};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The constant of `entry` as a waiver writes it.
fn constant(entry: &IntendedDivergence) -> String {
    entry.id.to_uppercase().replace('-', "_")
}

#[test]
fn every_entry_is_named_once_and_says_what_differs() {
    let ids: BTreeSet<&str> = ALL.iter().map(|e| e.id).collect();
    assert_eq!(ids.len(), ALL.len(), "an id is used twice");
    let fixes: BTreeSet<u32> = ALL.iter().map(|e| e.fix).collect();
    assert_eq!(fixes.len(), ALL.len(), "a fix is listed twice");
    for e in ALL {
        assert!(e.id.bytes().all(|b| b.is_ascii_lowercase() || b == b'-'), "{}", e.id);
        assert!(e.what.contains("; "), "{}: what the port does, then what the goldens hold", e.id);
        assert_eq!(e.tag(), format!("intended divergence {} (#{}, waits on OpenNLP, #{TRACKING_ISSUE})", e.id, e.fix));
        assert!(e.goldens.is_sorted() && e.waived_by.is_sorted(), "{}: keep the lists sorted", e.id);
        // Nothing to waive where no golden holds the old output.
        assert!(!e.goldens.is_empty() || e.waived_by.is_empty(), "{}", e.id);
    }
    assert_eq!(TRACKING_ISSUE, 2479);
}

#[test]
fn every_golden_an_entry_names_is_checked_in() {
    for e in ALL {
        for g in e.goldens {
            assert!(data_dir().join(g).is_file(), "{}: {g} is not a checked in golden", e.id);
        }
    }
}

#[test]
fn every_waiver_an_entry_names_is_a_function_that_names_the_entry() {
    for e in ALL {
        for (file, function) in e.waived_by {
            let text = std::fs::read_to_string(root().join(file)).unwrap_or_else(|err| panic!("{file}: {err}"));
            assert!(text.contains(&format!("fn {function}(")), "{}: {file} has no fn {function}", e.id);
            assert!(text.contains(&constant(e)), "{}: {file} does not name {}", e.id, constant(e));
        }
    }
}

/// The Rust files under `dir`, outside build output and the golden data.
fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if path.is_dir() {
            if !matches!(name.as_str(), "target" | "data" | ".git") {
                rust_files(&path, out);
            }
        } else if name.ends_with(".rs") {
            out.push(path);
        }
    }
}

#[test]
fn no_file_names_an_entry_without_being_listed_as_its_waiver() {
    // The list, and the tests of the list and of the tags its waivers print.
    let own = [
        "analysis/fuzz/tests/intended_divergences.rs",
        "analysis/goldens/src/expect/upstream.rs",
        "analysis/goldens/tests/upstream.rs",
    ];
    let mut files = Vec::new();
    rust_files(&root().join("analysis"), &mut files);
    assert!(files.len() > 500, "only {} files scanned", files.len());
    let mut named: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    for path in files {
        let rel = path.strip_prefix(root()).unwrap().to_string_lossy().replace('\\', "/");
        if own.contains(&rel.as_str()) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        // Only a file that imports from the list can waive by it; a
        // constant of the same name elsewhere is another thing.
        if !text.contains("expect::upstream::") {
            continue;
        }
        for e in ALL {
            if text.contains(&constant(e)) {
                named.entry(e.id).or_default().insert(rel.clone());
            }
        }
    }
    for e in ALL {
        let listed: BTreeSet<String> = e.waived_by.iter().map(|(file, _)| (*file).to_owned()).collect();
        assert_eq!(named.remove(e.id).unwrap_or_default(), listed, "{}: the files that name it", e.id);
    }
}

#[test]
fn inputs_are_the_goldens_of_one_run() {
    let simple = "tokenize/simple+keep-new-lines/edge";
    assert_eq!(inputs(simple, &[&KEEP_EVERY_LINE_BREAK]), ["line-separators"]);
    assert_eq!(
        inputs(simple, &[&SIMPLE_KEEP_NEW_LINES, &KEEP_EVERY_LINE_BREAK, &KEEP_EVERY_LINE_BREAK]),
        ["leading-trailing", "line-separators", "whitespace-only"]
    );
    assert_eq!(inputs("tokenize/whitespace+keep-new-lines/edge", ALL.as_slice()), ["line-separators"]);
    // Another run, a run whose name only starts the same, and a golden a
    // directory further down are not inputs of the run.
    assert!(inputs("tokenize/whitespace/edge", ALL.as_slice()).is_empty());
    assert!(inputs("tokenize/simple", ALL.as_slice()).is_empty());
    assert!(inputs("codec/bilou", &[&BILOU_DECODE]).is_empty());
    assert_eq!(inputs("codec/bilou/codec", &[&BILOU_DECODE]), ["bilou"]);
}

/// The golden `name` under the data directory and its input text.
fn read(name: &str) -> (Golden, String) {
    let golden = Golden::read_with(data_dir().join(name), &segmentation_shapes()).unwrap_or_else(|e| panic!("{e}"));
    let text = golden.input_text(data_dir()).unwrap_or_else(|e| panic!("{name}: {e}"));
    (golden, text)
}

/// When this fails the goldens were made again from an OpenNLP that
/// keeps every line break: delete `KEEP_EVERY_LINE_BREAK` and follow the
/// steps on the tracking issue.
#[test]
fn the_line_break_goldens_still_have_no_token_for_a_break_beyond_cr_and_lf() {
    for name in KEEP_EVERY_LINE_BREAK.goldens {
        let (golden, text) = read(name);
        let spans = jvm_token_spans(&golden, &text).unwrap_or_else(|e| panic!("{name}: {e}"));
        let tokens: BTreeSet<&str> = spans.iter().map(|s| &text[s.utf8.0 as usize..s.utf8.1 as usize]).collect();
        // The input has no CR; its line feeds have their tokens.
        assert!(text.contains('\n') && tokens.contains("\n"), "{name}: no token for a line feed");
        for brk in ["\u{B}", "\u{C}", "\u{85}", "\u{2028}", "\u{2029}"] {
            assert!(text.contains(brk), "{name}: the input has no {brk:?}");
            assert!(!tokens.contains(brk), "{name}: a token for {brk:?}, so the upstream fix is in the goldens");
        }
    }
}

/// When this fails a tokenizer-abbreviations golden holds a split inside
/// a listed abbreviation, which `ABBREVIATION_JUMP` says none does: list
/// it there.
#[test]
fn no_abbreviation_golden_holds_a_split_after_a_jump() {
    let mut files = Vec::new();
    for set in ["abbreviations", "edge"] {
        let dir = data_dir().join("tokenize/tokenizer-abbreviations").join(set);
        for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|x| x == "golden") {
                files.push(format!("tokenize/tokenizer-abbreviations/{set}/{}", path.file_name().unwrap().display()));
            }
        }
    }
    assert_eq!(files.len(), 38);
    for name in files {
        let (golden, text) = read(&name);
        let spans = jvm_token_spans(&golden, &text).unwrap_or_else(|e| panic!("{name}: {e}"));
        for pair in spans.windows(2) {
            assert!(pair[0].utf16.1 <= pair[1].utf16.0, "{name}: {:?} overlaps {:?}", pair[0].utf16, pair[1].utf16);
        }
    }
}

/// The rows of the layer `id` of a golden's text, split at their tabs.
/// The bilou golden's layers are of no layer type, so `Golden::read` does
/// not take them; its outcome names need no unescaping.
fn rows<'t>(golden: &'t str, id: &str) -> Vec<Vec<&'t str>> {
    let mut lines = golden.lines().skip_while(|l| !l.starts_with(&format!("layer\t{id}\t")));
    assert!(lines.next().is_some(), "no layer {id}");
    lines.take_while(|l| *l != format!("end\t{id}")).map(|l| l.split('\t').collect()).collect()
}

/// The spans the bilou golden holds for the decode case whose outcomes
/// are exactly `outcomes`.
fn bilou_spans(golden: &str, outcomes: &[&str]) -> Vec<(u32, u32)> {
    let mut by_case: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for row in rows(golden, "turbo:decode-outcomes") {
        by_case.entry(row[0]).or_default().push(row[1]);
    }
    let cases: Vec<&str> = by_case.iter().filter(|(_, o)| o.as_slice() == outcomes).map(|(c, _)| *c).collect();
    let [case] = cases.as_slice() else { panic!("{outcomes:?} is {} decode cases", cases.len()) };
    let number = |field: &str| field.parse::<u32>().expect("a number");
    rows(golden, "turbo:decode-spans")
        .iter()
        .filter(|row| row[0] == *case)
        .map(|row| (number(row[1]), number(row[2])))
        .collect()
}

/// When this fails the bilou golden was made again from an OpenNLP whose
/// decode ends an open span: delete `BILOU_DECODE` and follow the steps
/// on the tracking issue.
#[test]
fn the_bilou_golden_still_drops_a_span_left_open() {
    let [name] = BILOU_DECODE.goldens else { panic!("one bilou golden") };
    let golden = std::fs::read_to_string(data_dir().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    // A valid sequence decodes to its span, so the cases are read right.
    assert_eq!(bilou_spans(&golden, &["a-start", "a-last"]), [(0, 2)]);
    assert_eq!(bilou_spans(&golden, &["a-unit"]), [(0, 1)]);
    // A span left open at the end, and one a second start replaces.
    assert_eq!(bilou_spans(&golden, &["a-start"]), []);
    assert_eq!(bilou_spans(&golden, &["a-start", "a-start"]), []);
}
