//! The keep-new-lines tokenizers keep every line break (LF, VT, FF, CR,
//! NEL, LS, PS); the checked in JVM goldens were made by an OpenNLP that
//! keeps only CR and LF. On the `edge/line-separators` input, which holds
//! the other breaks, the differential must report that intended
//! divergence as documented, not as a divergence to look into, for both
//! the whitespace and the simple tokenizer. A text whose only breaks
//! are CR and LF still compares exactly.

use turbo_fuzz::differential::read_golden;
use turbo_fuzz::runs::Outcome;
use turbo_fuzz::{Resources, runs};

fn check(run_name: &str, id: &str) -> Outcome {
    let data = turbo_goldens::data_dir();
    let golden = read_golden(&data.join("tokenize").join(run_name).join("edge").join(format!("{id}.golden")))
        .unwrap_or_else(|e| panic!("{run_name}/{id}: {e}"));
    let text = golden.input_text(&data).unwrap_or_else(|e| panic!("{run_name}/{id}: {e}"));
    let run = runs::open("tokenize", run_name, &Resources::new("unused-model-directory"))
        .unwrap_or_else(|e| panic!("{run_name}: {e}"));
    run.check(&text, &golden).outcome
}

#[test]
fn whitespace_keep_new_lines_reports_the_line_break_set_as_documented() {
    let out = check("whitespace+keep-new-lines", "line-separators");
    let Outcome::Documented(what) = &out else {
        panic!("whitespace+keep-new-lines on line-separators: {out}");
    };
    assert!(what.contains("only CR and LF"), "{what}");
}

#[test]
fn simple_keep_new_lines_reports_the_line_break_set_as_documented() {
    let out = check("simple+keep-new-lines", "line-separators");
    let Outcome::Documented(what) = &out else {
        panic!("simple+keep-new-lines on line-separators: {out}");
    };
    assert!(what.contains("only CR and LF"), "{what}");
}

#[test]
fn whitespace_keep_new_lines_still_matches_on_cr_and_lf_only() {
    assert_eq!(check("whitespace+keep-new-lines", "crlf"), Outcome::Match);
    assert_eq!(check("whitespace+keep-new-lines", "lone-cr"), Outcome::Match);
}

#[test]
fn no_checked_in_keep_new_lines_golden_is_a_divergence() {
    let data = turbo_goldens::data_dir();
    for run_name in ["whitespace+keep-new-lines", "simple+keep-new-lines"] {
        let dir = data.join("tokenize").join(run_name).join("edge");
        let mut ids: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|x| x == "golden"))
            .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
            .collect();
        ids.sort();
        assert_eq!(ids.len(), 34, "{run_name}");
        for id in ids {
            let out = check(run_name, &id);
            assert!(!matches!(out, Outcome::Divergence(_)), "{run_name}/{id}: {out}");
        }
    }
}

/// The run and the golden of `id`, for tampering.
fn open(run_name: &str, id: &str) -> (Box<dyn runs::Run>, turbo_goldens::Golden, String) {
    let data = turbo_goldens::data_dir();
    let golden = read_golden(&data.join("tokenize").join(run_name).join("edge").join(format!("{id}.golden"))).unwrap();
    let text = golden.input_text(&data).unwrap();
    let run = runs::open("tokenize", run_name, &Resources::new("unused-model-directory")).unwrap();
    (run, golden, text)
}

#[test]
fn a_golden_of_another_text_is_not_documented_as_the_line_break_set() {
    for id in ["line-separators", "lone-cr"] {
        let (run, mut golden, text) = open("whitespace+keep-new-lines", id);
        golden.header.input.sha256[0] ^= 1;
        let out = run.check(&text, &golden).outcome;
        assert!(matches!(out, Outcome::Divergence(_)), "{id}: {out}");
    }
}

#[test]
fn a_golden_without_tokens_stays_a_divergence() {
    let (run, mut golden, text) = open("whitespace+keep-new-lines", "line-separators");
    golden.layers.retain(|l| l.id != "turbo:tokens");
    let out = run.check(&text, &golden).outcome;
    assert!(matches!(out, Outcome::Divergence(_)), "{out}");
}

#[test]
fn the_simple_note_on_cr_and_lf_only_does_not_name_the_break_set() {
    let data = turbo_goldens::data_dir();
    let dir = data.join("tokenize").join("simple+keep-new-lines").join("edge");
    let mut seen = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|x| x != "golden") {
            continue;
        }
        let id = path.file_stem().unwrap().to_string_lossy().into_owned();
        let (run, golden, text) = open("simple+keep-new-lines", &id);
        if text.chars().any(|c| matches!(c, '\u{B}' | '\u{C}' | '\u{85}' | '\u{2028}' | '\u{2029}')) {
            continue;
        }
        if let Outcome::Documented(what) = run.check(&text, &golden).outcome {
            assert!(!what.contains("only CR and LF"), "{id}: {what}");
            seen += 1;
        }
    }
    assert!(seen > 0, "no CR/LF-only simple+keep-new-lines golden is documented");
}

#[test]
fn the_simple_run_refuses_a_golden_of_another_text_or_without_tokens() {
    for id in ["line-separators", "crlf"] {
        let (run, mut golden, text) = open("simple+keep-new-lines", id);
        golden.header.input.sha256[0] ^= 1;
        let out = run.check(&text, &golden).outcome;
        assert!(matches!(out, Outcome::Divergence(_)), "{id}: {out}");
    }
    let (run, mut golden, text) = open("simple+keep-new-lines", "line-separators");
    golden.layers.retain(|l| l.id != "turbo:tokens");
    let out = run.check(&text, &golden).outcome;
    assert!(matches!(out, Outcome::Divergence(_)), "{out}");
}
