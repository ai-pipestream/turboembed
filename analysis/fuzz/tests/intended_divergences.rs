//! Every difference the keep-new-lines runs document on a checked in
//! golden is an intended divergence that waits on OpenNLP (#2479): its
//! note carries the tag of each entry of `turbo_goldens::expect::upstream`
//! that names the golden and of no other, and the goldens the entries
//! name for these runs are exactly the documented ones. A golden made
//! again from a fixed OpenNLP then matches, and this fails until its
//! entry is deleted.

use turbo_fuzz::differential::read_golden;
use turbo_fuzz::runs::Outcome;
use turbo_fuzz::{Resources, runs};
use turbo_goldens::expect::upstream::{ALL, KEEP_EVERY_LINE_BREAK, SIMPLE_KEEP_NEW_LINES, inputs};

const RUNS: [&str; 2] = ["whitespace+keep-new-lines", "simple+keep-new-lines"];

/// The outcome of `run_name` on each of its checked in edge goldens, by
/// input id, sorted.
fn outcomes(run_name: &str) -> Vec<(String, Outcome)> {
    let data = turbo_goldens::data_dir();
    let run = runs::open("tokenize", run_name, &Resources::new("unused-model-directory")).unwrap();
    let dir = data.join("tokenize").join(run_name).join("edge");
    let mut out = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|x| x != "golden") {
            continue;
        }
        let golden = read_golden(&path).unwrap_or_else(|e| panic!("{e}"));
        let text = golden.input_text(&data).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let id = path.file_stem().unwrap().to_string_lossy().into_owned();
        out.push((id, run.check(&text, &golden).outcome));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(out.len(), 34, "{run_name}");
    out
}

#[test]
fn the_documented_goldens_are_the_ones_the_entries_name() {
    for run_name in RUNS {
        let documented: Vec<String> = outcomes(run_name)
            .into_iter()
            .filter(|(_, outcome)| matches!(outcome, Outcome::Documented(_)))
            .map(|(id, _)| id)
            .collect();
        assert_eq!(documented, inputs(&format!("tokenize/{run_name}/edge"), ALL.as_slice()), "{run_name}");
    }
}

#[test]
fn each_documented_note_carries_the_tags_of_the_entries_that_name_its_golden() {
    let mut documented = 0;
    for run_name in RUNS {
        for (id, outcome) in outcomes(run_name) {
            let Outcome::Documented(what) = outcome else { continue };
            let golden = format!("tokenize/{run_name}/edge/{id}.golden");
            for entry in ALL {
                let names = entry.goldens.contains(&golden.as_str());
                assert_eq!(what.contains(&entry.tag()), names, "{golden}: {} in {what}", entry.id);
            }
            assert!(what.starts_with("intended divergence ") && what.contains("#2479"), "{golden}: {what}");
            documented += 1;
        }
    }
    assert_eq!(documented, 4);
}

#[test]
fn the_tag_says_which_fix_each_golden_waits_on() {
    let note = |run_name: &str, id: &str| {
        let found = outcomes(run_name).into_iter().find(|(i, _)| i == id).unwrap().1;
        let Outcome::Documented(what) = found else { panic!("{run_name}/{id}: {found}") };
        what
    };
    let (line_breaks, simple) = (KEEP_EVERY_LINE_BREAK.tag(), SIMPLE_KEEP_NEW_LINES.tag());
    assert_eq!(line_breaks, "intended divergence keep-every-line-break (#2466, waits on OpenNLP, #2479)");
    assert_eq!(simple, "intended divergence simple-keep-new-lines (#289, waits on OpenNLP, #2479)");
    for run_name in RUNS {
        let what = note(run_name, "line-separators");
        assert!(what.starts_with(&format!("{line_breaks}: ")) && !what.contains(&simple), "{run_name}: {what}");
    }
    // One-unit spans in place of two line feeds, and a recorded throw.
    for id in ["leading-trailing", "whitespace-only"] {
        let what = note("simple+keep-new-lines", id);
        assert!(what.starts_with(&format!("{simple}: ")) && !what.contains(&line_breaks), "{id}: {what}");
    }
}
