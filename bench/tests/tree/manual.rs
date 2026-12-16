//! The manual under `manual/` is sound: every lesson is in `SUMMARY.md`
//! and every entry has its file, every lesson renders, every link leads
//! somewhere, every live block and setting is in `manual/blocks.md`, and
//! every code excerpt is still the text of the item it quotes
//! (`turbo-manual`, docs/manual.md). The lessons carry no host path
//! either. Each check is also seen to fail: a copy of the manual with one
//! fault planted is refused, with the fault's file and line.

use std::path::Path;

use turbo::record::HOST_PATHS;
use turbo_manual::{MANUAL_DIR, Options, check_dir, check_tree, embedded_files, files_in};

use crate::common::{scratch, workspace};

fn messages(root: &Path, dir: &Path) -> Vec<String> {
    check_dir(root, dir).iter().map(ToString::to_string).collect()
}

#[test]
fn the_manual_passes_every_check() {
    let problems: Vec<String> = check_tree(&workspace()).iter().map(ToString::to_string).collect();
    assert!(problems.is_empty(), "problems in the manual:\n  {}", problems.join("\n  "));
    let manual = turbo_manual::Manual::from_dir(&workspace().join(MANUAL_DIR), &Options::default()).unwrap();
    assert!(!manual.lessons.is_empty(), "the manual has no lesson");
    assert!(manual.lessons.iter().any(|lesson| !lesson.blocks.is_empty()), "no lesson carries a live block");
    assert!(manual.lessons.iter().any(|lesson| !lesson.excerpts.is_empty()), "no lesson quotes any code");
}

/// The lessons a binary carries are the lessons in the tree: the build
/// script that lists them has not gone stale.
#[test]
fn the_library_carries_the_lessons_of_the_tree() {
    let tree = files_in(&workspace().join(MANUAL_DIR)).unwrap();
    let built = embedded_files();
    assert_eq!(built.keys().collect::<Vec<_>>(), tree.keys().collect::<Vec<_>>());
    for (path, bytes) in &tree {
        assert!(built[path] == *bytes, "{path} in the library is not the file in the tree");
    }
}

#[test]
fn the_lessons_carry_no_host_path() {
    let mut hits = Vec::new();
    for (path, bytes) in files_in(&workspace().join(MANUAL_DIR)).unwrap() {
        let Ok(text) = std::str::from_utf8(&bytes) else { continue };
        for (n, line) in text.lines().enumerate() {
            if let Some(host) = HOST_PATHS.iter().find(|host| line.contains(*host)) {
                hits.push(format!("{MANUAL_DIR}/{path}:{}: {host}", n + 1));
            }
        }
    }
    assert!(hits.is_empty(), "host paths in the manual:\n  {}", hits.join("\n  "));
}

/// A copy of the manual in a scratch directory, with `change` applied to
/// the first lesson's text, checked against the real tree.
fn planted(name: &str, change: impl Fn(&Path, String) -> String) -> Vec<String> {
    let dir = scratch(name);
    let copy = dir.join(MANUAL_DIR);
    for (path, bytes) in files_in(&workspace().join(MANUAL_DIR)).unwrap() {
        std::fs::create_dir_all(copy.join(&path).parent().unwrap()).unwrap();
        std::fs::write(copy.join(&path), bytes).unwrap();
    }
    assert_eq!(messages(&workspace(), &copy), Vec::<String>::new(), "the copy is sound before the fault");
    let lesson = copy.join("start/first-call.md");
    let text = std::fs::read_to_string(&lesson).unwrap();
    std::fs::write(&lesson, change(&copy, text)).unwrap();
    messages(&workspace(), &copy)
}

fn lines(text: &str) -> usize {
    text.lines().count()
}

#[test]
fn a_lesson_missing_from_the_summary_fails() {
    let problems = planted("manual-unlisted", |copy, text| {
        std::fs::write(copy.join("start/unlisted.md"), "---\ntitle: Unlisted\n---\n\n# Unlisted\n").unwrap();
        text
    });
    assert_eq!(problems, ["start/unlisted.md: is not listed in SUMMARY.md, so no reader would find it"]);
}

#[test]
fn a_summary_entry_without_its_file_fails() {
    let problems = planted("manual-no-file", |copy, text| {
        let summary = copy.join("SUMMARY.md");
        let listed = std::fs::read_to_string(&summary)
            .unwrap()
            .replace("- [Views and offsets]()", "- [Views and offsets](start/views.md)");
        std::fs::write(summary, listed).unwrap();
        text
    });
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(problems[0].starts_with("SUMMARY.md:"), "{problems:?}");
    assert!(problems[0].ends_with("`start/views.md` is listed and there is no such file"), "{problems:?}");
}

#[test]
fn a_broken_link_fails() {
    let at = std::cell::Cell::new(0);
    let problems = planted("manual-lesson-link", |_, text| {
        at.set(lines(&text) + 2);
        format!("{text}\nSee [the next lesson](no-such-lesson.md).\n")
    });
    let at = at.get();
    assert_eq!(
        problems,
        [format!("start/first-call.md:{at}: `start/no-such-lesson.md` is not a lesson of the manual")]
    );
    let problems =
        planted("manual-repo-link", |_, text| format!("{text}\nSee [the flags](../../docs/no-such-page.md).\n"));
    assert_eq!(
        problems,
        [format!("start/first-call.md:{at}: `docs/no-such-page.md` does not exist in the repository")]
    );
    let problems = planted("manual-heading-link", |_, text| format!("{text}\nSee [above](#no-such-heading).\n"));
    assert_eq!(problems, [format!("start/first-call.md:{at}: `#no-such-heading` is no heading of this lesson")]);
}

#[test]
fn a_drifted_excerpt_fails_and_prints_the_item() {
    let problems = planted("manual-excerpt", |_, text| {
        let drifted = text.replace(
            "rpc ModelInfer(ModelInferRequest) returns (ModelInferResponse) {}",
            "rpc ModelInfer(InferRequest) returns (InferResponse) {}",
        );
        assert_ne!(drifted, text, "the first lesson quotes ModelInfer");
        drifted
    });
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(problems[0].contains(
        "`server/proto/open_inference_grpc.proto`: the excerpt is not the text of `GRPCInferenceService.ModelInfer`"
    ));
    assert!(
        problems[0].ends_with("The item now reads:\nrpc ModelInfer(ModelInferRequest) returns (ModelInferResponse) {}"),
        "{problems:?}"
    );
}

#[test]
fn an_unknown_block_or_setting_fails() {
    let at = std::cell::Cell::new(0);
    let problems = planted("manual-block", |_, text| {
        at.set(lines(&text) + 2);
        format!("{text}\n```turbo figure no-such-figure\n```\n\n```turbo run embed\ntexts: plural\n```\n")
    });
    let at = at.get();
    assert_eq!(problems.len(), 2, "{problems:?}");
    assert!(problems[0].starts_with(&format!(
        "start/first-call.md:{at}: `no-such-figure` is not a figure block in `manual/blocks.md`"
    )));
    assert!(
        problems[1].starts_with(&format!("start/first-call.md:{}: `texts` is not a setting of `run embed`", at + 4))
    );
}
