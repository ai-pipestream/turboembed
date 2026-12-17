//! A workflow names a pull request's base by its commit, never by its
//! branch.
//!
//! The branch of a stacked pull request's base is deleted when the base
//! merges. A run that was queued before that starts afterwards with the
//! old event: `github.base_ref` still holds the deleted branch, so a step
//! that reads `origin/$BASE_REF` fails with "unknown revision" and turns
//! the required check red on a head with no fault of its own (first seen
//! on the proto job's "whether the demo page's browser test runs"). The
//! base's commit, `github.event.pull_request.base.sha`, is in the same
//! event and outlives the branch, because the merge put it on main.

use crate::common::workspace;

/// How a workflow names a pull request's base by its branch.
const BY_BRANCH: [&str; 3] = ["github.base_ref", "GITHUB_BASE_REF", "github.event.pull_request.base.ref"];

/// The lines of `text` that name a pull request's base by its branch,
/// each as `path:line: text`. Comment lines are not read.
fn by_branch(path: &str, text: &str) -> Vec<String> {
    let lines = text.lines().enumerate().filter(|(_, line)| !line.trim_start().starts_with('#'));
    let named = lines.filter(|(_, line)| BY_BRANCH.iter().any(|name| line.contains(name)));
    named.map(|(at, line)| format!("{path}:{}: {}", at + 1, line.trim())).collect()
}

/// Every workflow and composite action of the repository, by its path.
fn workflows() -> Vec<String> {
    let mut found = Vec::new();
    let mut open = vec![workspace().join(".github/workflows"), workspace().join(".github/actions")];
    while let Some(dir) = open.pop() {
        for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
            let path = entry.unwrap().path();
            if path.is_dir() {
                open.push(path);
            } else if path.extension().is_some_and(|ext| ext == "yml" || ext == "yaml") {
                found.push(path.strip_prefix(workspace()).unwrap().to_string_lossy().replace('\\', "/"));
            }
        }
    }
    found.sort();
    found
}

#[test]
fn no_workflow_names_a_pull_requests_base_by_its_branch() {
    let files = workflows();
    assert!(files.iter().any(|path| path == ".github/workflows/ci.yml"), "{files:?}");
    let mut found = Vec::new();
    for path in &files {
        let text = std::fs::read_to_string(workspace().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"));
        found.extend(by_branch(path, &text));
    }
    assert!(
        found.is_empty(),
        "a base branch can be gone when the run starts; use github.event.pull_request.base.sha:\n  {}",
        found.join("\n  ")
    );
}

#[test]
fn a_base_named_by_its_branch_is_found_and_one_named_by_its_commit_is_not() {
    let step =
        "        env:\n          BASE_REF: ${{ github.base_ref }}\n        run: git diff \"origin/$BASE_REF...HEAD\"\n";
    assert_eq!(by_branch("w.yml", step), ["w.yml:2: BASE_REF: ${{ github.base_ref }}"]);
    assert_eq!(by_branch("w.yml", "        run: git diff \"origin/$GITHUB_BASE_REF...HEAD\"\n").len(), 1);
    assert_eq!(by_branch("w.yml", "          BASE: ${{ github.event.pull_request.base.ref }}\n").len(), 1);
    // The commit, the merge queue's own base, and a comment are not it.
    let sound = "          BASE: ${{ github.event.pull_request.base.sha }}\n          BASE_REF: ${{ github.event.merge_group.base_ref }}\n      # github.base_ref names a branch that may be gone\n";
    assert_eq!(by_branch("w.yml", sound), Vec::<String>::new());
}
