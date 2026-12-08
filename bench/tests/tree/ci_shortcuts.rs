//! The CI shortcuts (docs/ci-shortcuts.md) skip a lane only where that is
//! safe. `.github/ci-shortcuts.json` names the lanes; this checks them
//! against `.github/workflows/ci.yml`:
//!
//! - a reusable lane's result on one run stands for another run on the
//!   same tree: its steps and the scripts they call read nothing from the
//!   event, the base or another job, and it is one job named by its id
//!   (no matrix, no `name:`), so the jobs API lists it under that name;
//! - a waivable lane is a hosted Windows or macOS lane, the lanes that
//!   wait on GitHub's runners, never a Linux correctness lane;
//! - every listed lane skips on its own list and needs the shortcuts job,
//!   no unlisted lane reads a list, and check needs them all.

use std::collections::BTreeMap;

/// What a reusable lane must not read: the event, its refs, its base, or
/// another job's outputs. A cache's save condition is the one exception.
const EVENT_TEXT: &[&str] = &[
    "github.event",
    "github.base_ref",
    "github.head_ref",
    "github.ref",
    "GITHUB_EVENT",
    "GITHUB_BASE_REF",
    "GITHUB_HEAD_REF",
    "GITHUB_REF",
    "origin/",
    "needs.",
];
const SAVE_IF: &str = "save-if: ${{ github.ref == 'refs/heads/main' }}";

/// One job of the workflow: its id, its job-level keys and all its lines.
struct Job<'a> {
    id: &'a str,
    keys: BTreeMap<&'a str, String>,
    lines: Vec<&'a str>,
}

/// The workflow's jobs, in order. A job starts at a two-space `id:` line
/// under `jobs:`; a job-level key is a four-space `key:` line, with a
/// `>-` value folded from the deeper lines below it.
fn jobs(workflow: &str) -> Vec<Job<'_>> {
    let mut out: Vec<Job> = Vec::new();
    let mut inside = false;
    let mut folding: Option<&str> = None;
    for line in workflow.lines() {
        if line == "jobs:" {
            inside = true;
            continue;
        }
        if !inside {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        if indent == 2 && line.ends_with(':') && !line.trim_start().starts_with('#') {
            out.push(Job { id: line.trim().trim_end_matches(':'), keys: BTreeMap::new(), lines: Vec::new() });
            folding = None;
            continue;
        }
        let Some(job) = out.last_mut() else { continue };
        job.lines.push(line);
        if indent == 4 && !line.trim_start().starts_with('#') {
            folding = None;
            if let Some((key, value)) = line.trim().split_once(':') {
                let value = value.trim();
                if value == ">-" {
                    folding = Some(key);
                    job.keys.insert(key, String::new());
                } else {
                    job.keys.insert(key, value.trim_matches('"').to_string());
                }
            }
        } else if let Some(key) = folding.filter(|_| indent > 4) {
            let value = job.keys.get_mut(key).unwrap();
            if !value.is_empty() {
                value.push(' ');
            }
            value.push_str(line.trim());
        }
    }
    out
}

/// The `scripts/...` and `.github/...` paths a line names.
fn named_paths(line: &str) -> Vec<String> {
    line.split(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ';' | '(' | ')'))
        .filter(|w| w.starts_with("scripts/") || w.starts_with(".github/") || w.starts_with("./.github/"))
        .map(|w| w.trim_start_matches("./").trim_end_matches(['.', ',']).to_string())
        .collect()
}

fn list<'a>(config: &'a serde_json::Value, key: &str) -> Vec<&'a str> {
    config[key].as_array().map(|a| a.iter().filter_map(|v| v.as_str()).collect()).unwrap_or_default()
}

/// Every way the workflow and the config break the rules above. `read`
/// gives a committed file's text by its path from the workspace root.
fn findings(workflow: &str, config: &serde_json::Value, read: &dyn Fn(&str) -> Option<String>) -> Vec<String> {
    let mut found = Vec::new();
    let jobs = jobs(workflow);
    let job = |id: &str| jobs.iter().find(|j| j.id == id);
    let reusable = list(config, "reusable");
    let waivable = list(config, "waivable");
    for key in ["label", "waivers", "reusable", "waivable"] {
        let empty = match &config[key] {
            serde_json::Value::String(s) => s.is_empty(),
            serde_json::Value::Array(a) => a.is_empty() || a.iter().any(|v| !v.is_string()),
            _ => true,
        };
        if empty {
            found.push(format!("ci-shortcuts.json: {key} is missing or empty"));
        }
    }
    let check_needs = job("check").and_then(|j| j.keys.get("needs")).cloned().unwrap_or_default();
    let in_check = |id: &str| check_needs.trim_matches(['[', ']']).split(',').any(|n| n.trim() == id);
    if !in_check("shortcuts") {
        found.push("check does not need shortcuts".into());
    }
    for (kinds, output) in [(&reusable, "reused"), (&waivable, "waived")] {
        let skip = |id: &str| format!("!contains(fromJSON(needs.shortcuts.outputs.{output} || '[]'), '{id}')");
        for &id in kinds.iter() {
            let Some(j) = job(id) else {
                found.push(format!("{id}: listed as {output} but no such job"));
                continue;
            };
            if !in_check(id) {
                found.push(format!("{id}: check does not need it"));
            }
            let needs = j.keys.get("needs").map(String::as_str).unwrap_or("");
            if !needs.trim_matches(['[', ']']).split(',').any(|n| n.trim() == "shortcuts") {
                found.push(format!("{id}: does not need shortcuts"));
            }
            if !j.keys.get("if").is_some_and(|c| c.contains(&skip(id))) {
                found.push(format!("{id}: its if: does not skip on {}", skip(id)));
            }
        }
        for j in &jobs {
            let text = format!("needs.shortcuts.outputs.{output}");
            if j.lines.iter().any(|l| l.contains(&text)) && !kinds.contains(&j.id) {
                found.push(format!("{}: reads the {output} list but is not listed", j.id));
            }
        }
    }
    for &id in &reusable {
        let Some(j) = job(id) else { continue };
        for key in ["name", "strategy"] {
            if j.keys.contains_key(key) {
                found.push(format!("{id}: reusable lanes have no {key}:"));
            }
        }
        let mut folded = false;
        for line in &j.lines {
            let trimmed = line.trim();
            let indent = line.len() - line.trim_start().len();
            if indent == 4 {
                folded = trimmed.ends_with(">-");
            } else if folded && indent > 4 {
                continue;
            }
            let job_level = indent == 4 && ["if:", "needs:", "runs-on:"].iter().any(|k| trimmed.starts_with(k));
            if job_level || trimmed.starts_with('#') || trimmed == SAVE_IF {
                continue;
            }
            for text in EVENT_TEXT {
                if trimmed.contains(text) {
                    found.push(format!("{id}: reads {text}: {trimmed}"));
                }
            }
            for path in named_paths(trimmed) {
                let body = read(&path).or_else(|| read(&format!("{path}/action.yml")));
                let Some(body) = body else {
                    found.push(format!("{id}: names {path}, which is not a committed file"));
                    continue;
                };
                for text in EVENT_TEXT.iter().filter(|t| **t != "needs.") {
                    if body.contains(text) {
                        found.push(format!("{id}: {path} reads {text}"));
                    }
                }
            }
        }
    }
    for &id in &waivable {
        let Some(j) = job(id) else { continue };
        let runner = j.keys.get("runs-on").map(String::as_str).unwrap_or("");
        if !(runner.starts_with("windows-") || runner.starts_with("macos-")) {
            found.push(format!("{id}: waivable lanes run on a hosted Windows or macOS image, not {runner:?}"));
        }
    }
    found
}

fn workspace_file(path: &str) -> Option<String> {
    std::fs::read_to_string(crate::common::workspace().join(path)).ok()
}

#[test]
fn ci_shortcuts_skip_only_lanes_that_are_safe_to_skip() {
    let workflow = workspace_file(".github/workflows/ci.yml").unwrap();
    let config = serde_json::from_str(&workspace_file(".github/ci-shortcuts.json").unwrap()).unwrap();
    let found = findings(&workflow, &config, &workspace_file);
    assert!(found.is_empty(), "CI shortcut rules broken:\n  {}", found.join("\n  "));
}

/// A small workflow in the shape of ci.yml, one rule broken at a time.
const SAMPLE: &str = "jobs:
  shortcuts:
    runs-on: ubuntu-24.04
  lint:
    needs: shortcuts
    if: \"!contains(fromJSON(needs.shortcuts.outputs.reused || '[]'), 'lint')\"
    runs-on: ubuntu-24.04
    steps:
      - uses: Swatinem/rust-cache@v2
        with:
          save-if: ${{ github.ref == 'refs/heads/main' }}
      - run: scripts/clean.sh
  win:
    needs: [changes, shortcuts]
    if: >-
      needs.changes.outputs.windows == 'true' &&
      !contains(fromJSON(needs.shortcuts.outputs.waived || '[]'), 'win')
    runs-on: windows-2022
  check:
    needs: [shortcuts, lint, win]
";

fn sample(workflow: &str, reusable: &[&str], waivable: &[&str], scripts: &[(&str, &str)]) -> Vec<String> {
    let config = serde_json::json!({"label": "l", "waivers": ["w"], "reusable": reusable, "waivable": waivable});
    let scripts: Vec<(String, String)> = scripts.iter().map(|(p, b)| (p.to_string(), b.to_string())).collect();
    findings(workflow, &config, &move |path| scripts.iter().find(|(p, _)| p == path).map(|(_, b)| b.clone()))
}

#[test]
fn the_shortcut_rules_fire_on_each_unsafe_change() {
    let clean = [("scripts/clean.sh", "cargo test\n")];
    assert_eq!(sample(SAMPLE, &["lint"], &["win"], &clean), Vec::<String>::new());
    let has = |found: Vec<String>, text: &str| {
        assert!(found.iter().any(|f| f.contains(text)), "expected a finding with {text:?}, got {found:?}");
    };
    // A reusable lane whose step reads the event or another job.
    let event = SAMPLE.replace("- run: scripts/clean.sh", "- run: echo ${{ github.event_name }}");
    has(sample(&event, &["lint"], &["win"], &clean), "lint: reads github.event");
    let other = SAMPLE.replace("- run: scripts/clean.sh", "- run: echo ${{ needs.changes.outputs.lanes }}");
    has(sample(&other, &["lint"], &["win"], &clean), "lint: reads needs.");
    // A script it calls that reads the event or the base.
    has(sample(SAMPLE, &["lint"], &["win"], &[("scripts/clean.sh", "git diff origin/main\n")]), "reads origin/");
    has(sample(SAMPLE, &["lint"], &["win"], &[("scripts/clean.sh", "echo $GITHUB_EVENT_NAME\n")]), "GITHUB_EVENT");
    has(sample(SAMPLE, &["lint"], &["win"], &[]), "not a committed file");
    // A lane that skips on no list, or is listed without a job.
    let no_skip = SAMPLE.replace("!contains(fromJSON(needs.shortcuts.outputs.reused || '[]'), 'lint')", "true");
    has(sample(&no_skip, &["lint"], &["win"], &clean), "lint: its if: does not skip");
    has(sample(SAMPLE, &["lint", "proto"], &["win"], &clean), "proto: listed as reused but no such job");
    has(sample(SAMPLE, &[], &["win"], &clean), "lint: reads the reused list but is not listed");
    // A matrix lane is listed under another name by the jobs API.
    let named =
        SAMPLE.replace("  lint:\n    needs: shortcuts\n", "  lint:\n    name: lint (shard 1)\n    needs: shortcuts\n");
    has(sample(&named, &["lint"], &["win"], &clean), "lint: reusable lanes have no name:");
    // A waiver for a Linux lane.
    let linux = SAMPLE.replace("runs-on: windows-2022", "runs-on: ubuntu-24.04");
    has(sample(&linux, &["lint"], &["win"], &clean), "win: waivable lanes run on a hosted Windows or macOS image");
    // check stops waiting on a listed lane or the shortcuts job.
    let unchecked = SAMPLE.replace("needs: [shortcuts, lint, win]", "needs: [lint]");
    let found = sample(&unchecked, &["lint"], &["win"], &clean);
    has(found.clone(), "check does not need shortcuts");
    has(found, "win: check does not need it");
    let config_empty = serde_json::json!({"label": "", "waivers": [], "reusable": ["lint"], "waivable": ["win"]});
    let found = findings(SAMPLE, &config_empty, &|_| Some(String::new()));
    has(found.clone(), "label is missing or empty");
    has(found, "waivers is missing or empty");
}
