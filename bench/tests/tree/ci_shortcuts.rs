//! Lane reuse in the merge queue (docs/ci-shortcuts.md) skips only lanes
//! that are safe to skip. `.github/ci-shortcuts.json` names them; this
//! checks them against `.github/workflows/ci.yml`:
//!
//! - a reusable lane's result on one run stands for another run on the
//!   same tree: its steps and the scripts they call read nothing from the
//!   event, the base or another job, and it is one job named by its id
//!   (no matrix, no `name:`), so the jobs API lists it under that name;
//! - every listed lane skips on the reused list and needs the shortcuts
//!   job, no unlisted lane reads the list, and check needs them all;
//! - a lane a machine may run (`machine`) is reusable, and its job is
//!   setup actions and one step, `scripts/lane-<id>.sh`, so what a machine
//!   runs is what CI runs. The scripts that lane script names are held to
//!   the same rules as the job's own.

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
/// The actions a lane a machine may run uses to set up: they install
/// tools and restore caches, and run nothing of the lane.
const SETUP: &[&str] = &["actions/checkout@", "dtolnay/rust-toolchain@", "Swatinem/rust-cache@", "astral-sh/setup-uv@"];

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
    let listed = config["reusable"].as_array().is_some_and(|a| !a.is_empty() && a.iter().all(|v| v.is_string()));
    if !listed {
        found.push("ci-shortcuts.json: reusable is missing or empty".into());
    }
    let check_needs = job("check").and_then(|j| j.keys.get("needs")).cloned().unwrap_or_default();
    let in_check = |id: &str| check_needs.trim_matches(['[', ']']).split(',').any(|n| n.trim() == id);
    if !in_check("shortcuts") {
        found.push("check does not need shortcuts".into());
    }
    let skip = |id: &str| format!("!contains(fromJSON(needs.shortcuts.outputs.reused || '[]'), '{id}')");
    for &id in &reusable {
        let Some(j) = job(id) else {
            found.push(format!("{id}: listed as reused but no such job"));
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
        let text = "needs.shortcuts.outputs.reused";
        if j.lines.iter().any(|l| l.contains(text)) && !reusable.contains(&j.id) {
            found.push(format!("{}: reads the reused list but is not listed", j.id));
        }
    }
    for &id in &reusable {
        let Some(j) = job(id) else { continue };
        for key in ["name", "strategy"] {
            if j.keys.contains_key(key) {
                found.push(format!("{id}: reusable lanes have no {key}:"));
            }
        }
        let default_checkout = j
            .lines
            .iter()
            .skip_while(|line| **line != "    steps:")
            .skip(1)
            .filter(|line| !line.trim().is_empty() && !line.trim_start().starts_with('#'))
            .take(2)
            .collect::<Vec<_>>();
        if !matches!(default_checkout.as_slice(), [checkout, next]
            if checkout.starts_with("      - uses: actions/checkout@") && next.starts_with("      - "))
        {
            found.push(format!("{id}: first step must check out the workflow commit with default inputs"));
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
            let mut paths = named_paths(trimmed);
            let mut seen = Vec::new();
            while let Some(path) = paths.pop() {
                if seen.contains(&path) {
                    continue;
                }
                seen.push(path.clone());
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
                if path.starts_with("scripts/lane-") {
                    let code = body.lines().filter(|l| !l.trim_start().starts_with('#'));
                    paths.extend(code.flat_map(named_paths));
                }
            }
        }
    }
    found.extend(machine_findings(&jobs, config));
    found
}

/// The rules for the lanes a machine may run (docs/ci-shortcuts.md).
fn machine_findings(jobs: &[Job], config: &serde_json::Value) -> Vec<String> {
    let mut found = Vec::new();
    let reusable = list(config, "reusable");
    let machine = list(config, "machine");
    if !config["machine_platform"].as_str().is_some_and(|p| !p.is_empty()) {
        found.push("ci-shortcuts.json: machine_platform is missing".into());
    }
    let devices = config["devices"].as_object();
    let patterns_ok = |v: &serde_json::Value| {
        v.as_array().is_some_and(|a| !a.is_empty() && a.iter().all(|p| p.as_str().is_some_and(|p| p.starts_with('^'))))
    };
    if !devices.is_some_and(|d| !d.is_empty() && d.values().all(patterns_ok)) {
        found.push("ci-shortcuts.json: devices must map each device to anchored path patterns".into());
    }
    for &id in &machine {
        if !reusable.contains(&id) {
            found.push(format!("{id}: a machine may run it but it is not reusable"));
        }
        let Some(job) = jobs.iter().find(|j| j.id == id) else { continue };
        let steps: Vec<&str> = job
            .lines
            .iter()
            .skip_while(|line| **line != "    steps:")
            .skip(1)
            .map(|line| line.trim())
            .filter(|line| line.starts_with("- uses:") || line.starts_with("- run:") || line.starts_with("run:"))
            .collect();
        let lane = format!("run: scripts/lane-{id}.sh");
        let runs: Vec<&&str> = steps.iter().filter(|s| s.trim_start_matches("- ").starts_with("run:")).collect();
        if runs.len() != 1 || runs[0].trim_start_matches("- ") != lane {
            found.push(format!("{id}: a machine may run it, so its one run step must be `{lane}`"));
        }
        for step in steps.iter().filter_map(|s| s.strip_prefix("- uses:")) {
            if !SETUP.iter().any(|a| step.trim().starts_with(a)) {
                found.push(format!("{id}: a machine may run it, so it may not use {}", step.trim()));
            }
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
      - uses: actions/checkout@v7
      - uses: Swatinem/rust-cache@v2
        with:
          save-if: ${{ github.ref == 'refs/heads/main' }}
      - run: scripts/lane-lint.sh
  linux:
    needs: [changes, shortcuts]
    if: >-
      needs.changes.outputs.linux == 'true' &&
      !contains(fromJSON(needs.shortcuts.outputs.reused || '[]'), 'linux')
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@v7
      - run: cargo clippy
  check:
    needs: [shortcuts, lint, linux]
";

fn sample(workflow: &str, reusable: &[&str], scripts: &[(&str, &str)]) -> Vec<String> {
    let devices = serde_json::json!({ "cuda": ["^core/cuda/"] });
    let machine: Vec<&str> = reusable.iter().copied().filter(|l| *l == "lint").collect();
    let config = serde_json::json!({ "reusable": reusable, "machine": machine,
        "machine_platform": "Linux x86_64", "devices": devices });
    let scripts: Vec<(String, String)> = scripts.iter().map(|(p, b)| (p.to_string(), b.to_string())).collect();
    findings(workflow, &config, &move |path| scripts.iter().find(|(p, _)| p == path).map(|(_, b)| b.clone()))
}

#[test]
fn the_shortcut_rules_fire_on_each_unsafe_change() {
    let clean = [
        ("scripts/lane-lint.sh", "# calls scripts/old.sh no more\nscripts/clean.sh\n"),
        ("scripts/clean.sh", "cargo test\n"),
    ];
    let both = ["lint", "linux"];
    assert_eq!(sample(SAMPLE, &both, &clean), Vec::<String>::new());
    let has = |found: Vec<String>, text: &str| {
        assert!(found.iter().any(|f| f.contains(text)), "expected a finding with {text:?}, got {found:?}");
    };
    let alternate_ref = SAMPLE.replace(
        "      - uses: actions/checkout@v7",
        "      - uses: actions/checkout@v7\n        with:\n          ref: main",
    );
    has(sample(&alternate_ref, &both, &clean), "lint: first step must check out the workflow commit");
    // A reusable lane whose step reads the event or another job.
    let event = SAMPLE.replace("- run: scripts/lane-lint.sh", "- run: echo ${{ github.event_name }}");
    has(sample(&event, &both, &clean), "lint: reads github.event");
    let other = SAMPLE.replace("- run: scripts/lane-lint.sh", "- run: echo ${{ needs.changes.outputs.lanes }}");
    has(sample(&other, &both, &clean), "lint: reads needs.");
    // The job-level if: may read other jobs; a step's may not.
    let step_if = SAMPLE
        .replace("      - run: cargo clippy", "      - if: needs.changes.outputs.linux\n        run: cargo clippy");
    has(sample(&step_if, &both, &clean), "linux: reads needs.");
    // A script it calls that reads the event or the base.
    // A script it calls, or one its lane script calls, that reads the event or the base.
    let calls = ("scripts/lane-lint.sh", "scripts/clean.sh\n");
    has(
        sample(SAMPLE, &both, &[calls, ("scripts/clean.sh", "git diff origin/main\n")]),
        "scripts/clean.sh reads origin/",
    );
    has(sample(SAMPLE, &both, &[calls, ("scripts/clean.sh", "echo $GITHUB_EVENT_NAME\n")]), "GITHUB_EVENT");
    has(
        sample(SAMPLE, &both, &[("scripts/lane-lint.sh", "echo $GITHUB_EVENT_NAME\n")]),
        "lane-lint.sh reads GITHUB_EVENT",
    );
    // A lane a machine may run does more than its lane script.
    let machine = "a machine may run it, so its one run step must be `run: scripts/lane-lint.sh`";
    let extra = SAMPLE
        .replace("      - run: scripts/lane-lint.sh\n", "      - run: scripts/lane-lint.sh\n      - run: cargo test\n");
    has(sample(&extra, &both, &clean), machine);
    let multi = SAMPLE.replace(
        "      - run: scripts/lane-lint.sh\n",
        "      - name: lane\n        run: |\n          scripts/lane-lint.sh\n",
    );
    has(sample(&multi, &both, &clean), machine);
    let action = SAMPLE.replace(
        "      - run: scripts/lane-lint.sh\n",
        "      - uses: ./.github/actions/tests\n      - run: scripts/lane-lint.sh\n",
    );
    has(sample(&action, &both, &clean), "may not use ./.github/actions/tests");
    let config = serde_json::json!({ "reusable": ["linux"], "machine": ["lint"], "devices": { "cuda": ["core/"] } });
    let found = findings(SAMPLE, &config, &|_| Some(String::new()));
    has(found.clone(), "lint: a machine may run it but it is not reusable");
    has(found.clone(), "machine_platform is missing");
    has(found, "devices must map each device to anchored path patterns");
    has(sample(SAMPLE, &both, &[]), "not a committed file");
    // A lane that does not skip on the list, or is listed without a job.
    let no_skip = SAMPLE.replace("!contains(fromJSON(needs.shortcuts.outputs.reused || '[]'), 'lint')", "true");
    has(sample(&no_skip, &both, &clean), "lint: its if: does not skip");
    has(sample(SAMPLE, &["lint", "linux", "proto"], &clean), "proto: listed as reused but no such job");
    has(sample(SAMPLE, &["linux"], &clean), "lint: reads the reused list but is not listed");
    let no_needs = SAMPLE.replace("needs: [changes, shortcuts]", "needs: changes");
    has(sample(&no_needs, &both, &clean), "linux: does not need shortcuts");
    // A matrix lane is listed under another name by the jobs API.
    let named =
        SAMPLE.replace("  lint:\n    needs: shortcuts\n", "  lint:\n    name: lint (shard 1)\n    needs: shortcuts\n");
    has(sample(&named, &both, &clean), "lint: reusable lanes have no name:");
    // check stops waiting on a listed lane or the shortcuts job.
    let unchecked = SAMPLE.replace("needs: [shortcuts, lint, linux]", "needs: [lint]");
    let found = sample(&unchecked, &both, &clean);
    has(found.clone(), "check does not need shortcuts");
    has(found, "linux: check does not need it");
    has(sample(SAMPLE, &[], &clean), "reusable is missing or empty");
}
