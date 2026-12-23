//! The nightly device suites (.github/workflows/device-nightly.yml, #2910)
//! stay what they were added as, checked from the committed text:
//!
//! - they never gate a merge: the workflow has no merge-queue, push or
//!   reusable-workflow event, no job that could stand in for the required
//!   `check`, and ci.yml neither calls it nor names its runners;
//! - they take nothing from the merge queue: a device job goes only where
//!   its own repository variable sends it, by default to runners labelled
//!   `turbo-device`, never to the `turbo-ci` runners or `TURBO_CI_LINUX`,
//!   and a lane with no variable set is skipped;
//! - a lane waits for an idle device before its suite, and the suite
//!   requires the device (`TURBO_TEST_REQUIRE_*=1`), so a skip cannot pass;
//! - a pull request reaches the devices only by label and never from a
//!   fork, and only a run on main files or closes issues, from a hosted
//!   runner, on a passing night as well as a failing one;
//! - the scripts' own tests run in ci.yml, and the runner README names
//!   the labels and variables the workflow uses.

use crate::common::workspace;

const WORKFLOW: &str = ".github/workflows/device-nightly.yml";
/// Each device lane: its job, its repository variable, its device label.
const LANES: [(&str, &str, &str); 2] =
    [("cuda", "TURBO_DEVICE_CUDA", "cuda"), ("levelzero", "TURBO_DEVICE_LEVELZERO", "intel-gpu")];

fn read(path: &str) -> String {
    std::fs::read_to_string(workspace().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// The workflow without its comment lines, so a word in a comment is not
/// taken for a key.
pub(crate) fn uncommented(workflow: &str) -> String {
    workflow.lines().filter(|l| !l.trim_start().starts_with('#')).collect::<Vec<_>>().join("\n")
}

/// The text from the top-level key `key:` to the next top-level key.
fn top_level<'a>(code: &'a str, key: &str) -> &'a str {
    let start = code.find(&format!("\n{key}:\n")).unwrap_or_else(|| panic!("no top-level {key}:")) + 1;
    let rest = &code[start..];
    let end = rest
        .match_indices('\n')
        .map(|(i, _)| i + 1)
        .find(|&i| i > key.len() + 1 && rest[i..].starts_with(|c: char| c.is_ascii_alphabetic()))
        .unwrap_or(rest.len());
    &rest[..end]
}

/// The job ids, and each job's own text.
pub(crate) fn jobs(code: &str) -> Vec<(&str, String)> {
    let mut out: Vec<(&str, String)> = Vec::new();
    for line in top_level(code, "jobs").lines().skip(1) {
        let indent = line.len() - line.trim_start().len();
        if indent == 2 && line.ends_with(':') {
            out.push((line.trim().trim_end_matches(':'), String::new()));
        } else if let Some((_, text)) = out.last_mut() {
            text.push_str(line);
            text.push('\n');
        }
    }
    out
}

fn job(jobs: &[(&str, String)], id: &str) -> String {
    jobs.iter().find(|(j, _)| *j == id).unwrap_or_else(|| panic!("{WORKFLOW} has no job {id}")).1.clone()
}

/// The value of a job-level `key:`, folded to one line.
pub(crate) fn key(job: &str, key: &str) -> String {
    let mut lines = job.lines();
    let first = lines
        .by_ref()
        .find_map(|l| l.strip_prefix(&format!("    {key}:")))
        .unwrap_or_else(|| panic!("no job-level {key}: in\n{job}"));
    let mut value = first.trim().trim_start_matches(">-").to_string();
    for l in lines.take_while(|l| l.starts_with("      ")) {
        value.push(' ');
        value.push_str(l.trim());
    }
    value.trim().to_string()
}

#[test]
fn the_device_suites_never_gate_a_merge() {
    let code = uncommented(&read(WORKFLOW));
    let on = top_level(&code, "on");
    for event in ["merge_group", "workflow_call", "push", "pull_request_target", "workflow_run"] {
        assert!(!on.contains(event), "{WORKFLOW} must not start on {event}:\n{on}");
    }
    assert!(on.contains("schedule:") && on.contains("cron:"), "{WORKFLOW} has no nightly schedule:\n{on}");
    assert!(on.contains("workflow_dispatch:"), "{WORKFLOW} cannot be started by hand:\n{on}");
    // The branch rule requires a status named `check`: no job here may
    // report under that name.
    let jobs = jobs(&code);
    let ids: Vec<&str> = jobs.iter().map(|(id, _)| *id).collect();
    assert_eq!(ids, ["cuda", "levelzero", "report"], "the tree test knows these jobs of {WORKFLOW}");
    for (id, text) in &jobs {
        assert!(!text.contains("\n    name:") && !text.starts_with("    name:"), "job {id} renames itself");
    }
    // ci.yml may describe the device suites in a comment and runs their
    // scripts' tests; it must not call them or name their runners.
    let ci = uncommented(&read(".github/workflows/ci.yml"));
    for word in
        ["device-nightly.yml", "turbo-device", "TURBO_DEVICE_", "scripts/device-suite.sh", "scripts/device-idle.sh"]
    {
        assert!(!ci.contains(word), "ci.yml must not take in the device suites ({word})");
    }
}

#[test]
fn a_device_job_runs_only_on_its_own_runners() {
    let code = uncommented(&read(WORKFLOW));
    let jobs = jobs(&code);
    for (lane, variable, label) in LANES {
        let text = job(&jobs, lane);
        let runs_on = key(&text, "runs-on");
        let default = format!("[\"self-hosted\", \"turbo-device\", \"{label}\"]");
        assert_eq!(
            runs_on,
            format!("${{{{ fromJSON(vars.{variable} || '{default}') }}}}"),
            "{lane} must run where {variable} says, by default on {default}"
        );
        assert!(!text.contains("turbo-ci") && !text.contains("TURBO_CI_LINUX"), "{lane} names the queue's runners");
        assert!(!text.contains("ubuntu-") && !text.contains("concurrency:"), "{lane}:\n{text}");
        let when = key(&text, "if");
        assert!(
            when.starts_with(&format!("vars.{variable} != '' &&")),
            "{lane} must be skipped without {variable}: {when}"
        );
        // A pull request reaches a device by the label alone, and never from a fork.
        assert!(
            when.ends_with(
                "(github.event_name != 'pull_request' || (github.event.label.name == 'ci:devices' && \
                 github.event.pull_request.head.repo.fork != true))"
            ),
            "{lane}: {when}"
        );
        assert!(key(&text, "timeout-minutes").parse::<u32>().is_ok_and(|m| m <= 480), "{lane} has no time limit");
    }
    let on = top_level(&code, "on");
    assert!(
        on.contains("  pull_request:\n    types: [labeled]"),
        "a pull request starts a device run by label only:\n{on}"
    );
}

#[test]
fn a_lane_waits_for_its_device_and_requires_it() {
    let code = uncommented(&read(WORKFLOW));
    let jobs = jobs(&code);
    let suite = read("scripts/device-suite.sh");
    for (lane, variable, _) in LANES {
        let text = job(&jobs, lane);
        let idle = text
            .find(&format!("run: scripts/device-idle.sh {lane}\n"))
            .unwrap_or_else(|| panic!("{lane} does not wait"));
        let run = text
            .find(&format!("run: scripts/device-suite.sh {lane}\n"))
            .unwrap_or_else(|| panic!("{lane} runs no suite"));
        assert!(idle < run, "{lane} must wait for an idle device before its suite");
        assert!(!text.contains("continue-on-error"), "{lane} hides a failure");
        assert_eq!(
            key(&text, "outputs"),
            "outcome: ${{ steps.suite.outputs.outcome || steps.idle.outputs.outcome }}",
            "{lane} must hand its outcome to the report"
        );
        // Memory the device holds at rest differs by host: the cap comes from a repository variable.
        let cap = format!("DEVICE_IDLE_MAX_MEM_PCT: ${{{{ vars.{variable}_IDLE_MEM_PCT }}}}");
        assert!(key(&text, "env").contains(&cap), "{lane} must take its memory cap from the variable ({cap})");
        // So does how busy a steady service of the host's own keeps the device.
        let busy = format!("DEVICE_IDLE_MAX_UTIL: ${{{{ vars.{variable}_IDLE_UTIL_PCT }}}}");
        assert!(key(&text, "env").contains(&busy), "{lane} must take its busy cap from the variable ({busy})");
        let require = format!("export TURBO_TEST_REQUIRE_{}=1", lane.to_uppercase());
        assert!(suite.contains(&require), "scripts/device-suite.sh must require the {lane} device ({require})");
    }
    assert!(suite.contains("export TURBO_TEST_DEVICE=$lane"), "the suite must name its device");
    assert!(!suite.contains("TURBO_TEST_REQUIRE_CUDA=0") && !suite.contains("TURBO_TEST_REQUIRE_LEVELZERO=0"));
}

#[test]
fn only_a_run_on_main_files_issues() {
    let code = uncommented(&read(WORKFLOW));
    let jobs = jobs(&code);
    let report = job(&jobs, "report");
    assert_eq!(key(&report, "runs-on"), "ubuntu-24.04");
    assert_eq!(key(&report, "needs"), "[cuda, levelzero]");
    let when = key(&report, "if");
    assert!(
        when.starts_with("always() && github.event_name != 'pull_request' && github.ref == 'refs/heads/main' &&"),
        "{when}"
    );
    // A lane that passed closes its tracked issue, so a green night reports too.
    assert!(when.contains("contains(needs.*.result, 'success')"), "the report must run on a passing lane: {when}");
    assert!(report.contains("issues: write"), "the report cannot file an issue");
    // Nothing but the report may write: the device jobs run with the
    // workflow's read-only token.
    assert!(top_level(&code, "permissions").contains("contents: read"));
    assert_eq!(code.matches("issues: write").count(), 1);
    assert_eq!(code.matches(": write").count(), 1);
}

#[test]
fn the_scripts_are_tested_and_the_runners_are_documented() {
    // The lint job runs them through its lane script (docs/ci-shortcuts.md).
    let lint = read("scripts/lane-lint.sh");
    for test in ["scripts/device-idle-test.sh", "scripts/device-suite-test.sh", "scripts/report-device-nightly-test.sh"]
    {
        assert!(lint.contains(&format!("\n{test}\n")), "the lint lane does not run {test}");
        assert!(workspace().join(test).is_file(), "{test} is missing");
    }
    let readme = read(".github/runner/README.md");
    for (_, variable, label) in LANES {
        assert!(
            readme.contains(&format!("LABELS=turbo-device,{label}")),
            "the runner README has no {label} device runner"
        );
        assert!(
            readme.contains(&format!(
                "gh variable set {variable} --body '[\"self-hosted\", \"turbo-device\", \"{label}\"]'"
            )),
            "the runner README does not say how to set {variable}"
        );
        assert!(
            readme.contains(&format!("{variable}_IDLE_MEM_PCT")),
            "the runner README does not name {variable}_IDLE_MEM_PCT"
        );
        assert!(
            readme.contains(&format!("{variable}_IDLE_UTIL_PCT")),
            "the runner README does not name {variable}_IDLE_UTIL_PCT"
        );
    }
    for image in ["Dockerfile.cuda", "Dockerfile.intel-gpu"] {
        assert!(readme.contains(image), "the runner README does not name {image}");
        assert!(workspace().join(".github/runner").join(image).is_file(), "{image} is missing");
    }
}
