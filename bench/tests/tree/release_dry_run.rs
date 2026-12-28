//! A release dry run on main that fails opens or comments on a tracked
//! issue (docs/release.md). Checked from the committed text of the
//! release workflow:
//!
//! - the report job needs every job a dry run runs and a tag's publish
//!   step waits on, so a lane added later cannot fail unreported. That is
//!   every job but the report itself, the macOS build's attempts and
//!   their runner probes, which `macos-arm64-check` stands for, and the
//!   jobs that run on a tag only;
//! - the macOS build is asked for again only after a probe found the
//!   attempt before it abandoned, up to the attempts that
//!   scripts/check-release-macos.sh reads, each running the same steps;
//! - it runs on every dry run on main, daily or started by hand, that was
//!   not cancelled as a whole, whatever its lanes' results, and it is the
//!   only job that writes issues;
//! - it hands the lanes' results to scripts/report-release-dry-run.sh,
//!   whose own test runs in ci.yml.

use crate::common::workspace;
use crate::device_nightly::{jobs, key, uncommented};

const WORKFLOW: &str = ".github/workflows/release.yml";
const REPORT: &str = "report-release-dry-run";
const MACOS_CHECK: &str = "macos-arm64-check";
const MACOS_GATE: &str = "scripts/check-release-macos.sh";
/// The jobs that run on a tag only, which the report does not need, each
/// with why.
const TAG_ONLY: [(&str, &str); 3] = [
    ("image-manifest", "it runs on a tag only"),
    ("publish", "it runs on a tag only"),
    ("pypi", "it runs only after a successful tag publish"),
];

fn read(path: &str) -> String {
    std::fs::read_to_string(workspace().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn job<'a>(jobs: &'a [(&str, String)], id: &str) -> &'a str {
    jobs.iter().find(|(j, _)| *j == id).unwrap_or_else(|| panic!("{WORKFLOW} has no job {id}")).1.as_str()
}

/// The job ids in a `needs` value, one id or a `[a, b]` list, sorted.
fn needs(value: &str) -> Vec<&str> {
    let mut ids: Vec<&str> =
        value.trim_matches(['[', ']']).split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    ids.sort_unstable();
    ids
}

/// The macOS build's attempts, in order, as the gate reads them.
fn macos_attempts() -> Vec<String> {
    let gate = read(MACOS_GATE);
    let list = gate
        .lines()
        .find_map(|l| l.strip_prefix("attempts=("))
        .unwrap_or_else(|| panic!("{MACOS_GATE} lists no attempts"));
    let attempts: Vec<String> = list.trim_end_matches(')').split_whitespace().map(str::to_string).collect();
    assert!(attempts.len() > 1, "{MACOS_GATE} reads one attempt only: {attempts:?}");
    attempts
}

/// The attempts and the probe after each attempt but the last, sorted:
/// the jobs `macos-arm64-check` stands for.
fn macos_jobs() -> Vec<String> {
    let attempts = macos_attempts();
    let probes = attempts[..attempts.len() - 1].iter().map(|a| format!("{a}-abandoned"));
    let mut all: Vec<String> = attempts.iter().cloned().chain(probes).collect();
    all.sort_unstable();
    all
}

#[test]
fn the_report_needs_every_lane_of_the_dry_run() {
    let code = uncommented(&read(WORKFLOW));
    let jobs = jobs(&code);
    let macos = macos_jobs();
    let mut lanes: Vec<&str> = jobs
        .iter()
        .map(|(id, _)| *id)
        .filter(|id| *id != REPORT && TAG_ONLY.iter().all(|(n, _)| n != id) && !macos.iter().any(|m| m == id))
        .collect();
    lanes.sort_unstable();
    assert_eq!(
        needs(&key(job(&jobs, REPORT), "needs")),
        lanes,
        "{REPORT} must need every job of {WORKFLOW} but itself, {TAG_ONLY:?} and the macOS jobs {macos:?}"
    );
    // Each job left out still is what it is left out for.
    assert_eq!(
        needs(&key(job(&jobs, MACOS_CHECK), "needs")),
        macos,
        "{MACOS_CHECK} no longer stands for the macOS build's attempts and their probes"
    );
    for id in ["image-manifest", "publish"] {
        let when = key(job(&jobs, id), "if");
        assert!(when.contains("github.event_name == 'push'"), "{id} no longer runs on a tag only: {when}");
    }
    let pypi = job(&jobs, "pypi");
    assert_eq!(needs(&key(pypi, "needs")), ["publish"]);
    assert_eq!(
        key(pypi, "if"),
        "${{ github.event_name == 'push' && github.ref_type == 'tag' && needs.publish.result == 'success' }}",
        "PyPI must not run during a dry run or before a successful tag publish"
    );
}

#[test]
fn the_macos_build_is_asked_for_again_only_after_no_runner_took_it() {
    let code = uncommented(&read(WORKFLOW));
    let jobs = jobs(&code);
    let attempts = macos_attempts();
    let steps = "- uses: actions/checkout@v4 - uses: ./.github/actions/release-macos-arm64";
    for (i, attempt) in attempts.iter().enumerate() {
        let this = job(&jobs, attempt);
        assert_eq!(key(this, "runs-on"), "macos-15", "{attempt} must ask for the hosted macOS runner");
        if i == 0 {
            assert_eq!(key(this, "steps"), format!("&macos-arm64-steps {steps}"), "{attempt} runs other steps");
            assert!(!this.contains("    needs:") && !this.contains("    if:"), "the first attempt waits on nothing");
        } else {
            let probe = format!("{}-abandoned", attempts[i - 1]);
            assert_eq!(key(this, "steps"), "*macos-arm64-steps", "{attempt} must run the first attempt's steps");
            assert_eq!(needs(&key(this, "needs")), [probe.as_str()], "{attempt} must follow the probe {probe}");
            assert_eq!(
                key(this, "if"),
                format!(
                    "\"${{{{ !cancelled() && needs.{probe}.result == 'success' && needs.{probe}.outputs.abandoned == 'true' }}}}\""
                ),
                "{attempt} may run only when {probe} found the attempt before it abandoned"
            );
        }
        if i + 1 == attempts.len() {
            continue;
        }
        // The probe's `if:` is checked by scripts/ci-runner-abandoned-condition-test.sh.
        let probe_id = format!("{attempt}-abandoned");
        let probe = job(&jobs, &probe_id);
        assert_eq!(needs(&key(probe, "needs")), [attempt.as_str()], "{probe_id} must follow {attempt}");
        assert_eq!(key(probe, "runs-on"), "ubuntu-24.04");
        assert!(
            probe.contains(&format!("\n        run: scripts/ci-runner-abandoned.sh {attempt} >> \"$GITHUB_OUTPUT\"\n")),
            "{probe_id} must probe {attempt}"
        );
        assert!(
            probe.contains("\n        if: steps.probe.outputs.abandoned == 'true'\n        run: sleep 2400\n"),
            "{probe_id} must wait for the hosted macOS runners before the next attempt, and only then"
        );
        let test = read("scripts/check-release-macos-test.sh");
        assert!(
            test.contains(&format!("\"$workflow\" {probe_id} {attempt}\n")),
            "scripts/check-release-macos-test.sh does not check {probe_id}'s condition"
        );
    }
    // Every macOS job is an attempt, and the build's steps are one action.
    for (id, text) in &jobs {
        if text.contains("    runs-on: macos") {
            assert!(attempts.iter().any(|a| a == id), "{id} runs on macOS but the gate does not read it");
        }
    }
    let action = read(".github/actions/release-macos-arm64/action.yml");
    assert!(action.contains("\n  using: composite\n"), "the macOS build's steps are a composite action");
    assert!(action.contains("- uses: actions/upload-artifact@"), "the macOS build uploads no archive");
}

#[test]
fn only_a_dry_run_on_main_files_issues() {
    let code = uncommented(&read(WORKFLOW));
    let jobs = jobs(&code);
    let report = job(&jobs, REPORT);
    assert_eq!(key(report, "runs-on"), "ubuntu-24.04");
    assert_eq!(
        key(report, "if"),
        "${{ !cancelled() && (github.event_name == 'schedule' || github.event_name == 'workflow_dispatch') && \
         github.ref == 'refs/heads/main' }}",
        "{REPORT} must run on every dry run on main that was not cancelled as a whole"
    );
    assert!(report.contains("\n      issues: write\n"), "{REPORT} cannot file an issue");
    assert_eq!(code.matches("issues: write").count(), 1, "only {REPORT} may write issues");
    assert!(report.contains("\n          RESULTS: ${{ toJSON(needs) }}\n"), "{REPORT} must hand over every lane");
    assert!(
        report.contains("\n        run: bash scripts/report-release-dry-run.sh \"$RESULTS\"\n"),
        "{REPORT} must run the reporter on the lanes"
    );
    let test = "scripts/report-release-dry-run-test.sh";
    // The lint job runs it through its lane script (docs/ci-shortcuts.md).
    assert!(read("scripts/lane-lint.sh").contains(&format!("\n{test}\n")), "the lint lane does not run {test}");
    assert!(workspace().join(test).is_file(), "{test} is missing");
}
