//! A release dry run on main that fails opens or comments on a tracked
//! issue (docs/release.md). Checked from the committed text of the
//! release workflow:
//!
//! - the report job needs every job a dry run runs and a tag's publish
//!   step waits on, so a lane added later cannot fail unreported. That is
//!   every job but the report itself, the macOS build with its runner
//!   probe and retry, which `macos-arm64-check` stands for, and the jobs
//!   that run on a tag only;
//! - it runs on every dry run on main, daily or started by hand, that was
//!   not cancelled as a whole, whatever its lanes' results, and it is the
//!   only job that writes issues;
//! - it hands the lanes' results to scripts/report-release-dry-run.sh,
//!   whose own test runs in ci.yml.

use crate::common::workspace;
use crate::device_nightly::{jobs, key, uncommented};

const WORKFLOW: &str = ".github/workflows/release.yml";
const REPORT: &str = "report-release-dry-run";
/// The jobs the report does not need, each with why.
const NOT_LANES: [(&str, &str); 6] = [
    ("macos-arm64", "macos-arm64-check stands for it"),
    ("macos-arm64-abandoned", "macos-arm64-check stands for it"),
    ("macos-arm64-retry", "macos-arm64-check stands for it"),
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

#[test]
fn the_report_needs_every_lane_of_the_dry_run() {
    let code = uncommented(&read(WORKFLOW));
    let jobs = jobs(&code);
    let mut lanes: Vec<&str> =
        jobs.iter().map(|(id, _)| *id).filter(|id| *id != REPORT && NOT_LANES.iter().all(|(n, _)| n != id)).collect();
    lanes.sort_unstable();
    assert_eq!(
        needs(&key(job(&jobs, REPORT), "needs")),
        lanes,
        "{REPORT} must need every job of {WORKFLOW} but itself and {NOT_LANES:?}"
    );
    // Each job left out still is what it is left out for.
    assert_eq!(
        needs(&key(job(&jobs, "macos-arm64-check"), "needs")),
        ["macos-arm64", "macos-arm64-abandoned", "macos-arm64-retry"],
        "macos-arm64-check no longer stands for the macOS build, its probe and its retry"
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
