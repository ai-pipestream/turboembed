//! A reader's first run is checked where it can break, from the committed
//! text of the release workflow:
//!
//! - the README's quick start replay (tree/readme_quickstart.rs) runs its
//!   live part only where `TURBO_TEST_README_QUICKSTART` is `1`, and a skip
//!   that nothing notices would pass for ever. So one job of the release
//!   workflow runs it, in one step that sets the variable, after installing
//!   `grpcurl`, and a tag publishes only once that job passed. The check
//!   stays a Rust test: no script stands in for it;
//! - the Linux archive check and the macOS build job build and run the C
//!   example in the extracted archive with the very commands that
//!   docs/setup/release-archive.md gives each system under "A first run",
//!   so the guide cannot drift from what runs. The Linux check runs on a
//!   runner of its own, builds nothing from the tree, and a tag publishes
//!   only once it passed;
//! - the Potion bundle those jobs serve is no release asset.

use crate::common::workspace;
use crate::device_nightly::{jobs, key, uncommented};

const WORKFLOW: &str = ".github/workflows/release.yml";
const REPLAY: &str = "bench/tests/tree/readme_quickstart.rs";
/// The tree suite's tests that the replay is.
const FILTER: &str = "--test tree readme_quickstart::";
const VARIABLE: &str = "TURBO_TEST_README_QUICKSTART";
const GUIDE: &str = "docs/setup/release-archive.md";
/// The steps of the macOS build, which each of its attempts runs.
const MACOS: &str = ".github/actions/release-macos-arm64/action.yml";

fn read(path: &str) -> String {
    std::fs::read_to_string(workspace().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn job<'a>(jobs: &'a [(&str, String)], id: &str) -> &'a str {
    jobs.iter().find(|(j, _)| *j == id).unwrap_or_else(|| panic!("{WORKFLOW} has no job {id}")).1.as_str()
}

/// The job ids the job `id` lists under `needs`.
fn needs_of(jobs: &[(&str, String)], id: &str) -> Vec<String> {
    let value = key(job(jobs, id), "needs");
    value.trim_matches(['[', ']']).split(',').map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()).collect()
}

#[test]
fn one_release_job_runs_the_readme_replay_in_full() {
    assert!(read(REPLAY).contains(&format!("\"{VARIABLE}\"")), "{REPLAY} no longer reads {VARIABLE}");

    let code = uncommented(&read(WORKFLOW));
    let jobs = jobs(&code);
    let running: Vec<&str> =
        jobs.iter().filter(|(_, text)| text.contains("readme_quickstart")).map(|(id, _)| *id).collect();
    assert_eq!(running, ["readme-quickstart"], "{WORKFLOW} runs the README replay in these jobs");
    let replay = job(&jobs, "readme-quickstart");
    let steps: Vec<&str> = replay.split("\n      - ").filter(|step| step.contains("readme_quickstart")).collect();
    let [step] = steps[..] else { panic!("readme-quickstart runs the replay in {} steps, not one", steps.len()) };
    assert!(step.contains(&format!("cargo test --locked -p turbo-bench {FILTER}")), "{step}");
    assert!(step.contains(&format!("{VARIABLE}=1 ")), "the step does not set {VARIABLE} to 1:\n{step}");
    let installed = replay.find("grpcurl@").expect("readme-quickstart does not install grpcurl");
    assert!(installed < replay.find(FILTER).unwrap(), "grpcurl is installed after the replay");

    // `publish` runs under `!cancelled()`, so a job it needs that failed
    // stops it only where its condition asks for that job's success.
    let publish = needs_of(&jobs, "publish");
    let when = key(job(&jobs, "publish"), "if");
    for lane in ["readme-quickstart", "linux-x86_64-check"] {
        assert!(publish.iter().any(|id| id == lane), "a tag publishes without waiting on {lane}: {publish:?}");
    }
    for lane in &publish {
        assert!(
            when.contains(&format!("needs.{lane}.result == 'success'")),
            "a tag publishes when {lane} failed: {when}"
        );
    }
}

/// The Potion bundles are handed from a build job to its check, and are no
/// release assets.
#[test]
fn a_tag_publishes_no_test_model() {
    let code = uncommented(&read(WORKFLOW));
    let jobs = jobs(&code);
    let fixtures: Vec<&str> = code
        .lines()
        .filter_map(|l| l.trim().strip_prefix("name: "))
        .filter(|n| n.ends_with("-potion-fixture"))
        .collect();
    assert!(fixtures.contains(&"linux-potion-fixture") && fixtures.contains(&"windows-potion-fixture"), "{fixtures:?}");
    assert!(
        job(&jobs, "publish").contains("\n          pattern: '!*-potion-fixture'\n"),
        "publish downloads {fixtures:?}"
    );
}

#[test]
fn the_release_jobs_run_the_archive_guides_first_run_commands() {
    let guide = read(GUIDE);
    let first_run = &guide[guide.find("\n## A first run\n").expect("the guide has no A first run section")..];
    let first_run = &first_run[..first_run[1..].find("\n## ").map_or(first_run.len(), |end| end + 1)];
    let mac = first_run.find("\nOn a Mac:\n").expect("A first run has no Mac part");
    let linux = first_run.find("\nOn Linux:\n").expect("A first run has no Linux part");
    assert!(linux < mac, "A first run gives the Mac part before the Linux one");
    let code = uncommented(&read(WORKFLOW));
    let jobs = jobs(&code);
    let embed = "./embed \"$src/testdata/tiny-bert-bundle\" cpu model";
    let check = job(&jobs, "linux-x86_64-check");
    let macos = uncommented(&read(MACOS));
    assert!(job(&jobs, "macos-arm64").contains("uses: ./.github/actions/release-macos-arm64\n"), "{MACOS} is not run");
    for (system, part, id, steps, rpath) in [
        ("Linux", &first_run[linux..mac], "linux-x86_64-check", check, "'$ORIGIN/lib'"),
        ("macOS", &first_run[mac..], MACOS, macos.as_str(), "@executable_path/lib"),
    ] {
        let compile =
            format!("cc -std=c11 -I include \"$src/docs/setup/embed.c\" -L lib -lturbo -Wl,-rpath,{rpath} -o embed");
        for command in [compile.as_str(), embed] {
            assert!(part.lines().any(|line| line == command), "{GUIDE} no longer gives {system} `{command}`");
            // The job keeps what the example prints: `out=$(./embed ...)`.
            let kept = format!("out=$({command})");
            let runs = steps.lines().any(|line| line.trim() == command || line.trim() == kept);
            assert!(runs, "{id} does not run the guide's {system} command `{command}`");
        }
    }

    assert_eq!(needs_of(&jobs, "linux-x86_64-check"), ["linux-x86_64"]);
    assert!(!check.contains("cargo "), "linux-x86_64-check builds from the tree:\n{check}");
    assert!(
        check.contains("clients/python/archive_smoke.py"),
        "linux-x86_64-check makes no ModelInfer or chunking call"
    );
}
