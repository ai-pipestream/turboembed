ROLE: IMPLEMENTER (<model>)

Closes #<issue>
<!-- or: Part of #<issue> -->

## What changed

Describe the change in full sentences: what it does, which files and
modules it touches, and why it is done this way.

## Red/Green receipt

**Red:** the test or measurement that fails, or the behaviour that is
wrong, on main or before the change, with the command that shows it.

**Green:** the same commands passing at `<head sha>`.

For a device claim, include the `TURBO_TEST_REQUIRE_*` variable that was
set, `TURBO_TEST_DEVICE`, `TURBO_TEST_BUNDLE` and `TURBO_TEST_PRECISION`,
the device name and class the run reported, and the machine (Machine A,
B or C, never a host name). For a change on an existing path, include its
timing against main. Link any benchmark record added under
`benchmarks/records/`.

```text
<commands and output>
```

## Not done in this change

Anything not finished, stubbed or deferred, with the issue that tracks it.
Write "none" if nothing remains.

## Checklist

Gates:

- [ ] `cargo fmt --all --check` passes (max_width 120).
- [ ] `cargo clippy -p <crate> --all-targets -- -D warnings` passes on every crate touched.
- [ ] `cargo test -p turbo-bench --test tree` passes.
- [ ] Every touched `.rs` file is at most 600 lines.
- [ ] No new regex runtime dependency.
- [ ] README and docs paths are kept in step with any file moved or renamed.
- [ ] If this change breaks a lesson's example, the lesson under `manual/`
      is updated here too (docs/manual.md, "Keeping the lessons working").
- [ ] No em dash characters anywhere in the change.
- [ ] No real host names, user names or private paths.
- [ ] No silent fallback to another device, and no relaxed tolerance or
      refusal to make a test pass.
- [ ] Hardware proof is from the real device named in the issue.
- [ ] Any required model-training or benchmark evidence records the actual
      run and its limitations. The retired `ci:models` label starts no
      workflow; CI `check` does not establish a full model-training pass
      (.github/runner/README.md, "Model training runs").

Issue labels:

- [ ] The issue carries `agent:<model>`, and moved from `status:ready` to
      `status:in-progress` when it was claimed.
- [ ] With this pull request up, the issue is `status:needs-review`, with
      an "Opened PR #N at `<sha>`" comment.
- [ ] On merge: a `Closes` pull request sets the issue to `status:done`; a
      `Part of` pull request leaves a summary comment on the parent issue.

Review and merge:

- [ ] Ready for review only when the work is done (AGENTS.md, "Two ways
      into main"). A pull request is opened only for work meant to merge.
- [ ] The Red/Green receipt above names the tests that cover the change
      and the run at a named commit where they passed. A reviewer passes
      it only after checking that those tests exercise the behaviour and
      its edge cases.
- [ ] Straight to main: two adversary reviewers each post
      `ROLE: REVIEWER (<model>)` and `VERDICT: PASS (<model>)` naming this
      pull request's current head, with no open `VERDICT: BLOCK`, and CI
      `check` is green on that head (or on an earlier head that still
      covers it). The auto-queue workflow then puts it into the merge queue.
- [ ] Through `develop`: it merges into `develop`, and the merged version
      gets two `PASS` verdicts (three for a complex change) naming the
      `develop` commit that holds it; a full CI run on `develop` that
      includes that commit is green; on the merge into `develop`, the
      issues it closes are closed by hand with a comment naming that
      commit.
- [ ] A verdict does not count on a commit that holds the reviewer's own
      work, except for `krick` (`krick-1`, `krick fable`), and kimi, muse
      and antigravity on a pull request they did not write. A change to a
      device path also has a `DEVICE RUN: PASS (<device>)` report.
