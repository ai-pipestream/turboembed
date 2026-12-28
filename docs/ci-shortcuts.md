# CI shortcuts

A merge queue run skips a lane instead of running it again when an earlier
run already passed it on the same tree. The `shortcuts` job in
`.github/workflows/ci.yml` decides this at the start of the run with
`scripts/ci-shortcuts.sh`, and `check` prints each lane it counted this
way and the runs its result came from. The lanes are listed in
`.github/ci-shortcuts.json`, and the tree test
`bench/tests/tree/ci_shortcuts.rs` checks that list against the workflow.

## What gates a merge

The merge queue runs the Linux lanes only: `changes`, `shortcuts`, `lint`,
`proto`, `bench-throughput`, `gate-tests`, and `backends-linux` when the
change touches what it builds. The Windows and macOS lanes run on the
hourly run on main and when started by hand. A break there opens or
comments on a tracked issue; it does not hold a merge. The next green
run on main closes that issue, naming the run and head it passed at.
The reporter checks for the Actions bot as author, the hourly failure
title prefix and the `report-main-hourly` signature in the issue body.
The daily release dry run reports its breaks the same way, under its own
title prefix and signature (docs/release.md).

`changes` checks Rust source length and formatting before dispatching
builds. It compiles the line-limit test directly with `rustc`, using the
same generated file exemptions as the full tree suite. `lint` runs both
repository tree suites in a scratch directory. `gate-tests` runs workspace
and core library tests.

Merge groups use `TURBO_CI_MERGE` for the setup jobs `changes` and
`shortcuts`. They run on hosted Ubuntu when the variable is unset and
on hourly and manual runs.

Merge groups also use `TURBO_CI_MERGE` for `lint`, `bench-throughput`,
`gate-tests` and `check`. An unset variable sends them to `TURBO_CI_LINUX`,
the pool for hourly builds. Hosted Ubuntu handles these jobs when both
variables are unset.

On same-repository PRs, `TURBO_CI_PR_GATE` selects runners for `changes`,
`shortcuts` and `check`. Use a separate pool for `TURBO_CI_PR` so test,
fuzz and feature builds leave room for these short jobs. Each unset
variable picks hosted Ubuntu. Fork PRs stay hosted. `TURBO_CI_POOL`, when
set, names one shared pool that comes before all of these variables, so
any free runner takes the next job. See the
[runner setup](../.github/runner/README.md) for pool labels and the extra
tools needed to self-host `proto` and `backends-linux`.

## Reuse on the same tree

A merge queue run skips a reusable lane when an earlier run of this
workflow already passed it on the same tree. What an earlier run tested is
read from GitHub's records, never from anything the run itself wrote:

- an earlier queue run tested its head commit, so it counts when that
  commit's tree is this run's tree, as when a group is queued again on an
  unchanged main;
- a pull request run tested GitHub's merge of the head into the base the
  pull request had when the run started, which is the head itself when
  the head already holds that base. So the newest pull request's runs
  count when its head has this run's tree, the head holds the group's
  base (and so every earlier main), and the pull request has been on this
  base branch since before the run started.

Only jobs that GitHub lists on the commit the run tested count. Equal trees mean
the same workflow file, scripts and code. The reusable lanes are `lint`,
`gate-tests` and `backends-linux`: their steps, and the
scripts those steps call, read nothing from the event, the base or
another job, so a pass on one event stands for the other. The tree test
fails when a step of a reusable lane starts to read any of them. Lanes
that compare against the base, such as `proto`'s breaking check, or that
change with the event, such as `bench-throughput`, always run. The hourly
run on main takes no shortcut, so it still runs every lane on what
merged.

When the API cannot answer, the run takes no shortcut and every lane runs.
