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
comments on a tracked issue; it does not hold a merge.

## Reuse on the same tree

A merge queue run can reuse a successful lane from another run of this
workflow on the merge queue. CI verifies the tree of the GitHub-recorded
queue commit and requires the successful job to report that commit.
Pull request runs supply no reusable results because GitHub reports the
pull request head in the jobs API while checkout uses the merge ref.

Equal trees mean
the same workflow file, scripts and code. The reusable lanes are `lint`,
`gate-tests` and `backends-linux`: their steps, and the
scripts those steps call, read nothing from the event, the base or
another job, so a pass on one event stands for the other. The tree test
fails when a step of a reusable lane starts to read any of them. Lanes
that compare against the base, such as `proto`'s breaking check, or that
change with the event, such as `bench-throughput`, always run. The hourly
run on main takes no shortcut, so it still runs every lane on what
merged.

When GitHub cannot verify a candidate, the required lanes run unless another candidate qualifies.
