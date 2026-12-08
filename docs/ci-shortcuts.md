# CI shortcuts

Two ways a CI run skips a lane instead of running it again. The
`shortcuts` job in `.github/workflows/ci.yml` decides both at the start of
the run with `scripts/ci-shortcuts.sh`, and `check` prints each lane it
counted through a shortcut and where the result came from. The lanes and
people are listed in `.github/ci-shortcuts.json`, and the tree test
`bench/tests/tree/ci_shortcuts.rs` checks that list against the workflow.

## Reuse on the same tree

A merge queue run skips a reusable lane when an earlier run of this
workflow already passed it on the same tree. Every run records the tree
it tested as a `ci-tested-tree` notice on its `shortcuts` job. The queue
run looks at:

- the pull request runs of the newest pull request in the group, when
  that pull request already holds the group's base (then the group's tree
  is the pull request's tree), and
- earlier queue runs, as when a group is queued again on an unchanged
  main.

A run counts only when its notice names this run's tree. Equal trees mean
the same workflow file, scripts and code. The reusable lanes are `lint`,
`windows-lint`, `gate-tests` and `backends-linux`: their steps, and the
scripts those steps call, read nothing from the event, the base or
another job, so a pass on one event stands for the other. The tree test
fails when a step of a reusable lane starts to read any of them. Lanes
that compare against the base, such as `proto`'s breaking check, or that
change with the event, such as `bench-throughput`, always run. The hourly
run on main takes no shortcut, so it still runs every lane on what
merged.

When the API cannot answer, the run takes no shortcut and every lane runs.

## The ci:just-merge label

For a hosted runner that does not come. The label waives the hosted
Windows lanes (`windows-lint`, `windows-cuda`) on a pull request and on
any queue group in which every pull request carries it. It counts only
when the last person to add it is listed under `waivers`. Every other
lane still has to pass, and the hourly run still runs the waived lanes,
so a Windows break shows up there as a tracked issue. The macOS lane does
not gate pull requests or the queue, so it needs no waiver.

The decision is made when a run starts. After adding the label to a pull
request whose run is waiting on a runner, re-run all jobs of that run. For
a queued pull request, remove it from the queue and queue it again.

For anything the label does not cover, a repository admin can merge
through the ruleset's bypass, if the ruleset lists one.
