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
variable picks hosted Ubuntu. Fork PRs stay hosted. See the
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

## Runs on a project machine

A run on one of the project's own machines can stand for a lane the same
way, so a change tested there does not wait for the queue to test the same
tree again. `.github/ci-shortcuts.json` names the lanes a machine may run
(`machine`): `lint` and `gate-tests`. Their jobs install tools and then run
one script, `scripts/lane-lint.sh` or `scripts/lane-gate-tests.sh`, and a
machine runs that same script, so equal trees mean the same checks. The
tree test fails when such a job runs anything else or uses an action that
is not a setup action.

### Recording a run

Merge the base branch into the pull request, push it, and from a clean
checkout of that commit on the machine run:

    TURBO_MACHINE_KEY=<private key> scripts/machine-run.sh [--device cuda|levelzero] [<lane>...]

With no lane it runs every lane a machine may run. Before the lanes it
installs the current stable toolchain with clippy and the aarch64 target
through rustup, as the jobs' setup action does, and the lane scripts set
the workflow's own environment (`RUSTFLAGS=-D warnings`), so a warning or a
new lint fails on the machine as it does in CI. The lint lane also needs
`pwsh`, as on hosted Ubuntu, so that `install.ps1` is tested there too. `--device` also runs
that backend's suite on the machine's device (`scripts/device-suite.sh`).
It refuses to start when the checkout has changes or untracked files, when
the commit is not on GitHub, or when the commit does not hold the default
branch. Each result, a pass or a failure, is posted on the commit as a
comment that holds a record (repository, commit, tree, lane or device,
result, platform, toolchain) and an SSH signature over it by the
machine's key (`scripts/machine-record.sh`). A device suite with no verdict,
because another job was on the device, records nothing.

### When the queue counts a record

The `shortcuts` job reads the comments on the newest pull request head of
the group (`scripts/machine-records.sh`). A lane counts only when all of
these hold:

- the head holds the group's base and has the group's tree, so the base
  has not moved since the run;
- the record's signature verifies against a key listed in the repository
  variable `TURBO_MACHINE_SIGNERS`, and names that commit and tree;
- a lane's record was made on the platform the queue's runners have
  (`machine_platform`);
- for each device whose paths the change touches (`devices`), a device
  record passed, signed by a machine that has that device;
- no record on the commit reports a failure, whoever wrote it. A failure
  has to be explained; a new commit, or the full CI run, answers it.

A record that fails any of these counts nothing, and the lane runs.

### Trusting a machine

`TURBO_MACHINE_SIGNERS` holds one line per machine in ssh-keygen's
allowed signers format. The principal is `<machine>@<devices>`, the
devices joined by `+`, or empty for a machine whose runs stand only for the
CPU lanes:

    gpu-box@cuda namespaces="turbo-machine-run" ssh-ed25519 AAAA...
    cpu-box@ namespaces="turbo-machine-run" ssh-ed25519 AAAA...

Make the key on the machine with `ssh-keygen -t ed25519 -f <path>`, keep
the private key there, and add the public key's line to the variable. The
lanes build and run the code under test as the user that runs the script,
and that user can read the key, so run `scripts/machine-run.sh` only on
commits you trust, or keep the key with a user the lanes do not run as. Only
someone who can change repository variables can add a machine or say what
devices it has; a pull request cannot. Removing a line stops that
machine's records from counting. The runners that run `shortcuts` need
`ssh-keygen` (openssh-client); without it no record counts.
