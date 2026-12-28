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

Merge the base branch into the pull request and push it, so the commit is
on GitHub and holds the default branch. Then, from a clean checkout of the
default branch on the machine, as the user that holds the machine's key,
run:

    TURBO_MACHINE_KEY=<private key> TURBO_MACHINE_USER=<lanes user> \
      scripts/machine-run.sh [--device cuda|levelzero] <commit> [<lane>...]

The commit to test is named by its full id. The checkout the script runs
from is the default branch's, not the commit's, because that checkout
signs the records: a changed copy of the script in the commit could
otherwise sign anything. Nothing of the commit runs as the user that
signs. Each lane runs as `TURBO_MACHINE_USER` (see below), which fetches
the commit itself and builds and tests it with no way to the key, the
signing user's home, root, or a container socket. A commit id goes in and
an exit code comes back.

With no lane it runs every lane a machine may run. Before the lanes it
installs the current stable toolchain with clippy and the aarch64 target
through rustup, as the jobs' setup action does, and the lane scripts set
the workflow's own environment (`RUSTFLAGS=-D warnings`), so a warning or a
new lint fails on the machine as it does in CI. The lint lane also needs
`pwsh` and `uv`, as on hosted Ubuntu, so that `install.ps1` is tested there
too. `--device` also runs that backend's suite on the machine's device
(`scripts/device-suite.sh`). It refuses to start when the checkout has
changes or untracked files, when the default branch does not hold the
checkout, when the commit is not on GitHub, or when the commit does not
hold the default branch. It runs one lane set at a time, and refuses to
start while the lanes' user still has processes left from a run that was
killed. Each result, a pass or a failure, is posted on the commit as a
comment that holds a record (repository, commit, tree, lane or device,
result, platform, toolchain) and an SSH signature over it by the
machine's key (`scripts/machine-record.sh`). A device suite with no verdict,
because another job was on the device, records nothing.

### The user the lanes run as

`TURBO_MACHINE_USER` is a plain account made for this and nothing else. It
holds no secret, has no password and no `sudo`, and is in no group but its
own and, where the GPU needs it, `render`. The script refuses to run the
lanes as root, as the signing user, or as a user that is in any other
group, so an account that could reach root through `sudo`, `docker` or a
disk group is turned away before anything runs.

Each lane runs in a transient `systemd` service (`systemd-run`) as that
user, with:

- an almost empty root: `/` is a read-only in-memory filesystem onto which
  only `/usr`, `/etc`, `/opt`, the system's library and program
  directories, the Rust toolchain and `uv` are mounted read-only. The
  signing user's home, the other disks, and every Docker and container
  socket are simply not present;
- one fresh empty directory as the lane's `/lane` and home, removed after
  the lane; a private `/tmp`; no new privileges, so a setuid program such
  as `sudo` cannot raise it; and other processes hidden;
- the network, which is kept, so the lane fetches the commit and downloads
  crates. A lane therefore still reaches whatever answers on the machine's
  own loopback, so do not leave running on the machine a service that
  hands a shell, a debugger or root to any local caller without checking
  who it is.

Make the account once, for example:

    sudo useradd --system --user-group --create-home \
      --home-dir /var/lib/turbo-lanes --shell /usr/sbin/nologin turbo-lanes
    sudo passwd -l turbo-lanes

and, where the GPU needs a group, add it to `render`. The script, run by
the signing user, calls `sudo systemd-run` to start each lane as this
account and `sudo` to clear the lane's directory afterwards; grant the
signing user those two through a `sudoers` rule if it does not already
have them. The lanes themselves get no `sudo`.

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
the private key there, readable only by the signing user, and add the
public key's line to the variable. The lanes run as `TURBO_MACHINE_USER`,
not as the signing user, and cannot read the key or reach the signing
user, so a commit under test cannot sign its own record; before it runs
anything the script checks from inside a lane that the key is out of
reach. Only someone who can change repository variables can add a machine
or say what devices it has; a pull request cannot. Removing a line stops that
machine's records from counting. The runners that run `shortcuts` need
`ssh-keygen` (openssh-client); without it no record counts.
