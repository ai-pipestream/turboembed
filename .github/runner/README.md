# Self-hosted CI runner

The hourly build uses `TURBO_CI_LINUX` for `lint`, `bench-throughput`,
`gate-tests`, `check`, `test`, `fuzz` and `features`. Without this variable
these jobs run on hosted Ubuntu.

    gh variable set TURBO_CI_LINUX --body '["self-hosted", "turbo-ci"]'

## One shared pool

Separate pools leave runners idle while another pool's jobs wait. To let
any free runner take the next job, give every CI runner one shared label
(keep its other labels; leave it off the device runners), let active jobs
finish, restart each supervisor, and then name that label once:

    # in every CI runner's settings file, e.g. LABELS=turbo-pr,x86-64
    LABELS=turbo-ci,turbo-pr,x86-64

    gh variable set TURBO_CI_POOL --body '["self-hosted", "turbo-ci"]'

`TURBO_CI_POOL` comes before every pool variable below. It covers
`changes`, `shortcuts`, `lint`, `bench-throughput`, `gate-tests`, `check`,
`test`, `fuzz`, `features`, `java-jni`, `parity` and `static-parity` in
the merge queue, the hourly run and same-repository pull requests. Fork
pull requests stay on hosted Ubuntu. `proto` and `backends-linux` keep
`TURBO_CI_LINUX_FULL` (below), and the device lanes keep their own
runners. `gh variable delete TURBO_CI_POOL` returns every job to the
separate pools.

Any runner of the pool takes any of these jobs, `test` and `features`
included, so each needs a work volume as in "Disk". Leave a runner sized
for short jobs only without the shared label: the approval jobs still
reach it through `TURBO_CI_PR_GATE` ("Approval jobs"). The jobs ask
nothing of the image beyond the plain runner image. Each takes its Python
from uv, and `scripts/check-ci-lanes-test.sh` fails when a job of the pool
calls the runner's own.

## Pull request tests

Pull requests run `test`, `fuzz` and `features` on hosted Ubuntu by default.
This keeps bursts of PR builds off the hourly and merge queue runners.
To use a separate pool for same-repository PRs, bring runners online with
a distinct label such as `turbo-pr` before setting the variable. Keep that
label off the hourly, merge queue and device runners.

    gh variable set TURBO_CI_PR --body '["self-hosted", "turbo-pr"]'

Fork PRs stay on hosted Ubuntu. Use `gh variable delete TURBO_CI_PR` to
return same-repository PRs to hosted Ubuntu.

## Short pull request jobs

For same-repository PRs, give `changes`, `shortcuts` and `check` runners
of their own. Test selection takes its Python from uv. The approval jobs
these runners can also take need the image with Python 3 ("Approval jobs").
Keep the label separate from test, merge, hourly and device pools.
Bring the runners online before setting the variable.

    gh variable set TURBO_CI_PR_GATE --body '["self-hosted", "turbo-pr-gate"]'

Check the assigned labels in the Actions job list. A configured pool
with no online runners leaves jobs waiting. Delete `TURBO_CI_PR_GATE`
before taking the pool offline to send new runs to hosted Ubuntu.
Fork PRs use hosted Ubuntu throughout.

## Reserving runners for the merge queue

Set `LABELS=turbo-merge,x86-64` in the environment files of 3 services.
Retain hardware labels and remove `turbo-ci`. Leave `turbo-ci` on the other
5 services. Let active jobs finish before restarting each supervisor.
Each job gets a new registration with the labels from supervisor startup.
Verify the online labels again after a job finishes.

    gh api repos/{owner}/{repo}/actions/runners --jq '.runners[] | [.name,.status,[.labels[].name]]'
    gh variable set TURBO_CI_MERGE --body '["self-hosted", "turbo-merge"]'

Only merge groups use `TURBO_CI_MERGE`. The pool runs `changes`, `shortcuts`,
`lint`, `bench-throughput`, `gate-tests` and `check`. The image includes
`gh` for `shortcuts`. On an x86-64 runner without it, the job downloads
the CLI and verifies its SHA-256 digest before use.

To restore shared capacity, delete the variable before restoring the
runner labels. The setup jobs return to hosted Ubuntu. The other four
jobs use `TURBO_CI_LINUX` or hosted Ubuntu if both variables are unset.
A configured label with no online runners makes jobs wait.

## Runners with extra build tools

`proto` and `backends-linux` need Python, the libraries of
Playwright's headless Chromium, the CUDA toolkit and clang 20, which this
image carries from the change that added this paragraph. Once every host
with these labels runs a rebuilt image (see Starting runners), send them
here in the queue and the hourly run with:

    gh variable set TURBO_CI_LINUX_FULL --body '["self-hosted", "turbo-ci"]'

Until then, or after deleting it, they stay on hosted Ubuntu.

## Model training runs

The classical `models`, `models-ud`, `models-tatoeba`, `models-fineweb`
and `models-publish` workflows were retired by #1511. Their absence is
checked by `analysis/train-recipes/tests/retired_commands.rs`. The
`ci:models` label no longer starts training, and `TURBO_TRAIN_LINUX`
does not select runners for any current workflow.

The required `check` in ci.yml collects the selected PR tests and the
checks on each merge group. It is not evidence of a full model-training or benchmark run.
Changes requiring that evidence must record the actual commands, data,
device and results separately; do not count the retired label or a
missing workflow as a model pass.

## What keeps outside code off these runners

The `runs-on` expressions send unchanged pull requests from forks to the
hosted runner, but a fork can edit them, so they are routing, not a
boundary. The boundary is the repository's Actions setting that requires
approval to run workflows from every outside collaborator (Settings,
Actions, General; the API's `approval_policy` is
`all_external_contributors`). With it, no fork's workflow runs anywhere
until a maintainer has read the change and approved the run; approve
only changes you would run on these hosts yourself.

Each runner also takes one job: supervise.sh asks GitHub for a
just-in-time configuration, runs the job in a new container and removes
it, so a job cannot leave anything for the next one. After each container,
the supervisor deletes its registration by ID. If DELETE returns HTTP 404,
the supervisor checks every page of the listing for that registration name.
Cleanup completes only if the listing succeeds and omits the exact ID.
If cleanup is unconfirmed, the supervisor keeps the pending record and
retries DELETE after one minute. Normal completion has a two-second restart
delay. Docker exits 125, 126, 127 and 255 have a one-minute delay.

A lost SSH connection (exit 255) leaves the remote outcome unknown.
Before deleting the registration, the supervisor waits until Docker can
list containers and the exact container name is absent. A running job
can finish. If a stopped container remains, inspect it and remove it
once it is safe. Startup only removes stopped containers.

When stopped during attachment, the supervisor terminates the local
client and leaves the pending registration for restart. The container can
finish on its daemon. At other shutdown points the supervisor checks the
original daemon and makes one cleanup attempt if it confirms absence.
The unit sends TERM to the service control group and gives it 15 seconds
to stop. Each Docker or GitHub call during shutdown has a two-second
timeout and one additional second for forced termination of that client.

The Linux supervisor uses `flock` for exclusive access and `timeout` to
bound shutdown calls. It keeps a private pending file per runner name in its systemd
state directory. A direct invocation uses `$XDG_STATE_HOME/turbo-ci`
(default `~/.local/state/turbo-ci`). The file holds the repository, Docker
daemon ID, registration name and acknowledged runner ID. On restart the
supervisor locks that runner's state and reconciles it before requesting a
new registration. Keep the same state directory and Docker target when
restarting an instance. If a stop interrupts registration before GitHub
returns its ID, the file holds the registration name. Check that name on
GitHub and resolve it before removing the pending file and restarting.
Different daemons, unreachable services and unconfirmed cleanup leave the
record in place.

`scripts/runner-supervise-test.sh` exercises the command sequence, process
signals and restart recovery with stubbed GitHub and Docker commands.

## Starting runners

Build the image on each host:

    docker build -t turbo-ci-runner .github/runner

Install supervise.sh as /opt/turbo-ci/supervise.sh and
turbo-ci-runner@.service in /etc/systemd/system, set `User=` in the unit
to an account with docker access and a gh login that may create
runners, then give each runner a settings file and start it:

    # /etc/turbo-ci/1.env
    NAME=runner-a
    LABELS=turbo-ci,x86-64
    DOCKER_OPTS=--cpus 8 --memory 16g --memory-swap 16g -e CARGO_BUILD_JOBS=8

    systemctl enable --now turbo-ci-runner@1

GitHub gives no more jobs to a runner version some weeks after a newer
one is out. Until then every job on these runners carries the date as a
warning ("Runner Version ... will no longer be able to run jobs on ...").
Before that date, raise `RUNNER_VERSION` and `RUNNER_SHA256` in the
Dockerfile to the newest release of actions/runner and build the image
again on each host, with the images made from it (below). Each job starts
in a new container, so the next one has the new version, with no restart.

A host with docker but no gh login is driven from one that has both, with
`DOCKER=ssh -T <host> docker` in the settings file; the image must be
loaded on that host.

## Disk

Give every runner a work volume of its own. Without one, a job's
checkout, `target/` and temporary files go to the container's writable
layer under /var/lib/docker, on the host's root filesystem, shared with
every other runner and everything else on the host. When that filesystem
fills, every running job fails at once (#2552).

work-volumes.sh, run as root, makes a preallocated ext4 image per runner
under BASE, adds a loop mount for it to /etc/fstab and mounts it:

    sudo sh .github/runner/work-volumes.sh /work/turbo-ci 150G runner-a runner-b

Then name the mount in each runner's settings file:

    WORK_DIR=/work/turbo-ci/runner-a
    WORK_IMAGE=/work/turbo-ci/runner-a.img

Set WORK_IMAGE to the canonical path of the provisioned image on the
Docker host, from the administrator's per-runner settings. Its filename
must be NAME.img. Keep its parent directories and the image under
administrator control. Both paths must be absolute and use only letters,
digits, slash, dot, underscore and hyphen. Set both values for a capped
runner or omit both for an uncapped runner. With only one value set, the
supervisor exits before cleanup or registration and names the missing setting.

supervise.sh mounts WORK_DIR as the runner's `_work` directory, points
TMPDIR into it, mounts that same `_tmp` directory as the job's `/tmp`,
and empties the volume before and after every job. A job that fills it
fails alone. Only what a job installs under its home directory, such as
`~/.cargo` and `~/.rustup`, still goes to the container's writable layer
on the host's root filesystem. The
wipe helper checks its private bind mount before cleanup. It requires the
root of one ext4 filesystem without nested mounts and matches its device
number to the kernel's loop backing_file on the Docker host. The root
marker must also be present. Missing kernel metadata or a mismatched
image stops the wipe before registration. Keep BASE on a local disk, never on
a network share: a Rust build writes many small files and takes file
locks. With `DOCKER=ssh ...`, BASE and the image are on that host; where
its firmware owns /etc/fstab, mount the image from a systemd unit
instead.

The wipe keeps nothing but the marker, not even `lost+found`: the
volume's root belongs to the job's user, so a job could swap in a
`lost+found` of its own and leave files there for the next job.
`sudo sh .github/runner/test-wipe.sh` checks the wipe on a scratch
directory without docker. `sh .github/runner/test-wipe-identity.sh`
checks mount identity with synthetic metadata and a cleanup spy.

The images are preallocated, so each one's size is reserved on BASE's
filesystem whether or not a job is running.

Choose runner names that do not identify a host: runner names show in the
public job logs.

Runners can be added without root, as transient user units of the same
account (with `loginctl enable-linger` so they outlive the login):

    systemd-run --user --unit=turbo-ci-runner-extra-1 --property=Restart=always \
      --property=StateDirectory=turbo-ci --property=TimeoutStopSec=15s \
      /opt/turbo-ci/supervise.sh runner-extra-a turbo-ci,x86-64 \
      --cpus 8 --memory 16g --memory-swap 16g -e CARGO_BUILD_JOBS=8

A transient unit is gone after a reboot. To keep one, make it a system
unit as in the steps above, which needs root: write
/etc/turbo-ci/extra-1.env with its NAME, LABELS and DOCKER_OPTS, run
`systemctl enable --now turbo-ci-runner@extra-1`, then, as the runner's
account, stop the transient one with
`systemctl --user stop turbo-ci-runner-extra-1`.

Each runner takes one job at a time. A host whose runners leave its
cores idle can take more runners; the `--cpus` and `--memory` of all its
runners may add up to more than the host has, since few jobs use all of
theirs at once.

## GPUs

On a host with a GPU, add the device to `DOCKER_OPTS` and a label for
it to `LABELS`. An NVIDIA GPU goes in through the NVIDIA Container
Toolkit's CDI spec, with the label `cuda`:

    --device nvidia.com/gpu=all

An Intel GPU goes in as its DRM nodes, with the ids of the groups that own
them on the host and the label `intel-gpu`:

    --device /dev/dri --group-add <render gid> --group-add <video gid>

## Device runners

The nightly device suites (.github/workflows/device-nightly.yml) load
models on a real GPU. They run on runners of their own, one for each
device, separate from both CI pools:

- Use `turbo-device` and the device label (`cuda` or `intel-gpu`).
  Omit `turbo-ci` and `turbo-merge` so CI jobs cannot occupy a device runner.
- One device runner for each GPU, however many `turbo-ci` runners the
  host has. A runner takes one job at a time, which is what keeps two
  device runs off the same card.
- An image with the device's toolkit, since a job has no sudo: build
  Dockerfile.cuda or Dockerfile.intel-gpu on top of the runner image and
  name it with `RUNNER_IMAGE`.

On the host with the NVIDIA GPU:

    docker build -t turbo-ci-runner .github/runner
    docker build -t turbo-ci-runner-cuda -f .github/runner/Dockerfile.cuda .github/runner

    # /etc/turbo-ci/device-1.env
    NAME=device-cuda-a
    LABELS=turbo-device,cuda
    RUNNER_IMAGE=turbo-ci-runner-cuda
    DOCKER_OPTS=--cpus 8 --memory 24g --memory-swap 24g -e CARGO_BUILD_JOBS=8 --device nvidia.com/gpu=all

    systemctl enable --now turbo-ci-runner@device-1
    gh variable set TURBO_DEVICE_CUDA --body '["self-hosted", "turbo-device", "cuda"]'

On the host with the Intel GPU:

    docker build -t turbo-ci-runner .github/runner
    docker build -t turbo-ci-runner-intel-gpu -f .github/runner/Dockerfile.intel-gpu .github/runner

    # /etc/turbo-ci/device-1.env
    NAME=device-intel-gpu-a
    LABELS=turbo-device,intel-gpu
    RUNNER_IMAGE=turbo-ci-runner-intel-gpu
    DOCKER_OPTS=--cpus 8 --memory 24g --memory-swap 24g -e CARGO_BUILD_JOBS=8 --device /dev/dri --group-add <render gid> --group-add <video gid>

    systemctl enable --now turbo-ci-runner@device-1
    gh variable set TURBO_DEVICE_LEVELZERO --body '["self-hosted", "turbo-device", "intel-gpu"]'

Give each a work volume as in "Disk" above. Deleting a variable switches
its lane off: the nightly then skips that device, and a skipped lane is
not a device result.

A device is often shared with other work. Each lane first waits, up to
two hours, for its device to be idle (scripts/device-idle.sh), and reads
it again before each test command and after a failure. A command that
fails with another job on the device waits for the device and runs once
more, and that run decides; a command that fails with the device to
itself is a failure at once. Each build and test command has its own timeout (90 minutes by default).
A lane gives no device verdict if the device stays busy, the idle probe
cannot read it, or a failing command cannot be confirmed on an idle
device. These conditions open or update a "nightly device suite did not
run" issue. A build failure or a test failure confirmed on an idle
device takes precedence and is tracked as a bug. The lane's next passing
run on main closes that bug, naming the run and head it passed at, and
its next run that gives a verdict, passed or failed, closes the "did not
run" issue. The reporter closes only an issue the Actions bot opened
under one of those two titles with the `report` job's signature in its
body. The readings count work from other containers. A service that
holds an Intel GPU without working it reads as idle.

On the NVIDIA GPU a reading is also busy when more than 40 percent of
the card's memory is in use, since a job can hold memory while it does
no work for a moment. A desktop session and servers that stay loaded
hold memory at rest too, and that must stay under the cap or every
reading says another job is there: a failing command then never gets its
second run, and the lane ends as "did not run". On a host that holds
more at rest, raise the cap for its lane:

    gh variable set TURBO_DEVICE_CUDA_IDLE_MEM_PCT --body 55

TURBO_DEVICE_LEVELZERO_IDLE_MEM_PCT is the same for the Intel lane, where
it has no effect today: the Intel drivers publish no device-wide memory
figure, so that reading is the engines' alone.

A reading is busy above 10 percent utilization too. A host whose device
always runs a steady service of its own, such as an inference server
that never stops, never reads idle under that cap, and the lane ends as
"did not run" every night. Raise the busy cap for that lane above the
service's load:

    gh variable set TURBO_DEVICE_LEVELZERO_IDLE_UTIL_PCT --body 60

TURBO_DEVICE_CUDA_IDLE_UTIL_PCT is the same for the NVIDIA lane. Both
caps are whole percents from 0 to 100; any other value stops the lane
before its first reading. A reading over the raised cap still counts as
another job. Under it, the
suite shares the device with that service, so a test that fails only
while the device is shared fails the lane instead of waiting for an idle
device.

A lane's whole server test set needs about 75 GB of the runner's work
volume, so give a device runner 100 GB or more.

## Approval jobs

`TURBO_CI_PR_GATE` can also select the runners for PR update signals,
submitted or edited reviews, dismissals and completed signal runs.
Only events that identify this repository as the PR source use the pool.
Comments lack that information. They run on hosted Ubuntu, as do fork
events, merge group approval checks and runs with the variable unset.

The signal needs only a shell. Approval evaluation needs Git and Python 3.
Use isolated single-job runners. The evaluator posts commit statuses and
reads the approval script from the default branch.
