#!/bin/sh
# supervise.sh NAME LABELS [docker run options...]
#
# Keeps one ephemeral runner going: asks GitHub for a just-in-time
# runner configuration that takes a single job, runs it in a new
# container that is removed afterwards, and repeats. LABELS is a comma
# list, to which self-hosted, Linux and X64 are added. DOCKER may name
# another docker command, such as "ssh storage-host docker", to run the
# container on a host without a GitHub login. The configuration goes to
# the container on standard input, never on a command line.
#
# WORK_DIR, when set, is a directory on the docker host where this
# runner's own size-capped filesystem is mounted (a loop-mounted ext4
# image, see /etc/fstab). It becomes the runner's _work directory, so the
# checkout, target/ and TMPDIR live there and a full disk stops at this
# runner instead of filling the host's root filesystem. Each wipe checks the mount against
# WORK_IMAGE (the expected loop backing file) and requires its root marker.
set -u
name=$1 labels=$2
shift 2
repo=${RUNNER_REPO:-ai-pipestream/turboembed}
image=${RUNNER_IMAGE:-turbo-ci-runner}
docker=${DOCKER:-docker}
work_dir=${WORK_DIR:-}
work_image=${WORK_IMAGE:-}
work=/home/runner/actions-runner/_work

if [ -n "$work_image" ] && [ -z "$work_dir" ]; then
  echo "turbo-ci: $name: WORK_IMAGE requires WORK_DIR" >&2
  exit 1
fi
if [ -n "$work_dir" ] && [ -z "$work_image" ]; then
  echo "turbo-ci: $name: WORK_DIR requires WORK_IMAGE" >&2
  exit 1
fi

label_args=
for l in self-hosted Linux X64 $(echo "$labels" | tr , ' '); do
  label_args="$label_args -f labels[]=$l"
done

# Run in the wipe helper, after Docker has bound the source. The device
# number and backing file come from the Docker host's kernel. A private
# bind pins the checked filesystem until the cleanup script finishes.
verify_script() {
  cat <<'VERIFY'
set -eu
mount=$(findmnt --kernel --nocanonicalize --mountpoint "$1" --submounts --noheadings --raw --output FSROOT,FSTYPE,MAJ:MIN)
device=$(stat --format '%Hd:%Ld' -- "$1")
# Additional rows identify nested mounts. Only the root of a single
# ext4 filesystem on the device we are actually addressing is eligible.
[ "$mount" = "/ ext4 $device" ] || { echo "turbo-ci: unexpected work mount" >&2; exit 1; }
if ! printf '%s\n' "$2" | cmp -s - "/sys/dev/block/$device/loop/backing_file"; then
  echo "turbo-ci: unexpected or unavailable loop backing file" >&2
  exit 1
fi
VERIFY
}

# The script that empties the runner's filesystem, given as $1, keeping
# only the marker, and recreates TMPDIR. It fails when the marker is
# missing. lost+found is not kept: the volume's root belongs to the job's
# user, so a job can replace that directory with one of its own and leave
# files in it for the next job (e2fsck makes it again when it needs it).
# It goes on standard input so that it survives DOCKER being ssh.
# test-wipe.sh runs it against a scratch directory.
wipe_script() {
  # shellcheck disable=SC2016
  printf '%s\n' \
    'set -e' \
    'test -f "$1/.turbo-ci-volume" || { echo "turbo-ci: $1 is not the runner volume" >&2; exit 1; }' \
    'find "$1" -mindepth 1 -maxdepth 1 ! -name .turbo-ci-volume -exec rm -rf {} +' \
    'mkdir -p "$1/_tmp" && chown 1001:1001 "$1" "$1/_tmp" && chmod 1777 "$1/_tmp"'
}

wipe() {
  [ -n "$work_dir" ] || [ -n "$work_image" ] || return 0
  # ssh joins its command arguments. Accept only literal absolute paths
  # that retain their meaning in a remote shell and Docker mount spec.
  for path in "$work_dir" "$work_image"; do
    case $path in *[!a-zA-Z0-9_./-]*) return 1 ;; /*) ;; *) return 1 ;; esac
  done
  [ "${work_image##*/}" = "$name.img" ] || return 1
  script=$(verify_script && wipe_script) || return 1
  printf '%s\n' "$script" | $docker run -i --rm --user root --network none \
      --mount "type=bind,src=$work_dir,dst=/w,bind-propagation=rprivate" \
      --entrypoint sh "$image" -s /w "$work_image"
}

# The container is named after the runner, so a stop of this script, or a
# container left from a crash, is cleaned up by name.
trap '$docker rm -f "$name" >/dev/null 2>&1; exit 0' TERM INT

work_args=
if [ -n "$work_dir" ]; then
  work_args="-v $work_dir:$work -e TMPDIR=$work/_tmp"
fi

while :; do
  $docker rm -f "$name" >/dev/null 2>&1
  wipe || { echo "turbo-ci: $name: work volume $work_dir unavailable, not taking jobs" >&2; sleep 60; continue; }
  # A runner killed mid-job stays registered until GitHub drops it, so
  # each configuration gets a name of its own.
  # shellcheck disable=SC2086
  reply=$(gh api -X POST "repos/$repo/actions/runners/generate-jitconfig" \
          -f name="$name-$(date +%s)" -F runner_group_id=1 $label_args \
          --jq '"\(.runner.id) \(.encoded_jit_config)"') || { sleep 30; continue; }
  id=${reply%% *} jit=${reply#* }
  # shellcheck disable=SC2086
  printf 'RUNNER_JITCONFIG=%s\n' "$jit" \
    | $docker run --rm --name "$name" --env-file /dev/stdin $work_args "$@" "$image"
  status=$?
  wipe
  # The runner takes at most one job, and once docker run returns it can
  # take none, so its registration is removed whatever the status. After
  # a job GitHub has removed it already and the call fails quietly. When
  # the container did not start, or the runner in it never came online,
  # this keeps it from counting toward the repository's limit of runners.
  removed=yes
  gh api -X DELETE "repos/$repo/actions/runners/$id" >/dev/null 2>&1 \
    || removed=no
  case $status in
    # 125 to 127: docker run itself failed, or the docker command could
    # not run. 255: ssh failed, with DOCKER set to an ssh command. No
    # container started, so the next try waits a minute instead of
    # registering another runner at once.
    125|126|127|255)
      echo "turbo-ci: $name: the container did not start ($status);" \
        "runner $id removed: $removed" >&2
      sleep 60
      continue
      ;;
  esac
  sleep 2
done
