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

# A replacement supervisor may find an older remote job still running.
# Only the plain docker command gets the explicit operator stop by name.
trap 'exit 0' TERM INT

# grep exits 1 for an absent line; an error leaves the outcome unknown.
omits_line() {
  grep -Fx -e "$1" >/dev/null
  [ "$?" -eq 1 ]
}

container_gone() {
  names=$($docker ps -a --format '{{.Names}}') || return 1
  printf '%s\n' "$names" | omits_line "$name"
}

registration_gone() {
  ids=$(gh api -X GET "repos/$repo/actions/runners" -f name="$registration" --paginate --jq '.runners[].id') || return 1
  printf '%s\n' "$ids" | omits_line "$id"
}

# Resolve a successful reply whose ID was unusable. A clean empty listing
# confirms absence, one numeric ID can be deleted, and every other result waits.
recover_registration() {
  while :; do
    if ids=$(gh api -X GET "repos/$repo/actions/runners" -f name="$registration" --paginate --jq '.runners[].id'); then
      set -f
      set -- $ids
      set +f
      if [ "$#" -eq 0 ]; then
        id=
        return 0
      fi
      if [ "$#" -eq 1 ]; then
        case $1 in ''|*[!0-9]*) ;; *) id=$1; return 0 ;; esac
      fi
    fi
    echo "turbo-ci: $name: registration ID for $registration unconfirmed; retrying in 60 seconds" >&2
    sleep 60
  done
}

finish_registration() {
  until gh api -X DELETE "repos/$repo/actions/runners/$id" >/dev/null 2>&1 || registration_gone; do
    echo "turbo-ci: $name: cleanup of runner $id unconfirmed; retrying in 60 seconds" >&2
    sleep 60
  done
}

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

work_args=
if [ -n "$work_dir" ]; then
  work_args="-v $work_dir:$work -e TMPDIR=$work/_tmp"
fi

while :; do
  # A non-force remove refuses a live container. Retry it alongside the
  # exact-name absence check before wiping or registering another job.
  if ! $docker rm "$name" >/dev/null 2>&1; then
    until $docker rm "$name" >/dev/null 2>&1 || container_gone; do
      echo "turbo-ci: $name: waiting to confirm the container is gone before startup" >&2
      sleep 60
    done
  fi
  wipe || { echo "turbo-ci: $name: work volume $work_dir unavailable, not taking jobs" >&2; sleep 60; continue; }
  # A runner killed mid-job stays registered until GitHub drops it, so
  # each configuration gets a name of its own.
  registration="$name-$(date +%s)"
  # shellcheck disable=SC2086
  reply=$(gh api -X POST "repos/$repo/actions/runners/generate-jitconfig" \
          -f name="$registration" -F runner_group_id=1 $label_args \
          --jq '"\(.runner.id) \(.encoded_jit_config)"') || { sleep 30; continue; }
  id=${reply%% *} jit=${reply#* }
  # A successful POST may already hold a registration. Never replace it
  # without reconciling its numeric ID, recovered by name when necessary.
  unusable=
  case $reply in *' '*) ;; *) unusable=yes ;; esac
  case $id in ''|*[!0-9]*)
    unusable=yes
    recover_registration
    ;;
  esac
  case $jit in null) unusable=yes ;; *[![:space:]]*) ;; *) unusable=yes ;; esac
  if [ -n "$unusable" ]; then
    if [ -n "$id" ]; then
      echo "turbo-ci: $name: unusable registration reply; reconciling runner $id" >&2
      finish_registration
    fi
    sleep 30
    continue
  fi
  if [ "$docker" = docker ]; then
    trap 'docker rm -f "$name" >/dev/null 2>&1; exit 0' TERM INT
  fi
  # shellcheck disable=SC2086
  printf 'RUNNER_JITCONFIG=%s\n' "$jit" \
    | $docker run --rm --name "$name" --env-file /dev/stdin $work_args "$@" "$image"
  status=$?
  trap 'exit 0' TERM INT
  # A disconnected ssh client or a name conflict can leave another container working.
  if [ "$status" -eq 125 ] || [ "$status" -eq 255 ]; then
    until container_gone; do
      echo "turbo-ci: $name: waiting to confirm the container is gone (exit $status)" >&2
      sleep 60
    done
  fi
  # The container is gone: empty the volume before the next job.
  wipe

  # After a normal job GitHub usually removed the registration already.
  finish_registration
  case $status in
    125|126|127|255)
      echo "turbo-ci: $name: docker command exited $status; runner $id cleanup complete" >&2
      sleep 60 ;;
    *) sleep 2 ;;
  esac
done
