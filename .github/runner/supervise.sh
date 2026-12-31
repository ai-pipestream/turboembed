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
# checkout, target/, TMPDIR and /tmp live there and a full disk stops at this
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

# The system and user services each keep one supervisor per runner name.
# Serialize recovery and registration, including when two units use one name;
# units pointed at different state directories do not share this lock.
case $name in ''|*[!a-zA-Z0-9_.-]*) echo "invalid runner name" >&2; exit 1 ;; esac
state_dir=${STATE_DIRECTORY:-${XDG_STATE_HOME:-"$HOME/.local/state"}/turbo-ci}
umask 077
mkdir -p "$state_dir" || exit 1
pending="$state_dir/$name.pending"
# Only this shell keeps the flock. Close fd 9 before spawning helpers,
# including in command substitutions that can outlive the supervisor.
exec 9>"$state_dir/$name.lock"
flock -n 9 || { echo "turbo-ci: $name: supervisor lock unavailable" >&2; exit 1; }
id=
stopping=no

# Bound each external call of the single shutdown reconciliation attempt.
call() {
  if [ "$stopping" = yes ]; then set -- timeout -k 1 2 "$@"; fi
  "$@" 9>&-
}

# grep exits 1 for an absent line; an error leaves the outcome unknown.
omits_line() (
  exec 9>&-
  printf '%s\n' "$2" | grep -Fx -e "$1" >/dev/null
  [ "$?" -eq 1 ]
)

container_gone() {
  names=$(exec 9>&-; call $docker ps -a --format '{{.Names}}') || return 1
  omits_line "$name" "$names"
}

registration_gone() {
  ids=$(exec 9>&-; call gh api -X GET "repos/$repo/actions/runners" -f name="$registration" --paginate --jq '.runners[].id') || return 1
  omits_line "$id" "$ids"
}

engine_id() {
  call $docker info --format '{{.ID}}'
}

clear_pending() {
  rm -f "$pending" 9>&- || exit 1
  id=
}

# Resolve a successful reply whose ID was unusable. One backoff precedes a
# clean empty absence check, one numeric ID can be deleted, and every other
# result waits. A stop while waiting keeps the name-only record for the operator.
recover_registration() {
  empty=
  while :; do
    if ids=$(exec 9>&-; call gh api -X GET "repos/$repo/actions/runners" -f name="$registration" --paginate --jq '.runners[].id'); then
      set -f
      # shellcheck disable=SC2086
      set -- $ids
      set +f
      if [ "$#" -eq 0 ]; then
        if [ -n "$empty" ]; then
          id=
          return 0
        fi
        empty=yes
      else
        empty=
        if [ "$#" -eq 1 ]; then
          case $1 in ''|*[!0-9]*) ;; *) id=$1; return 0 ;; esac
        fi
      fi
    fi
    if [ "$stopping" = yes ]; then exit 0; fi
    echo "turbo-ci: $name: registration ID for $registration unconfirmed; retrying in 60 seconds" >&2
    sleep 60 9>&-
    if [ "$stopping" = yes ]; then exit 0; fi
  done
}

remove_registration() {
  response=$(exec 9>&-; call gh api -i -X DELETE "repos/$repo/actions/runners/$id" 2>/dev/null) && return 0
  nl='
'
  cr=$(exec 9>&-; printf '\r')
  delete_status=${response%%"$nl"*}
  delete_status=${delete_status%"$cr"}
  proto=${delete_status%% *}
  rest=${delete_status#* }
  case $proto in HTTP/*) ;; *) return 1 ;; esac
  case $rest in
    404 | 404\ *) registration_gone ;;
    *) return 1 ;;
  esac
}

# Keep the checkpoint until removal succeeds or an HTTP 404 lets the
# repository's named-runner listing confirm that this exact ID is absent.
finish_registration() {
  until remove_registration; do
    echo "turbo-ci: $name: cleanup of runner $id unconfirmed; retrying in 60 seconds" >&2
    sleep 60 9>&-
  done
  clear_pending
}

# Use the daemon that issued this run. A different Docker context or a
# failed listing cannot confirm that the old container is gone.
original_container_gone() {
  current=$(exec 9>&-; engine_id) && [ "$current" = "$engine" ] && container_gone
}

reconcile() {
  original_container_gone && remove_registration
}

stop() {
  trap 'exit 0' TERM INT
  stopping=yes
  if [ -n "$id" ] && reconcile; then clear_pending; fi
  exit 0
}

stop_attached() {
  # The local client may ignore TERM. Leave the job and its pending
  # registration alone: the daemon may still be starting the container.
  trap '' TERM INT
  kill -KILL "$attached" 2>/dev/null || :
  wait "$attached" 2>/dev/null || :
  exit 0
}

checkpoint() {
  # Only recovery coordinates go to disk. The encoded JIT configuration
  # remains in memory. Rename publishes the complete record atomically.
  printf '%s %s %s %s\n' "$repo" "$engine" "$registration" "$id" >"$pending.tmp" &&
    mv -f "$pending.tmp" "$pending" 9>&-
}

if [ -f "$pending" ]; then
  IFS=' ' read -r saved_repo engine registration id <"$pending" || { echo "turbo-ci: $name: inspect the pending registration in $pending" >&2; exit 1; }
  stamp=${registration#"$name-"}
  if [ "$saved_repo" != "$repo" ] || [ -z "$engine" ] || [ "$stamp" = "$registration" ]; then
    echo "turbo-ci: $name: inspect the pending registration in $pending" >&2
    exit 1
  fi
  case $id in ''|*[!0-9]*)
    echo "turbo-ci: $name: no confirmed ID for $registration; reconcile $pending before restarting" >&2
    exit 1 ;;
  esac
  trap stop TERM INT
  until reconcile; do
    echo "turbo-ci: $name: cleanup of previous runner $id unconfirmed" >&2
    sleep 60 9>&-
  done
  clear_pending
fi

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
  script=$(exec 9>&-; verify_script && wipe_script) || return 1
  { exec 9>&-; printf '%s\n' "$script"; } | $docker run -i --rm --user root --network none \
      --mount "type=bind,src=$work_dir,dst=/w,bind-propagation=rprivate" \
      --entrypoint sh "$image" -s /w "$work_image" 9>&-
}

work_args=
if [ -n "$work_dir" ]; then
  # The volume holds /tmp too: some steps make their scratch directories
  # there by name, away from TMPDIR's home directory. wipe makes _tmp.
  work_args="-v $work_dir:$work -v $work_dir/_tmp:/tmp -e TMPDIR=$work/_tmp"
fi

trap stop TERM INT
while :; do
  engine=$(exec 9>&-; engine_id) && [ -n "$engine" ] || { sleep 30 9>&-; continue; }
  # A non-force remove refuses a live container. Retry it alongside the
  # exact-name absence check before wiping or registering another job.
  until $docker rm "$name" 9>&- >/dev/null 2>&1 || container_gone; do
    echo "turbo-ci: $name: waiting to confirm the container is gone before startup" >&2
    sleep 60 9>&-
  done
  wipe || { echo "turbo-ci: $name: work volume $work_dir unavailable, not taking jobs" >&2; sleep 60 9>&-; continue; }
  registration="$name-$(exec 9>&-; date +%s)"
  # Leave the name for an operator if the unit dies before GitHub returns
  # an ID. Defer TERM across the POST and publication of its returned ID.
  trap 'stopping=yes' TERM INT
  checkpoint || exit 1
  if [ "$stopping" = yes ]; then clear_pending; exit 0; fi
  # shellcheck disable=SC2086
  if ! reply=$(exec 9>&-; gh api -X POST "repos/$repo/actions/runners/generate-jitconfig" \
          -f name="$registration" -F runner_group_id=1 $label_args \
          --jq '"\(.runner.id) \(.encoded_jit_config)"'); then
    if [ "$stopping" = yes ]; then exit 0; fi
    trap stop TERM INT
    clear_pending
    sleep 30 9>&-
    continue
  fi
  id=${reply%% *} jit=${reply#* }
  # A successful POST may already hold a registration. Never replace it
  # without reconciling its numeric ID, recovered by name when necessary.
  unusable=
  case $reply in *' '*) ;; *) unusable=yes ;; esac
  case $id in ''|*[!0-9]*)
    unusable=yes
    id=
    recover_registration
    ;;
  esac
  case $jit in null) unusable=yes ;; *[![:space:]]*) ;; *) unusable=yes ;; esac
  if [ -n "$unusable" ]; then
    if [ -n "$id" ]; then
      checkpoint || { echo "turbo-ci: $name: could not checkpoint runner $id" >&2; exit 1; }
    fi
    trap stop TERM INT
    if [ "$stopping" = yes ]; then
      [ -n "$id" ] || clear_pending
      stop
    fi
    if [ -n "$id" ]; then
      echo "turbo-ci: $name: unusable registration reply; reconciling runner $id" >&2
      finish_registration
    else
      clear_pending
    fi
    sleep 30 9>&-
    continue
  fi
  checkpoint || { echo "turbo-ci: $name: could not checkpoint runner $id" >&2; exit 1; }
  if [ "$stopping" = yes ]; then stop; fi
  # Keep the deferred trap until the PID is known. The shell can
  # interrupt wait even if the attached process ignores the signal.
  # shellcheck disable=SC2086
  { exec 9>&-; printf 'RUNNER_JITCONFIG=%s\n' "$jit"; } \
    | $docker run --rm --sig-proxy=false --name "$name" --env-file /dev/stdin $work_args "$@" "$image" 9>&- &
  attached=$!
  trap stop_attached TERM INT
  if [ "$stopping" = yes ]; then stop_attached; fi
  wait "$attached"
  status=$?
  trap stop TERM INT
  # A disconnected ssh client or a name conflict can leave another container working.
  if [ "$status" -eq 125 ] || [ "$status" -eq 255 ]; then
    until original_container_gone; do
      echo "turbo-ci: $name: waiting to confirm the container is gone (exit $status)" >&2
      sleep 60 9>&-
    done
  fi
  # The container is gone: empty the volume before the next job.
  wipe

  # After a normal job GitHub usually removed the registration already.
  finish_registration
  case $status in
    125|126|127|255)
      echo "turbo-ci: $name: docker command exited $status; registration cleanup complete" >&2
      sleep 60 9>&- ;;
    *) sleep 2 9>&- ;;
  esac
done
