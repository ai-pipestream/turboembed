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
set -u
name=$1 labels=$2
shift 2
repo=${RUNNER_REPO:-ai-pipestream/turboembed}
image=${RUNNER_IMAGE:-turbo-ci-runner}
docker=${DOCKER:-docker}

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

remove_registration() {
  call gh api -X DELETE "repos/$repo/actions/runners/$id" >/dev/null 2>&1 || registration_gone
}

clear_pending() {
  rm -f "$pending" 9>&- || exit 1
  id=
}

# Keep the checkpoint until removal succeeds or the repository's
# named-runner listing confirms that this exact ID is absent.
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

trap stop TERM INT
while :; do
  engine=$(exec 9>&-; engine_id) && [ -n "$engine" ] || { sleep 30 9>&-; continue; }
  $docker rm "$name" 9>&- >/dev/null 2>&1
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
  case $id in ''|*[!0-9]*) echo "turbo-ci: $name: missing ID for $registration" >&2; exit 1 ;; esac
  checkpoint || { echo "turbo-ci: $name: could not checkpoint runner $id" >&2; exit 1; }
  missing_jit=
  case $jit in *[![:space:]]*) ;; *) missing_jit=yes ;; esac
  if [ "$reply" = "$id" ] || [ -n "$missing_jit" ] || [ "$jit" = null ]; then
    trap stop TERM INT
    if [ "$stopping" = yes ]; then stop; fi
    echo "turbo-ci: $name: missing JIT configuration for runner $id" >&2
    finish_registration
    sleep 30 9>&-
    continue
  fi
  if [ "$stopping" = yes ]; then stop; fi
  # Keep the deferred trap until the PID is known. The shell can
  # interrupt wait even if the attached process ignores the signal.
  # shellcheck disable=SC2086
  { exec 9>&-; printf 'RUNNER_JITCONFIG=%s\n' "$jit"; } \
    | $docker run --rm --sig-proxy=false --name "$name" --env-file /dev/stdin "$@" "$image" 9>&- &
  attached=$!
  trap stop_attached TERM INT
  if [ "$stopping" = yes ]; then stop_attached; fi
  wait "$attached"
  status=$?
  trap stop TERM INT
  # A disconnected ssh client can return while its container still works.
  if [ "$status" -eq 255 ]; then
    until original_container_gone; do
      echo "turbo-ci: $name: waiting to confirm the container is gone (exit 255)" >&2
      sleep 60 9>&-
    done
  fi

  finish_registration
  case $status in
    125|126|127|255)
      echo "turbo-ci: $name: docker command exited $status; registration cleanup complete" >&2
      sleep 60 9>&- ;;
    *) sleep 2 9>&- ;;
  esac
done
