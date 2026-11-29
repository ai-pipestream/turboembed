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

while :; do
  $docker rm "$name" >/dev/null 2>&1
  # A runner killed mid-job stays registered until GitHub drops it, so
  # each configuration gets a name of its own.
  registration="$name-$(date +%s)"
  # shellcheck disable=SC2086
  reply=$(gh api -X POST "repos/$repo/actions/runners/generate-jitconfig" \
          -f name="$registration" -F runner_group_id=1 $label_args \
          --jq '"\(.runner.id) \(.encoded_jit_config)"') || { sleep 30; continue; }
  id=${reply%% *} jit=${reply#* }
  if [ "$docker" = docker ]; then
    trap 'docker rm -f "$name" >/dev/null 2>&1; exit 0' TERM INT
  fi
  # shellcheck disable=SC2086
  printf 'RUNNER_JITCONFIG=%s\n' "$jit" \
    | $docker run --rm --name "$name" --env-file /dev/stdin "$@" "$image"
  status=$?
  trap 'exit 0' TERM INT
  # A disconnected ssh client can return while its container still works.
  if [ "$status" -eq 255 ]; then
    until container_gone; do
      echo "turbo-ci: $name: waiting to confirm the container is gone (exit 255)" >&2
      sleep 60
    done
  fi

  # After a normal job GitHub usually removed the registration already.
  # A failed DELETE alone cannot tell us that. Keep this ID until removal
  # succeeds or the repository's named-runner listing confirms its absence.
  until gh api -X DELETE "repos/$repo/actions/runners/$id" >/dev/null 2>&1 || registration_gone; do
    echo "turbo-ci: $name: cleanup of runner $id unconfirmed; retrying in 60 seconds" >&2
    sleep 60
  done
  case $status in
    125|126|127|255)
      echo "turbo-ci: $name: docker command exited $status; runner $id cleanup complete" >&2
      sleep 60 ;;
    *) sleep 2 ;;
  esac
done
