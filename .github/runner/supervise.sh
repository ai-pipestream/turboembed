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

# The container is named after the runner, so a stop of this script, or a
# container left from a crash, is cleaned up by name.
trap '$docker rm -f "$name" >/dev/null 2>&1; exit 0' TERM INT

while :; do
  $docker rm -f "$name" >/dev/null 2>&1
  # A runner killed mid-job stays registered until GitHub drops it, so
  # each configuration gets a name of its own.
  # shellcheck disable=SC2086
  reply=$(gh api -X POST "repos/$repo/actions/runners/generate-jitconfig" \
          -f name="$name-$(date +%s)" -F runner_group_id=1 $label_args \
          --jq '"\(.runner.id) \(.encoded_jit_config)"') || { sleep 30; continue; }
  id=${reply%% *} jit=${reply#* }
  # shellcheck disable=SC2086
  printf 'RUNNER_JITCONFIG=%s\n' "$jit" \
    | $docker run --rm --name "$name" --env-file /dev/stdin "$@" "$image"
  status=$?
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
