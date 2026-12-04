#!/bin/sh
# Runs one job and exits. The just-in-time configuration comes from
# supervise.sh, which asks GitHub for a new one and starts a new container
# for each job, so nothing one job leaves behind reaches the next.
#
# The runner reads the configuration from ACTIONS_RUNNER_INPUT_JITCONFIG,
# so it never appears on a command line, where the docker host's ps would
# show it to every local user.
set -eu
cd /home/runner/actions-runner
: "${RUNNER_JITCONFIG:?supervise.sh passes a just-in-time configuration}"
ACTIONS_RUNNER_INPUT_JITCONFIG=$RUNNER_JITCONFIG
export ACTIONS_RUNNER_INPUT_JITCONFIG
unset RUNNER_JITCONFIG
exec ./run.sh
