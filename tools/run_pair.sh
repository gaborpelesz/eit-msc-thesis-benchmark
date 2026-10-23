#!/usr/bin/env bash
# Run the two arms of a measurement pair alternately, run by run, so that
# slow drift (temperature, background load) falls on both arms equally
# instead of on whichever arm ran second.
#
#   tools/run_pair.sh experiments/<arm-a>.yaml experiments/<arm-b>.yaml
#
# Each arm stays its own campaign in the store; `bench pair --a --b` compares
# them afterwards. Run keys are taken in each spec's own randomized plan order,
# and the arm that goes first alternates between consecutive steps.
#
# Arms that need different host states set them through PRE_A / PRE_B, a
# command run before every run of that arm; a failing command stops the pair.
# The host-controls pilot switches the CPU state this way:
#
#   PRE_A="sudo -n tools/host_prep.sh cpu-restore" PRE_B="sudo -n tools/host_prep.sh cpu" \
#     tools/run_pair.sh experiments/host-pilot-current.yaml experiments/host-pilot-controlled.yaml
set -euo pipefail
cd "$(dirname "$0")/.."
PRE_A=${PRE_A:-}
PRE_B=${PRE_B:-}

keys() { uv run bench plan "$1" | awk '$1 ~ /^[0-9]+$/ && NF == 2 {print $2}'; }

mapfile -t A < <(keys "$1")
mapfile -t B < <(keys "$2")
n=$(( ${#A[@]} > ${#B[@]} ? ${#A[@]} : ${#B[@]} ))
# one_run <spec> <key>: the arm's PRE command, then the run.
one_run() {
  [[ -n "$2" ]] || return 0
  local pre=$PRE_B
  [[ "$1" == "$spec_a" ]] && pre=$PRE_A
  [[ -z "$pre" ]] || bash -c "$pre"
  uv run bench run "$1" --only "$2"
}
spec_a=$1
for ((i = 0; i < n; i++)); do
  if (( i % 2 == 0 )); then one_run "$1" "${A[i]:-}"; one_run "$2" "${B[i]:-}"
  else one_run "$2" "${B[i]:-}"; one_run "$1" "${A[i]:-}"; fi
done
