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
set -euo pipefail
cd "$(dirname "$0")/.."

keys() { uv run bench plan "$1" | awk '$1 ~ /^[0-9]+$/ && NF == 2 {print $2}'; }

mapfile -t A < <(keys "$1")
mapfile -t B < <(keys "$2")
n=$(( ${#A[@]} > ${#B[@]} ? ${#A[@]} : ${#B[@]} ))
for ((i = 0; i < n; i++)); do
  if (( i % 2 == 0 )); then first=("$1" "${A[i]:-}"); second=("$2" "${B[i]:-}")
  else first=("$2" "${B[i]:-}"); second=("$1" "${A[i]:-}"); fi
  [[ -n "${first[1]}" ]] && uv run bench run "${first[0]}" --only "${first[1]}"
  [[ -n "${second[1]}" ]] && uv run bench run "${second[0]}" --only "${second[1]}"
done
