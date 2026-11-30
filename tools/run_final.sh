#!/usr/bin/env bash
# Run the final campaign's one-repeat blocks in order,
# final-author-r<FIRST> .. final-author-r<LAST> (vault
# benchmarking/final-campaign.md, D38). Usage, from the repository root:
#
#   tools/run_final.sh [FIRST] [LAST]        # default 1 5
#   PREFIX=m8-author tools/run_final.sh 4 5  # the M8 blocks m8-author-r4..r5
#
# Each block is a complete campaign; `bench run` resumes a block that was
# interrupted, so re-running this script with the same FIRST continues where it
# stopped. Failed runs inside a block (OOM, timeout) are results and do not
# stop it. Logs: .data/bench/logs/<prefix>-r<k>.log.
#
# When `bench run` refuses (exit 1: a host check failed before or between runs,
# or verify, image or fingerprint did not match), the script waits RETRY_WAIT
# seconds (default 900) and runs the same block again, at most RETRIES times
# (default 8, so 2 h), because an unattended machine would otherwise sit idle
# for days on a transient failure (author, 2026-11-09). Nothing is skipped:
# every attempt repeats every check, and a check that keeps failing still stops
# the script, which then has to be fixed and re-run. A stop the operator asked
# for (exit 130) or any other exit stops at once. Every attempt is logged.
#
# To stop gracefully (finish and record the run in flight, then exit), signal
# the harness itself; Ctrl-C in the tmux pane did not reach it on 2026-11-05:
#   pkill -INT -f 'bin/bench run'
set -euo pipefail

first=${1:-1}
last=${2:-5}
retry_wait=${RETRY_WAIT:-900}
retries=${RETRIES:-8}
prefix=${PREFIX:-final-author}
here=$(cd "$(dirname "$0")/.." && pwd)
logs="$here/../.data/bench/logs"
mkdir -p "$logs"

cd "$here"
for k in $(seq "$first" "$last"); do
    spec="experiments/$prefix-r$k.yaml"
    attempt=0
    while true; do
        echo "=== $(date -u +%FT%TZ) block $k: $spec (attempt $((attempt + 1)))" | tee -a "$logs/$prefix-r$k.log"
        set +e
        uv run bench run "$spec" 2>&1 | tee -a "$logs/$prefix-r$k.log"
        rc=${PIPESTATUS[0]}
        set -e
        if [ "$rc" -eq 1 ] && [ "$attempt" -lt "$retries" ]; then
            attempt=$((attempt + 1))
            echo "=== $(date -u +%FT%TZ) block $k refused (exit 1); retry $attempt of $retries in ${retry_wait}s" | tee -a "$logs/$prefix-r$k.log"
            sleep "$retry_wait"
            continue
        fi
        break
    done
    if [ "$rc" -ne 0 ]; then
        echo "=== block $k stopped (bench run exit $rc); fix the cause and re-run: tools/run_final.sh $k $last" >&2
        exit 1
    fi
    echo "=== $(date -u +%FT%TZ) block $k done"
done
