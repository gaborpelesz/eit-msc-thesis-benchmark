#!/usr/bin/env bash
# Run the final campaign's one-repeat blocks in order,
# final-author-r<FIRST> .. final-author-r<LAST> (vault
# benchmarking/final-campaign.md, D37). Usage, from benchmark/:
#
#   tools/run_final.sh [FIRST] [LAST]        # default 1 5
#
# PREFIX=final tools/run_final.sh 1 1 runs the withdrawn three-width specs.
#
# Each block is a complete campaign; `bench run` resumes a block that was
# interrupted, so re-running this script with the same FIRST continues where it
# stopped. The script stops at the first block `bench run` refuses or that is
# interrupted (non-zero exit): a refused host (clock, governor, quiet GPU,
# fingerprint) must be fixed, not skipped. Failed runs inside a block (OOM,
# timeout) are results and do not stop it. Logs: .data/bench/logs/<prefix>-r<k>.log.
#
# To stop gracefully (finish and record the run in flight, then exit), signal
# the harness itself; Ctrl-C in the tmux pane did not reach it on 2026-11-05:
#   pkill -INT -f 'bin/bench run'
set -euo pipefail

first=${1:-1}
last=${2:-5}
prefix=${PREFIX:-final-author}
here=$(cd "$(dirname "$0")/.." && pwd)
logs="$here/../.data/bench/logs"
mkdir -p "$logs"

cd "$here"
for k in $(seq "$first" "$last"); do
    spec="experiments/$prefix-r$k.yaml"
    echo "=== $(date -u +%FT%TZ) block $k: $spec"
    set +e
    uv run bench run "$spec" 2>&1 | tee -a "$logs/$prefix-r$k.log"
    rc=${PIPESTATUS[0]}
    set -e
    if [ "$rc" -ne 0 ]; then
        echo "=== block $k stopped (bench run exit $rc); fix the cause and re-run: tools/run_final.sh $k $last" >&2
        exit 1
    fi
    echo "=== $(date -u +%FT%TZ) block $k done"
done
