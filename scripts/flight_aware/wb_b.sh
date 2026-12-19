#!/usr/bin/env bash
# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
# Local 4090 launcher for paired WholeBody B0–B3 diagnostics.
set -euo pipefail

SCRIPT_DIR=scripts/flight_aware
HEALTH_URL=http://127.0.0.1:18005/healthz
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cpu
export PYTHONFAULTHANDLER=1
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"

usage() {
    printf 'Usage: bash %s run EXPECTED_FULL_CHECKPOINT [USER@HOST]\n' "$0" >&2
    printf '       bash %s replay SOURCE_DIR\n' "$0" >&2
    exit 2
}

healthy() {
    local status
    status=$(curl --noproxy '*' --silent --show-error --connect-timeout 3 --max-time 5 \
        --output /dev/null --write-out '%{http_code}' "$HEALTH_URL") || return 1
    [[ $status == 200 ]]
}

case "${1:-}" in
    run)
        [[ ($# == 2 || $# == 3) && $2 == /* ]] || usage
        if [[ $# == 3 && ! $3 =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$ ]]; then usage; fi
        args=(--expected-checkpoint "$2")
        ;;
    replay)
        [[ $# == 2 && -s "$2/capture.json" ]] || usage
        source_dir=$(realpath -e -- "$2")
        args=(--from-capture "$source_dir")
        ;;
    *) usage ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD/ext/openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total --format=csv
if [[ $1 == run ]] && ! healthy 2>/dev/null; then
    listener=$(ss -H -ltn 'sport = :18005')
    if [[ -n $listener ]]; then
        echo "Port 18005 is busy but $HEALTH_URL failed. Check the existing tunnel and A100 server on 8005." >&2
        exit 1
    fi
    if [[ $# != 3 ]]; then
        echo "No tunnel on port 18005. Supply USER@HOST or start the tunnel first." >&2
        exit 1
    fi
    bash "$SCRIPT_DIR/open_joint_tunnel.sh" "$3"
    healthy || { echo "Check the WholeBody server on A100 port 8005." >&2; exit 1; }
fi

mkdir -p results
output=$(mktemp -d "$PWD/results/wb-b-$1-XXXXXXXX")
printf 'RESULT_DIR=%s\n' "$output"
{
    printf 'SOURCE_COMMIT=%s\n' "$(git rev-parse HEAD 2>/dev/null || printf unknown)"
    python -u "$SCRIPT_DIR/wb_b.py" --headless --device cuda:0 --output-dir "$output" "${args[@]}"
} \
    2>&1 | tee "$output/run.log"

cd "$output"
grep -aFxq 'WB_B_OK=12' run.log || { echo "Missing WB_B_OK=12. Check $output/run.log." >&2; exit 1; }
frozen=(frozen-*.npz)
[[ ${#frozen[@]} == 3 ]] || { echo "Expected three frozen captures in $output" >&2; exit 1; }
files=(run.log capture.json "${frozen[@]}" initialization.jsonl trace.csv summary.csv phases.csv medians.json)
for file in "${files[@]}"; do
    [[ -s "$file" ]] || { echo "Missing or empty result: $file" >&2; exit 1; }
done
[[ -d initialization ]] || { echo "Missing initialization traces." >&2; exit 1; }
tar -czf wb_b_results.tar.gz.tmp -- "${files[@]}" initialization
mv wb_b_results.tar.gz.tmp wb_b_results.tar.gz
printf 'ARCHIVE=%s/wb_b_results.tar.gz\n' "$output"
