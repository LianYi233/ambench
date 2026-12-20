#!/usr/bin/env bash
# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
# Shared 4090 service and tunnel checks for online C and full D comparisons.
set -euo pipefail

HEALTH_URL=http://127.0.0.1:18006/healthz
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cpu
export PYTHONFAULTHANDLER=1
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"

d_count=
if [[ ${1:-} == --full-d ]]; then
    [[ ${2:-} == 5 || ${2:-} == 30 ]] || exit 2
    d_count=$2
    shift 2
fi

if [[ $# -lt 1 || $# -gt 2 || $1 != /* || ( $# == 2 && ! $2 =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$ ) ]]; then
    printf 'Usage: bash %s EXPECTED_FULL_CHECKPOINT [USER@HOST]\n' "$0" >&2
    exit 2
fi

healthy() {
    local status
    status=$(curl --noproxy '*' --silent --show-error --connect-timeout 3 --max-time 5 \
        --output /dev/null --write-out '%{http_code}' "$HEALTH_URL") || return 1
    [[ $status == 200 ]]
}

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD/ext/openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total --format=csv
command -v curl >/dev/null
if ! healthy 2>/dev/null; then
    listener=$(ss -H -ltn 'sport = :18006')
    if [[ -n $listener ]]; then
        echo "Port 18006 is busy but $HEALTH_URL failed. Check the existing tunnel and A100 server on 8006." >&2
        exit 1
    fi
    if [[ $# != 2 ]]; then
        echo "No tunnel on port 18006. Supply USER@HOST or start the tunnel first." >&2
        exit 1
    fi
    ssh -fN -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6 \
        -L 127.0.0.1:18006:127.0.0.1:8006 "$2"
    healthy || { echo "Check the WholeBody C server on A100 port 8006." >&2; exit 1; }
fi

mkdir -p results
if [[ -n $d_count ]]; then
    exec bash scripts/flight_aware/wb_d.sh "$d_count" "$1"
fi
output=$(mktemp -d "$PWD/results/wb-c-XXXXXXXX")
printf 'RESULT_DIR=%s\n' "$output"
{
    printf 'SOURCE_COMMIT=%s\n' "$(git rev-parse HEAD 2>/dev/null || printf unknown)"
    python -u scripts/flight_aware/wb_c.py --headless --device cuda:0 --output-dir "$output" \
        --expected-checkpoint "$1"
} 2>&1 | tee "$output/run.log"

cd "$output"
grep -aFxq 'WB_C_OK=12' run.log || { echo "Missing WB_C_OK=12. Check $output/run.log." >&2; exit 1; }
files=(run.log manifest.json initialization.jsonl trace.csv summary.csv windows.csv medians.json predictions.npz requests.jsonl)
for file in "${files[@]}"; do
    [[ -f "$file" && -s "$file" ]] || { echo "Missing or empty result: $file" >&2; exit 1; }
done
[[ -d initialization ]] || { echo "Missing initialization traces." >&2; exit 1; }
tar -czf wb_c_results.tar.gz.tmp -- "${files[@]}" initialization
mv wb_c_results.tar.gz.tmp wb_c_results.tar.gz
printf 'ARCHIVE=%s/wb_c_results.tar.gz\n' "$output"
