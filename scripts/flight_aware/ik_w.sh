#!/usr/bin/env bash
# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
# Paired W0–W4 evaluations using the original EE-Flight model and IK-PID.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
scripts=scripts/flight_aware
experiment=joint116-2gpu-fullft-10000-seed0
health_url=http://127.0.0.1:18007/healthz
export CUDA_DEVICE_ORDER=PCI_BUS_ID JAX_PLATFORMS=cpu

ik_w_usage() {
    echo "A100: bash $scripts/ik_w.sh serve GPU_ID CHECKPOINT_ROOT" >&2
    echo "4090: bash $scripts/ik_w.sh {controlled|resume|compare} {1|5|30} CHECKPOINT_ROOT [USER@HOST]" >&2
    echo "4090: bash $scripts/ik_w.sh status {1|5|30}" >&2
    exit 2
}

ik_w_healthy() {
    local status
    status=$(curl --noproxy '*' --silent --show-error --connect-timeout 3 --max-time 5 \
        --output /dev/null --write-out '%{http_code}' "$health_url") || return 1
    [[ $status == 200 ]]
}

if [[ $# == 2 && $1 == status ]]; then
    exec python "$scripts/ik_w_v3.py" status "$2"
fi
[[ $# -ge 3 && $3 == /* ]] || ik_w_usage
checkpoint="${3%/}/pi05_am_bench_lemon_ee_flight/$experiment/10000"
if [[ $1 == serve ]]; then
    [[ $# == 3 && $2 =~ ^[0-9]+$ ]] || ik_w_usage
    export CUDA_VISIBLE_DEVICES="$2"
    exec python -u "$scripts/run.py" serve --variant ee-flight --dataset-id am_bench/lemon_flight116 \
        --exp-name "$experiment" --checkpoint "$checkpoint" \
        --port 8007 --device cuda:0 --serve-seed 2000 --paired-noise
fi

[[ $1 =~ ^(compare|controlled|resume|check)$ && ( $2 == 1 || $2 == 5 || $2 == 30 ) && \
   ( $# == 3 || ( $# == 4 && $4 =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$ ) ) ]] || ik_w_usage
count=$2
export CUDA_VISIBLE_DEVICES=0
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
export PYTHONPATH="$PWD/ext/openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ $1 == controlled || $1 == resume ]]; then
    exec python -u "$scripts/ik_w_v3.py" "$@"
fi
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total --format=csv
command -v curl >/dev/null
if ! ik_w_healthy 2>/dev/null; then
    listener=$(ss -H -ltn 'sport = :18007')
    if [[ -n $listener ]]; then
        echo "Port 18007 is busy but $health_url failed. Check the existing tunnel and A100 port 8007." >&2
        exit 1
    fi
    [[ $# == 4 ]] || { echo "No tunnel on port 18007. Supply USER@HOST." >&2; exit 1; }
    ssh -fN -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6 \
        -L 127.0.0.1:18007:127.0.0.1:8007 "$4"
    ik_w_healthy || { echo "Check the EE-Flight service on A100 port 8007." >&2; exit 1; }
fi

# Reject a stale tunnel to a healthy but different policy before launching Isaac.
PYTHONPATH="$PWD/$scripts:$PYTHONPATH" timeout 30s python - "$checkpoint" <<'PY'
import sys

from ik_w import validate_server
from openpi_client.websocket_client_policy import WebsocketClientPolicy

client = WebsocketClientPolicy(host="127.0.0.1", port=18007)
validate_server(client.get_server_metadata(), sys.argv[1])
print("[OK] Paired EE-Flight service", sys.argv[1])
PY

if [[ $1 == check ]]; then exit 0; fi

mkdir -p results
output=$(mktemp -d "$PWD/results/ik-w${count}-XXXXXXXX")
printf 'RESULT_DIR=%s\n' "$output"
printf '%s\n' "$output" > "results/latest_ik_w${count}.txt"
files=()
for variant in W0 W1 W2 W3 W4; do
    printf '\n[IK %s] %s rollouts, checkpoint %s\n' "$variant" "$count" "$checkpoint"
    bash "$scripts/reevaluate_energy.sh" "$count" "$checkpoint" --ik-w "$variant" "$output"
    for file in source_commit.txt launcher_exit_code.txt eval_summary.json energy_summary.json \
                energy_report.txt initialization.jsonl energy_trials.jsonl ik_weights.csv; do
        [[ -s "$output/$variant/$file" ]] || { echo "Missing $variant/$file" >&2; exit 1; }
        files+=("$variant/$file")
    done
done

python "$scripts/ik_w_report.py" "$output" | tee "$output/comparison.txt"
grep -Fxq "IK_W_OK=$((5 * count))" "$output/comparison.txt"
cd "$output"
tar -czf ik_w_results.tar.gz.tmp -- comparison.txt comparison.csv comparison.json "${files[@]}"
mv ik_w_results.tar.gz.tmp ik_w_results.tar.gz
printf 'RESULT_DIR=%s\nARCHIVE=%s/ik_w_results.tar.gz\n' "$output" "$output"
