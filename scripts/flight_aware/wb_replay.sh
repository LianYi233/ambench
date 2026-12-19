#!/usr/bin/env bash
# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
# Run on the recording workstation. No server, policy weights, or network calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p logs/flight_aware
log=$(mktemp logs/flight_aware/wb-replay-XXXXXXXX.log)
printf 'LOG=%s\n' "$log"
printf 'SOURCE=%s\n' "$(git rev-parse HEAD)" | tee "$log"
python -u scripts/flight_aware/wb_replay.py 2>&1 | tee -a "$log"
grep -qx 'OFFLINE_OK=116' "$log" || { echo "Incomplete offline audit. See $log" >&2; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
nvidia-smi --id=0 --query-gpu=name,memory.used,memory.total --format=csv | tee -a "$log"
python -u scripts/flight_aware/wb_replay_sim.py --count 3 --headless --device cuda:0 2>&1 | tee -a "$log"
grep -q '^REPLAY_SIM_OK=12 RESULT_DIR=' "$log" || { echo "Incomplete physics replay. See $log" >&2; exit 1; }
printf 'LOG=%s\n' "$log"
