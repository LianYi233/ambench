#!/usr/bin/env bash
# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

GPU_ID=0
VARIANT="ee-flight"
DATASET_ID="am_bench/lemon_flight116"
EXP_NAME="joint116-fullft-10000-seed0"
TRAIN_STEPS=10000
SERVER_PORT=8005

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export JAX_PLATFORMS=cpu

# run.py binds the server to loopback and reads checkpoint-local statistics.
exec python scripts/flight_aware/run.py serve \
    --variant "$VARIANT" \
    --dataset-id "$DATASET_ID" \
    --exp-name "$EXP_NAME" \
    --steps "$TRAIN_STEPS" \
    --port "$SERVER_PORT" \
    --device cuda:0 \
    "$@"
