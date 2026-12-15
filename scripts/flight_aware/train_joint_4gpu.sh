#!/usr/bin/env bash
# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

# Activate the existing OpenPI environment before invoking this script.
GPU_IDS="0,1,2,3"
NUM_GPUS=4
VARIANT="ee-flight"
DATASET_ID="am_bench/lemon_flight116"
EXP_NAME="joint116-fullft-10000-seed0"
TRAIN_STEPS=10000
GLOBAL_BATCH_SIZE=8
SEED=0

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

RESUME=false
for argument in "$@"; do
    case "$argument" in
        -h|--help)
            python scripts/flight_aware/run.py train --help
            exit 0
            ;;
        --resume) RESUME=true ;;
    esac
done

export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export JAX_PLATFORMS=cpu
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

COMMON_ARGS=(
    --variant "$VARIANT"
    --dataset-id "$DATASET_ID"
    --exp-name "$EXP_NAME"
    --steps "$TRAIN_STEPS"
    --batch-size "$GLOBAL_BATCH_SIZE"
    --seed "$SEED"
    "$@"
)

# Statistics and image/token checks must run once, outside torchrun.
# Resume preserves the original statistics and verifies their provenance.
if [[ "$RESUME" == false ]]; then
    python scripts/flight_aware/run.py norm "${COMMON_ARGS[@]}"
fi
python scripts/flight_aware/run.py check "${COMMON_ARGS[@]}"

exec python -m torch.distributed.run \
    --standalone --nnodes=1 --nproc_per_node="$NUM_GPUS" \
    scripts/flight_aware/run.py train \
    "${COMMON_ARGS[@]}" --expected-world-size "$NUM_GPUS"
