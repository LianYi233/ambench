#!/usr/bin/env bash
# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

# Physical GPUs 2 and 3 become local CUDA devices 0 and 1 under torchrun.
GPU_IDS="2,3"
NUM_GPUS=2
VARIANT="ee-flight"
DATASET_ID="am_bench/lemon_flight116"
EXP_NAME="joint116-2gpu-fullft-10000-seed0"
TRAIN_STEPS=10000
GLOBAL_BATCH_SIZE=8
SEED=0
LOG_ROOT="logs/flight_aware"

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

REUSE_NORM=false
RESUME=false
FORWARDED_ARGS=()
while [[ "$#" -gt 0 ]]; do
    case "$1" in
        -h|--help)
            printf '%s\n' 'Physical GPUs 2,3; two ranks; global batch 8 (4 per GPU).'
            printf '%s\n' '--reuse-norm: verify existing normalization without recomputing it.'
            printf '%s\n' '--log-root DIR: parent of a fresh log directory for each invocation.'
            python scripts/flight_aware/run.py train --help
            exit 0
            ;;
        --reuse-norm)
            REUSE_NORM=true
            shift
            ;;
        --log-root)
            if [[ "$#" -lt 2 || -z "$2" || "$2" == --* ]]; then
                printf '%s\n' '--log-root requires a directory.' >&2
                exit 2
            fi
            LOG_ROOT="$2"
            shift 2
            ;;
        --resume)
            RESUME=true
            FORWARDED_ARGS+=("$1")
            shift
            ;;
        *)
            FORWARDED_ARGS+=("$1")
            shift
            ;;
    esac
done

mkdir -p -- "$LOG_ROOT"
LOG_ROOT="$(cd -- "$LOG_ROOT" && pwd)"
RUN_LOG_DIR="$(mktemp -d "$LOG_ROOT/joint116-2gpu-XXXXXXXX")"
LOG_FILE="$RUN_LOG_DIR/launcher.log"
printf '%s\n' "$LOG_FILE" > "$LOG_ROOT/latest_2gpu_log.txt"
# Process substitution preserves the command's exit status while saving both streams.
exec > >(tee -a "$LOG_FILE") 2>&1
printf 'LOG_DIR=%s\nLOG_FILE=%s\n' "$RUN_LOG_DIR" "$LOG_FILE"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export JAX_PLATFORMS=cpu
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
printf '[GPU] Physical devices %s; torchrun local ranks 0,1\n' "$GPU_IDS"
nvidia-smi --id="$GPU_IDS" --query-gpu=index,name,memory.used,memory.total --format=csv

COMMON_ARGS=(
    --variant "$VARIANT"
    --dataset-id "$DATASET_ID"
    --exp-name "$EXP_NAME"
    --steps "$TRAIN_STEPS"
    --batch-size "$GLOBAL_BATCH_SIZE"
    --seed "$SEED"
    "${FORWARDED_ARGS[@]}"
)

if [[ "$RESUME" == false && "$REUSE_NORM" == false ]]; then
    python scripts/flight_aware/run.py norm "${COMMON_ARGS[@]}"
fi
python scripts/flight_aware/run.py check "${COMMON_ARGS[@]}"

exec python -m torch.distributed.run \
    --standalone --nnodes=1 --nproc_per_node="$NUM_GPUS" \
    --log-dir "$RUN_LOG_DIR/ranks" --tee 3 \
    scripts/flight_aware/run.py train \
    "${COMMON_ARGS[@]}" --expected-world-size "$NUM_GPUS"
