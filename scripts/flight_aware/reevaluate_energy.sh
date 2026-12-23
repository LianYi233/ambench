#!/usr/bin/env bash
# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

GPU_ID=0
SERVER_HOST=127.0.0.1
SERVER_PORT=18005
SEED=2000
CAPACITY_WH=100
INITIAL_SOC=1
DELIVERY_CONFIRM_S=0.3
RELEASE_FORCE_THRESHOLD_N=0.05
TRACKING_STRIDE=12

PAIRED_OUTPUT=
EXTRA_ARGS=()
RESULT_PREFIX=joint116-ee-flight
if [[ $# -eq 3 && "$3" == "--wholebody" ]]; then
    EXTRA_ARGS+=(--wholebody)
    RESULT_PREFIX=wholebody116
    set -- "$1" "$2"
elif [[ $# -eq 5 && $3 == --wholebody-d && $4 =~ ^D[012]$ && $5 == /* ]]; then
    case "$1" in
        5) SEED=2100 ;;
        30) SEED=2200 ;;
        *) exit 2 ;;
    esac
    SERVER_PORT=18006
    PAIRED_OUTPUT="$5/$4"
    EXTRA_ARGS+=(--wholebody --wholebody-d "$4")
    set -- "$1" "$2"
elif [[ $# -eq 6 && $1 == 1 && $3 == --ik-w-v3 && $4 =~ ^W[0-4]$ && $5 == /* && $6 =~ ^(2290|230[0-4]|24[0-2][0-9])$ ]]; then
    SEED=$6
    SERVER_PORT=18007
    PAIRED_OUTPUT="$5"
    EXTRA_ARGS+=(--ik-w "$4" --controlled-delivery)
    set -- "$1" "$2"
elif [[ $# -eq 5 && $3 == --ik-w && $4 =~ ^W[0-4]$ && $5 == /* ]]; then
    case "$1" in
        1) SEED=2290 ;;
        5) SEED=2300 ;;
        30) SEED=2400 ;;
        *) exit 2 ;;
    esac
    SERVER_PORT=18007
    PAIRED_OUTPUT="$5/$4"
    EXTRA_ARGS+=(--ik-w "$4")
    set -- "$1" "$2"
fi

if [[ "$#" -ne 2 || ! "$1" =~ ^[1-9][0-9]*$ || -z "$2" || "$2" == -* ]]; then
    printf 'Usage: bash %s NUM_ROLLOUTS EXPECTED_SERVER_CHECKPOINT [--wholebody]\n' "$0" >&2
    printf '%s\n' 'Start with 3 diagnostic rollouts; use 30 after checking the results and video.' >&2
    exit 2
fi
NUM_ROLLOUTS="$1"
EXPECTED_CHECKPOINT="$2"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

# Reuse a healthy model server and tunnel. Never create a second forwarding
# listener or stop another GPU process from an evaluation launcher.
curl --noproxy '*' --fail --silent --show-error \
    --connect-timeout 3 --max-time 5 \
    "http://${SERVER_HOST}:${SERVER_PORT}/healthz"
printf '\n'

mkdir -p results
if [[ -n $PAIRED_OUTPUT ]]; then
    OUTPUT_DIR=$PAIRED_OUTPUT
    mkdir "$OUTPUT_DIR"
    export PYTHONPATH="$PWD/scripts/flight_aware${PYTHONPATH:+:$PYTHONPATH}"
else
    OUTPUT_DIR="$(mktemp -d "$REPO_ROOT/results/${RESULT_PREFIX}-energy${NUM_ROLLOUTS}-XXXXXXXX")"
    printf '%s\n' "$OUTPUT_DIR" > results/latest_energy_eval_dir.txt
fi
exec > >(tee -a "$OUTPUT_DIR/launcher.log") 2>&1
printf 'RESULT_DIR=%s\n' "$OUTPUT_DIR"
git rev-parse HEAD > "$OUTPUT_DIR/source_commit.txt"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export JAX_PLATFORMS=cpu
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export AMBENCH_GRIPPER_CONTACTS=1
export AMBENCH_LEMON_CONTACT_MODEL=compliant
export AMBENCH_LEMON_CONTACT_STIFFNESS=2000
export AMBENCH_LEMON_CONTACT_DAMPING=10
nvidia-smi --id="$GPU_ID" --query-gpu=index,name,memory.used,memory.total --format=csv

# Check the streaming encoder before starting the simulator.
python - <<'PY'
import imageio.v2
import imageio_ffmpeg
print("Video encoder:", imageio_ffmpeg.get_ffmpeg_version(), flush=True)
PY

set +e
python -u -m ambench_learn.policies.pi.eval \
    --task LemonHarvesting-Am-FAHexa-Abs-PID-Direct-v0 \
    --prompt "pick the yellow lemon and place it in the bin" \
    --ee-only --flight-aware --battery "${EXTRA_ARGS[@]}" \
    --evaluation-protocol energy_budget \
    --battery-capacity-wh "$CAPACITY_WH" --battery-initial-soc "$INITIAL_SOC" \
    --delivery-confirm-s "$DELIVERY_CONFIRM_S" \
    --release-force-threshold-n "$RELEASE_FORCE_THRESHOLD_N" \
    --host "$SERVER_HOST" --port "$SERVER_PORT" \
    --expected-checkpoint "$EXPECTED_CHECKPOINT" \
    --num-envs 1 --num-rollouts "$NUM_ROLLOUTS" --seed "$SEED" \
    --policy-target-hz 20 --n-action-steps 25 \
    --tracking-stride "$TRACKING_STRIDE" \
    --save-video --video-camera-names ee_camera scene_camera \
    --headless --device cuda:0 --enable_cameras \
    --output-dir "$OUTPUT_DIR"
EVAL_STATUS=$?
set -e
printf '%s\n' "$EVAL_STATUS" > "$OUTPUT_DIR/launcher_exit_code.txt"
printf 'EVAL_EXIT_CODE=%s\nRESULT_DIR=%s\n' "$EVAL_STATUS" "$OUTPUT_DIR"
if [[ -f "$OUTPUT_DIR/eval_summary.json" ]]; then
    set +e
    python scripts/flight_aware/summarize_energy_eval.py "$OUTPUT_DIR"
    REPORT_STATUS=$?
    set -e
    if [[ "$EVAL_STATUS" -eq 0 && "$REPORT_STATUS" -ne 0 ]]; then
        exit "$REPORT_STATUS"
    fi
elif [[ "$EVAL_STATUS" -eq 0 ]]; then
    printf '%s\n' '[ERROR] Evaluation exited without eval_summary.json.' >&2
    exit 3
fi
exit "$EVAL_STATUS"
