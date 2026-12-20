#!/usr/bin/env bash
# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
# Separate dataset, stats, checkpoint and evaluation outputs for 25D -> 12D control.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
WB_DIR=scripts/flight_aware
WB_ID=am_bench/lemon_wholebody116
WB_DATA="datasets/openpi/$WB_ID"
WB_EXP=wholebody116-2gpu-fullft-10000-seed0
WB_CONFIG=pi05_am_bench_lemon_wholebody
WB_SCRIPT="$WB_DIR/wholebody.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID JAX_PLATFORMS=cpu

wb_usage() {
    cat <<'EOF'
4090 (Isaac Lab Python)
  bash scripts/flight_aware/wholebody.sh pilot
  bash scripts/flight_aware/wholebody.sh prepare
  bash scripts/flight_aware/wholebody.sh launch USER@HOST DATA_ROOT CHECKPOINT_ROOT [REMOTE_REPO]
  bash scripts/flight_aware/wholebody.sh eval N CHECKPOINT_ROOT
  bash scripts/flight_aware/wholebody.sh compare-b CHECKPOINT_ROOT [USER@HOST]
  bash scripts/flight_aware/wholebody.sh replay-b CAPTURE_DIR
  bash scripts/flight_aware/wholebody.sh compare-c CHECKPOINT_ROOT [USER@HOST]
  bash scripts/flight_aware/wholebody.sh compare-d {5|30} CHECKPOINT_ROOT [USER@HOST]
A100 (OpenPI Python)
  bash scripts/flight_aware/wholebody.sh train DATA_ROOT CHECKPOINT_ROOT [--resume]
  bash scripts/flight_aware/wholebody.sh serve CHECKPOINT_ROOT
  bash scripts/flight_aware/wholebody.sh serve-c CHECKPOINT_ROOT [GPU_ID]
EOF
}

wb_prepare() {
    export CUDA_VISIBLE_DEVICES=0
    if [[ -e "$WB_DATA" ]]; then
        python "$WB_DIR/prepare_wholebody.py" --verify-only
        return
    fi
    if [[ ! -e datasets/openpi/am_bench/lemon_flight116 ]]; then
        python -u "$WB_DIR/prepare_joint_data.py"
    fi
    nvidia-smi -i 0 --query-gpu=name,memory.used,memory.total --format=csv
    mkdir -p logs/flight_aware
    local log
    log=$(mktemp logs/flight_aware/wholebody-prep-XXXXXXXX.log)
    printf 'PREPARATION_LOG=%s\n' "$log"
    python -u "$WB_DIR/prepare_wholebody.py" "$@" 2>&1 | tee "$log"
    if [[ "${1:-}" == --pilot ]]; then
        grep -q '^PILOT_OK=2' "$log" || { echo 'IK pilot did not complete.' >&2; exit 1; }
    else
        python "$WB_DIR/prepare_wholebody.py" --verify-only
    fi
}

case "${1:-help}" in
    pilot) wb_prepare --pilot ;;
    prepare) wb_prepare ;;
    train)
        [[ $# -eq 3 || ( $# -eq 4 && "$4" == "--resume" ) ]] || { wb_usage; exit 2; }
        python "$WB_DIR/prepare_wholebody.py" --verify-only --output "$2/$WB_ID"
        export WANDB_MODE=offline
        exec bash "$WB_DIR/train_joint_2gpu.sh" \
            --variant wholebody --dataset-id "$WB_ID" --exp-name "$WB_EXP" \
            --data-root "$2" --assets-base-dir "$3/assets" --checkpoint-base-dir "$3" "${@:4}"
        ;;
    serve|serve-c)
        [[ $# -eq 2 || ( $1 == serve-c && $# -eq 3 && $3 =~ ^[0-9]+$ ) ]] || { wb_usage; exit 2; }
        port=8005
        options=()
        if [[ $1 == serve-c ]]; then
            port=8006
            options+=(--paired-noise)
        fi
        export CUDA_VISIBLE_DEVICES="${3:-2}"
        exec python -u "$WB_DIR/run.py" serve --variant wholebody --dataset-id "$WB_ID" \
            --exp-name "$WB_EXP" --checkpoint "$2/$WB_CONFIG/$WB_EXP/10000" \
            --port "$port" --device cuda:0 --serve-seed 2000 "${options[@]}"
        ;;
    eval)
        [[ $# -eq 3 ]] || { wb_usage; exit 2; }
        exec bash "$WB_DIR/reevaluate_energy.sh" "$2" "$3/$WB_CONFIG/$WB_EXP/10000" --wholebody
        ;;
    compare-b)
        [[ $# -eq 2 || $# -eq 3 ]] || { wb_usage; exit 2; }
        exec bash "$WB_DIR/wb_b.sh" run "${2%/}/$WB_CONFIG/$WB_EXP/10000" "${@:3}"
        ;;
    replay-b)
        [[ $# -eq 2 ]] || { wb_usage; exit 2; }
        exec bash "$WB_DIR/wb_b.sh" replay "$2"
        ;;
    compare-c)
        [[ $# -eq 2 || $# -eq 3 ]] || { wb_usage; exit 2; }
        exec bash "$WB_DIR/wb_c.sh" "${2%/}/$WB_CONFIG/$WB_EXP/10000" "${@:3}"
        ;;
    compare-d)
        [[ ( $# -eq 3 || $# -eq 4 ) && ( $2 == 5 || $2 == 30 ) && $3 == /* ]] || { wb_usage; exit 2; }
        exec bash "$WB_DIR/wb_c.sh" --full-d "$2" "${3%/}/$WB_CONFIG/$WB_EXP/10000" "${@:4}"
        ;;
    launch)
        # Build from the verified 116 on the workstation. Send the commit as a
        # bundle so the server does not depend on a working GitHub HTTPS link.
        [[ $# -eq 4 || $# -eq 5 ]] || { wb_usage; exit 2; }
        remote=$2
        data_root=$3
        ckpt_root=$4
        remote_repo=${5:-ambench}
        [[ "$remote" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$ ]] || { echo "Invalid SSH destination"; exit 2; }
        for path in "$data_root" "$ckpt_root" "$remote_repo"; do
            [[ "$path" =~ ^[a-zA-Z0-9_/][a-zA-Z0-9_./-]*$ && "$path" != *..* ]] || { echo "Invalid path"; exit 2; }
        done
        [[ "$data_root" = /* && "$ckpt_root" = /* ]] || { echo "Use absolute data and checkpoint paths"; exit 2; }
        command -v rsync >/dev/null
        [[ $(git branch --show-current) == flight_state_baseline ]] || { echo 'Expected flight_state_baseline on 4090' >&2; exit 1; }
        head_sha=$(git rev-parse HEAD)
        git diff --quiet HEAD -- scripts/flight_aware source/ambench/ambench/flight_state.py || {
            echo 'Commit or set aside local changes in the training files before syncing.' >&2
            exit 1
        }
        server_sha=$(ssh "$remote" bash -s -- "$remote_repo" "$ckpt_root/$WB_CONFIG/$WB_EXP" <<'CHECK'
set -euo pipefail
cd "$1"
test -x ext/openpi/.venv/bin/python
command -v tmux >/dev/null
command -v rsync >/dev/null
[[ ! -e "$2" ]] || { echo "Existing checkpoint directory: $2" >&2; exit 1; }
if tmux has-session -t '=wb116' 2>/dev/null; then echo 'tmux wb116 already exists' >&2; exit 1; fi
[[ $(git branch --show-current) == flight_state_baseline ]] || { echo 'Expected flight_state_baseline on A100' >&2; exit 1; }
git diff --quiet HEAD -- scripts/flight_aware source/ambench/ambench/flight_state.py || {
    echo 'Uncommitted training changes on A100.' >&2
    exit 1
}
git rev-parse HEAD
CHECK
)
        [[ "$server_sha" =~ ^[a-f0-9]{40}$ ]] && git merge-base --is-ancestor "$server_sha" HEAD || {
            echo 'A100 HEAD is not an ancestor. Sync the two checkouts before launch.' >&2; exit 1;
        }
        wb_prepare
        dest="$data_root/$WB_ID"
        # Publish with a same-filesystem rename after verification. Existing
        # exports are read only and must have the identical manifest.
        manifest_sha=$(sha256sum "$WB_DATA/joint_training_manifest.json" | cut -d' ' -f1)
        staging="$dest.incoming-$manifest_sha"
        if [[ "$server_sha" != "$head_sha" ]]; then
            tmpdir=$(mktemp -d)
            trap 'rm -f "$tmpdir/code.bundle"; rmdir "$tmpdir"' EXIT
            git bundle create "$tmpdir/code.bundle" "$server_sha..HEAD"
            ssh "$remote" "set -eu; cd $remote_repo; test \"\$(git rev-parse HEAD)\" = $server_sha && \
                test \"\$(git branch --show-current)\" = flight_state_baseline && \
                b=\$(mktemp) && trap 'rm -f \"\$b\"' EXIT && cat >\"\$b\" && \
                git fetch --no-recurse-submodules \"\$b\" HEAD && test \"\$(git rev-parse FETCH_HEAD)\" = $head_sha && \
                git merge --ff-only $head_sha" < "$tmpdir/code.bundle"
        fi
        if ! ssh "$remote" "test -e $dest"; then
            ssh "$remote" "mkdir -p $staging"
            rsync -a --partial --checksum --info=progress2 "$WB_DATA/" "$remote:$staging/"
        fi
        ssh "$remote" bash -s -- "$remote_repo" "$head_sha" "$dest" "$staging" "$manifest_sha" "$data_root" "$ckpt_root" <<'START'
set -euo pipefail
cd "$1"
test "$(git rev-parse HEAD)" = "$2"
target="$3"
[[ -e "$target" ]] || target="$4"
test "$(sha256sum "$target/joint_training_manifest.json" | cut -d' ' -f1)" = "$5" || {
    echo "A different dataset exists at $target. Use a separate data root." >&2; exit 1;
}
ext/openpi/.venv/bin/python scripts/flight_aware/prepare_wholebody.py --verify-only --output "$target"
if [[ "$target" == "$4" ]]; then mv -T -n "$4" "$3"; test ! -e "$4"; fi
mkdir -p logs/flight_aware
log=$(mktemp logs/flight_aware/wb116-XXXXXXXX.log)
printf '%s\n' "$log" > logs/flight_aware/latest_wb116.txt
tmux new-session -d -s wb116 -c "$PWD" bash -c \
    "export PATH=\"\$PWD/ext/openpi/.venv/bin:\$PATH\"; set -o pipefail; bash scripts/flight_aware/wholebody.sh train $6 $7 2>&1 | tee -a $log; echo TRAIN_EXIT_CODE=\$? | tee -a $log"
echo "SUBMITTED=wb116 LOG=$PWD/$log"
START
        ;;
    help|--help|-h) wb_usage ;;
    *) wb_usage; exit 2 ;;
esac
