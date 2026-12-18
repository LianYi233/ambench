#!/usr/bin/env bash
# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
# Run from the A100 checkout. Also accepts the script over SSH with bash -s.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 || $1 != /* || $2 != /* ]]; then
    echo "Usage: bash scripts/flight_aware/wait_wholebody.sh DATA_ROOT CHECKPOINT_ROOT [0,1,2,3]" >&2
    exit 2
fi
pool=${3:-0,1,2,3}
[[ $pool =~ ^[0-9]+(,[0-9]+)+$ ]] || { echo 'Specify at least two GPU indices.' >&2; exit 2; }
[[ -x ext/openpi/.venv/bin/python && -f scripts/flight_aware/run.py ]] || {
    echo "Run in the AM-Bench repository with the OpenPI virtual environment installed." >&2
    exit 1
}
for tool in tmux nvidia-smi flock timeout pgrep; do command -v "$tool" >/dev/null; done
if tmux has-session -t '=wb116_wait' 2>/dev/null; then
    echo 'wb116_wait already exists. Use tmux attach -t wb116_wait.' >&2
    exit 1
fi
# Validate the requested indices before detaching. Never silently switch to other cards.
ids=$(nvidia-smi -i "$pool" --query-gpu=index --format=csv,noheader,nounits)
[[ $(sort -u <<<"$ids" | wc -l) -ge 2 ]] || { echo 'Need two distinct GPUs.' >&2; exit 2; }

# Nothing below requires an interactive connection to the submitter.
wb_idle_pair() {
    local cards processes id uuid free util
    cards=$(timeout 10 nvidia-smi -i "$pool" --query-gpu=index,uuid,memory.free,utilization.gpu \
        --format=csv,noheader,nounits) || return 1
    processes=$(timeout 10 nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || return 1
    labels=()
    visible=()
    while IFS=, read -r id uuid free util; do
        [[ $id =~ ^[0-9]+$ && ,$pool, == *",$id,"* && $uuid == GPU-* ]] || continue
        [[ $free =~ ^[0-9]+$ && $util =~ ^[0-9]+$ ]] || continue
        (( free >= 71680 && util <= 5 )) || continue
        [[ $processes != *"$uuid"* && $uuid != "${visible[0]:-}" ]] || continue
        labels+=("$id")
        visible+=("$uuid")
        if (( ${#visible[@]} == 2 )); then return 0; fi
    done <<<"${cards// /}"
    return 1
}

wb_worker() {
    set -euo pipefail
    local data=$1 root=$2 pool=$3 logdir=$4
    exec > >(tee -a "$logdir/train.log") 2>&1
    trap 'echo TRAIN_EXIT_CODE=$?' EXIT
    exec 9>logs/flight_aware/wb116_wait.lock
    flock -n 9 || { echo 'Another WholeBody waiter holds the lock.'; exit 1; }
    export PATH="$PWD/ext/openpi/.venv/bin:$PATH"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu
    export WANDB_MODE=offline PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
    local ds=am_bench/lemon_wholebody116 exp=wholebody116-2gpu-fullft-10000-seed0
    local out="$root/auto2gpu/${logdir##*/}"
    local -a args=(--variant wholebody --dataset-id "$ds" --exp-name "$exp"
        --data-root "$data" --assets-base-dir "$root/assets" --checkpoint-base-dir "$out"
        --steps 10000 --batch-size 8 --seed 0)
    echo "CHECKPOINT_ROOT=$out"
    echo "$out" > "$logdir/checkpoint_root.txt"
    echo '[CHECK] Verifying the 116 converted episodes and existing normalization on CPU.'
    python scripts/flight_aware/prepare_wholebody.py --verify-only --output "$data/$ds"
    python scripts/flight_aware/run.py check "${args[@]}"
    echo "[WAIT] candidates=$pool, free>=71680 MiB, utilization<=5%, no compute PID, polling every 5 s"
    local -a labels visible
    local first polls=0
    while :; do
        if pgrep -u "$(id -u)" -f "[r]un.py train .*--exp-name $exp( |$)" >/dev/null; then
            echo '[STOP] Another training process is already running this experiment.'
            exit 1
        fi
        if wb_idle_pair; then
            first="${visible[*]}"
            if wb_idle_pair && [[ ${visible[*]} == "$first" ]]; then break; fi
        fi
        if (( polls++ % 12 == 0 )); then echo "[WAIT] $(date -Is) still waiting for two idle GPUs"; fi
        sleep 5
    done
    # Physical IDs are for the log. Bind CUDA by UUID even on hosts with a different enumeration order.
    export CUDA_VISIBLE_DEVICES="${visible[0]},${visible[1]}"
    echo "[START] $(date -Is) physical GPUs=${labels[0]},${labels[1]} CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
        --log-dir "$logdir/ranks" --tee 3 scripts/flight_aware/run.py train "${args[@]}" --expected-world-size 2
}

mkdir -p logs/flight_aware
logdir=$(mktemp -d "$PWD/logs/flight_aware/wb116-auto-XXXXXXXX")
touch "$logdir/train.log"
tmux new-session -d -s wb116_wait -c "$PWD" bash -c \
    "$(declare -f wb_idle_pair wb_worker)"$'\n''wb_worker "$@"' wb116_wait "$1" "$2" "$pool" "$logdir"
echo "$logdir/train.log" > logs/flight_aware/latest_wb116_wait.txt
echo "SUBMITTED=wb116_wait LOG=$logdir/train.log"
