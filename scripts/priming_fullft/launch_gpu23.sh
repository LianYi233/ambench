#!/usr/bin/env bash
# A100: safe two-GPU launcher, with automatic boundary recovery.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT/ext/openpi"
source .venv/bin/activate
export OPENPI_DATA_HOME=/data/models/openpi
export HF_HOME=/data/wyn/cache/huggingface
export HF_LEROBOT_HOME=/data/datasets/AMBench/lemon
export JAX_PLATFORMS=cpu
export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1
export PYTHONHASHSEED=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2,3
mkdir -p "$ROOT/logs"
test -s "$HF_LEROBOT_HOME/am_bench/lemon_compliant80/meta/info.json"
test -s /data/models/openpi/pi05_base_pytorch/model.safetensors
MODE="${1:-train}"
case "$MODE" in smoke|train) ;; *) echo "Usage: $0 [smoke|train] [priming|matched ...]" >&2; exit 2;; esac
shift || true
if [ "$#" -eq 0 ]; then set -- priming matched; fi
# This is a configurable preflight heuristic, not a reservation or an
# estimate of exact model memory usage. Validate real usage with smoke.
MIN_FREE_GIB="${MIN_FREE_GIB:-55}"
if ! [[ "$MIN_FREE_GIB" =~ ^[1-9][0-9]*$ ]]; then
  echo "[STOP] MIN_FREE_GIB must be a positive integer (GiB)." >&2
  exit 2
fi
for VARIANT in "$@"; do
  case "$VARIANT" in priming|matched) ;; *) echo "Unknown variant: $VARIANT" >&2; exit 2;; esac
  # Never kill another user's job; use the measured smoke-test peak
  # when choosing a different minimum free-memory threshold.
  nvidia-smi -i 2,3 --query-gpu=index,memory.total,memory.free --format=csv
  if ! nvidia-smi -i 2,3 --query-gpu=memory.free --format=csv,noheader,nounits |
      awk -v min_gib="$MIN_FREE_GIB" 'NF {n++; if ($1 !~ /^[0-9]+$/ || $1 < min_gib*1024) bad=1} END {exit (n!=2 || bad)}'; then
    echo "[STOP] GPU2/3 need at least ${MIN_FREE_GIB} GiB free each. This is a configurable startup check, not an OOM." >&2
    exit 1
  fi
  echo "[PREFLIGHT OK] GPU2/3 each have >= ${MIN_FREE_GIB} GiB free; validate actual peaks with smoke."
  LOG="$ROOT/logs/fullft-${VARIANT}-force-10k-${MODE}-gpu23-$(date +%Y%m%d-%H%M%S).log"
  echo "[START] $VARIANT $MODE; physical GPUs 2,3; global batch=8; local batch=4"
  torchrun --standalone --nproc_per_node=2 "$ROOT/scripts/priming_fullft/run.py" "$MODE" \
    --variant "$VARIANT" --resume auto 2>&1 | tee "$LOG"
  echo "[COMPLETE] $VARIANT $MODE"
done
