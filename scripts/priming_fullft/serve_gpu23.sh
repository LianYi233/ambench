#!/usr/bin/env bash
# A100: serve the FINAL action-first Full-FT checkpoint using stock OpenPI.
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VARIANT="${1:-priming}"
case "$VARIANT" in
  priming) GPU=3; PORT=8008 ;;
  matched) GPU=2; PORT=8009 ;;
  *) echo "Usage: $0 [priming|matched]" >&2; exit 2 ;;
esac
CKPT="/data1/wyn/chkpt/AMBench/priming_fullft/${VARIANT}-force-fullft-10000-seed0/10000"
test -s "$CKPT/model.safetensors"
test -s "$CKPT/action_first.json"
cd "$ROOT/ext/openpi"
source .venv/bin/activate
export OPENPI_DATA_HOME=/data/models/openpi
export HF_HOME=/data/wyn/cache/huggingface
export HF_LEROBOT_HOME=/data/datasets/AMBench/lemon
export JAX_PLATFORMS=cpu
export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU"
mkdir -p "$ROOT/logs"
echo "[SERVE] $VARIANT: physical GPU $GPU, port $PORT, checkpoint $CKPT"
python -u "$ROOT/scripts/priming_fullft/run.py" serve \
  --variant "$VARIANT" --checkpoint "$CKPT" --port "$PORT" --serve-seed 2000 \
  2>&1 | tee "$ROOT/logs/serve-fullft-${VARIANT}-10000-$(date +%Y%m%d-%H%M%S).log"
