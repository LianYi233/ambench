#!/usr/bin/env bash
# Run on 4090 with the existing AM-Bench IsaacLab environment.
set -e -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."
export CUDA_VISIBLE_DEVICES=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export JAX_PLATFORMS=cpu
export MPLBACKEND=Agg
MODE="${1:-smoke}"
case "$MODE" in
  plan|smoke|run|analyze) ;;
  *) echo "Usage: $0 [plan|smoke|run|analyze] [output_dir]" >&2; exit 2 ;;
esac
if [ "$MODE" = smoke ]; then
  OUT="${2:-$HOME/AMBench/outputs/intrinsic_coupling/smoke-v1}"
  NM=1; NG=1
else
  OUT="${2:-$HOME/AMBench/outputs/intrinsic_coupling/formal-v1}"
  NM=5; NG=10
fi
mkdir -p "$OUT/logs"
OUT="$(cd "$OUT" && pwd)"
if [ "$MODE" = analyze ]; then
  python -u "$HERE/analyze.py" --plan "$OUT/plan.json"
  exit
fi
python -u "$HERE/plan.py" --out "$OUT" --n-motion "$NM" --n-grasp "$NG"
if [ "$MODE" = plan ]; then exit; fi
# One simulator process per base topology/distance, so no live topology mutation.
for GROUP in motion near-fixed near-floating mid-fixed mid-floating far-fixed far-floating; do
  echo "[GROUP] $GROUP"
  python -u "$HERE/run.py" --plan "$OUT/plan.json" --group "$GROUP" \
    --headless --device cuda:0 \
    --kit_args "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/renderer/activeGpu=0" \
    2>&1 | tee -a "$OUT/logs/$GROUP.log"
done
python -u "$HERE/analyze.py" --plan "$OUT/plan.json" | tee "$OUT/logs/analysis.log"
