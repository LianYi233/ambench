#!/usr/bin/env bash
# Preserve prior v3 sources, GPU0 only.
set -e -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID JAX_PLATFORMS=cpu MPLBACKEND=Agg
STAGE="${1:-smoke}"
ROOT="${2:-$HOME/AMBench/outputs/intrinsic_coupling/grip-center-feedback-v4}"
MODE="${3:-run}"
V3_PLAN="${V3_PLAN:-$HOME/AMBench/outputs/intrinsic_coupling/flight-grasp-error-v3/confirm/plan.json}"
case "$STAGE" in smoke|calibrate|formal) ;; *) echo "Usage: $0 [smoke|calibrate|formal] [root] [plan|run|analyze]" >&2; exit 2;; esac
case "$MODE" in plan|run|analyze) ;; *) exit 2;; esac
mkdir -p "$ROOT/$STAGE/logs"
ROOT="$(cd "$ROOT" && pwd)"
OUT="$ROOT/$STAGE"
if [ "$MODE" = analyze ]; then
  python -u "$HERE/grip_analyze.py" --plan "$OUT/plan.json"; exit
fi
EXTRA=()
if [ "$STAGE" = formal ]; then EXTRA+=(--calibration "$ROOT/calibrate/contact_calibration.json"); fi
python -u "$HERE/grip_plan.py" --stage "$STAGE" --out "$OUT" --v3-plan "$V3_PLAN" "${EXTRA[@]}"
if [ "$MODE" = plan ]; then exit; fi
GROUPS_LIST="$(python -c 'import json,sys; print(" ".join(sorted({c["group"] for c in json.load(open(sys.argv[1]))["cases"]})))' "$OUT/plan.json")"
for GROUP in $GROUPS_LIST; do
  echo "[GROUP] $GROUP"
  python -u "$HERE/grip_run.py" --plan "$OUT/plan.json" --group "$GROUP" \
    --headless --device cuda:0 \
    --kit_args "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/renderer/activeGpu=0" \
    2>&1 | tee -a "$OUT/logs/$GROUP.log"
done
python -u "$HERE/grip_analyze.py" --plan "$OUT/plan.json" | tee "$OUT/logs/analysis.log"
