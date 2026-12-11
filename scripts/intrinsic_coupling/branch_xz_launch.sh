#!/usr/bin/env bash
# Separate X-Z response scan: validated branch geometry, fresh process per trial.
set -e -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."
export PYTHONPATH="$PWD/source/ambench:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID JAX_PLATFORMS=cpu MPLBACKEND=Agg
STAGE="${1:-response}"
ROOT="${2:-$HOME/AMBench/outputs/intrinsic_coupling/branch-xz-v1}"
MODE="${3:-run}"
SMOKE_PLAN="${SMOKE_PLAN:-$HOME/AMBench/outputs/intrinsic_coupling/branch-harvesting-v1/smoke/plan.json}"
case "$STAGE" in response) ;; *) echo "Only response available until 2D response validation" >&2; exit 2;; esac
case "$MODE" in plan|run|analyze) ;; *) echo "Usage: $0 response [root] [plan|run|analyze]" >&2; exit 2;; esac
mkdir -p "$ROOT/$STAGE/logs"
ROOT="$(cd "$ROOT" && pwd)";OUT="$ROOT/$STAGE"
if [ "$MODE" = analyze ]; then
    python -u "$HERE/branch_xz_analyze.py" --plan "$OUT/plan.json"; exit
fi
python -u "$HERE/branch_xz_plan.py" --out "$OUT" --smoke-plan "$SMOKE_PLAN"
if [ "$MODE" = plan ]; then exit; fi
python -c 'import imageio.v2,imageio_ffmpeg,PIL; print("[FFMPEG]",imageio_ffmpeg.get_ffmpeg_exe())'
CASES="$(python -c 'import json,sys; print(" ".join(c["id"] for c in json.load(open(sys.argv[1]))["cases"]))' "$OUT/plan.json")"
if [ -n "${BRANCH_CASE:-}" ]; then
  case " $CASES " in *" $BRANCH_CASE "*) CASES="$BRANCH_CASE";; *) echo "Unknown BRANCH_CASE" >&2; exit 2;; esac
fi
TOTAL="$(wc -w <<< "$CASES")";i=0
for CASE in $CASES; do
    i=$((i+1))
    echo "[XZ CASE $i/$TOTAL] $CASE"
    if [ -f "$OUT/trials/$CASE/summary.json" ]; then
        python -u "$HERE/branch_xz_plan.py" --out "$OUT" --verify-case "$CASE"
        echo "[SKIP COMPLETE] $CASE"; continue
    fi
    python -u "$HERE/branch_xz_run.py" --plan "$OUT/plan.json" --case "$CASE" --headless --device cuda:0 \
      --kit_args "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/renderer/activeGpu=0" \
      2>&1 | tee -a "$OUT/logs/$CASE.log"
    python -u "$HERE/branch_xz_plan.py" --out "$OUT" --verify-case "$CASE"
done
if [ -n "${BRANCH_CASE:-}" ]; then echo "[SINGLE CASE DONE] $BRANCH_CASE"; exit 0; fi
python -u "$HERE/branch_xz_analyze.py" --plan "$OUT/plan.json" | tee "$OUT/logs/analysis.log"
