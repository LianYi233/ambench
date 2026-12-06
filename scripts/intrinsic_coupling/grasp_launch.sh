#!/usr/bin/env bash
# Existing IsaacLab env; GPU0 only; separate results from v1.
set -e -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID JAX_PLATFORMS=cpu MPLBACKEND=Agg
STAGE="${1:-smoke}"
ROOT="${2:-$HOME/AMBench/outputs/intrinsic_coupling/graspability-v2}"
case "$STAGE" in
  smoke) N=1 ;;
  pilot) N=2 ;;
  confirm) N=10 ;;
  *) echo "Usage: $0 [smoke|pilot|confirm] [root] [plan|run|analyze]" >&2; exit 2 ;;
esac
MODE="${3:-run}"
case "$MODE" in plan|run|analyze) ;; *) exit 2 ;; esac
mkdir -p "$ROOT/$STAGE/logs"
ROOT="$(cd "$ROOT" && pwd)"
OUT="$ROOT/$STAGE"
if [ "$MODE" = analyze ]; then
  python -u "$HERE/grasp_analyze.py" --plan "$OUT/plan.json"
  exit
fi
EXTRA=()
if [ "$STAGE" = confirm ]; then EXTRA+=(--pilot-plan "$ROOT/pilot/plan.json"); fi
python -u "$HERE/grasp_plan.py" --stage "$STAGE" --out "$OUT" --n "$N" "${EXTRA[@]}"
if [ "$MODE" = plan ]; then exit; fi
# The v1 runner requires same initial topology/position/q0 within each group.
GROUPS_LIST="$(python -c 'import json,sys; print(" ".join(sorted({c["group"] for c in json.load(open(sys.argv[1]))["cases"]})))' "$OUT/plan.json")"
for GROUP in $GROUPS_LIST; do
  echo "[GROUP] $GROUP"
  python -u "$HERE/run.py" --plan "$OUT/plan.json" --group "$GROUP" \
    --headless --device cuda:0 \
    --kit_args "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/renderer/activeGpu=0" \
    2>&1 | tee -a "$OUT/logs/$GROUP.log"
done
python -u "$HERE/grasp_analyze.py" --plan "$OUT/plan.json" | tee "$OUT/logs/analysis.log"
