#!/usr/bin/env bash
# E2 boundary validation: keep the calibrated v4 runner and source hashes unchanged.
set -e -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID JAX_PLATFORMS=cpu MPLBACKEND=Agg
ROOT="${1:-$HOME/AMBench/outputs/intrinsic_coupling/grip-center-feedback-v4}"
MODE="${2:-run}"
V3_PLAN="${V3_PLAN:-$HOME/AMBench/outputs/intrinsic_coupling/flight-grasp-error-v3/confirm/plan.json}"
CALIBRATION="${CALIBRATION:-$ROOT/calibrate/contact_calibration.json}"
case "$MODE" in plan|run|analyze) ;; *) echo "Usage: $0 [v4_root] [plan|run|analyze]" >&2; exit 2;; esac
mkdir -p "$ROOT/boundary/logs"
ROOT="$(cd "$ROOT" && pwd)"
OUT="$ROOT/boundary"
if [ "$MODE" = analyze ]; then
  python -u "$HERE/grip_boundary_analyze.py" --plan "$OUT/plan.json"
  exit
fi
python -u "$HERE/grip_boundary_plan.py" --out "$OUT" --v3-plan "$V3_PLAN" --calibration "$CALIBRATION"
if [ "$MODE" = plan ]; then exit; fi
GROUPS_LIST="$(python -c 'import json,sys; print(" ".join(sorted({c["group"] for c in json.load(open(sys.argv[1]))["cases"]})))' "$OUT/plan.json")"
if [ -n "${GRIP_GROUP:-}" ]; then
  case " $GROUPS_LIST " in *" $GRIP_GROUP "*) GROUPS_LIST="$GRIP_GROUP";; *)
    echo "Unknown GRIP_GROUP=$GRIP_GROUP" >&2; exit 2;; esac
fi
for GROUP in $GROUPS_LIST; do
  echo "[GROUP] $GROUP"
  rm -f "$OUT/logs/$GROUP-complete.json" "$OUT/logs/$GROUP-failure.txt"
  python -u "$HERE/grip_run.py" --plan "$OUT/plan.json" --group "$GROUP" \
    --headless --device cuda:0 \
    --kit_args "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/renderer/activeGpu=0" \
    2>&1 | tee -a "$OUT/logs/$GROUP.log"
  python -u "$HERE/grip_boundary_plan.py" --out "$OUT" --verify-group "$GROUP"
done
if [ -n "${GRIP_GROUP:-}" ]; then
  echo "[SINGLE GROUP DONE] $GRIP_GROUP; run without GRIP_GROUP to finish"
  exit 0
fi
python -u "$HERE/grip_boundary_analyze.py" --plan "$OUT/plan.json" | tee "$OUT/logs/analysis.log"
