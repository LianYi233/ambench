#!/usr/bin/env bash
set -e -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID JAX_PLATFORMS=cpu MPLBACKEND=Agg
STAGE="${1:-response}"
ROOT="${2:-$HOME/AMBench/outputs/intrinsic_coupling/active-grasp-agent-v1}"
MODE="${3:-run}"
V4_ROOT="${V4_ROOT:-$HOME/AMBench/outputs/intrinsic_coupling/grip-center-feedback-v4}"
V3_PLAN="${V3_PLAN:-$HOME/AMBench/outputs/intrinsic_coupling/flight-grasp-error-v3/confirm/plan.json}"
case "$STAGE" in response|pilot) ;; *) echo "Usage: $0 [response|pilot] [root] [plan|run|analyze]" >&2; exit 2;; esac
case "$MODE" in plan|run|analyze) ;; *) exit 2;; esac
mkdir -p "$ROOT/$STAGE/logs"
ROOT="$(cd "$ROOT" && pwd)"
OUT="$ROOT/$STAGE"
if [ "$MODE" = analyze ]; then
    python -u "$HERE/agent_analyze.py" --plan "$OUT/plan.json"
    exit
fi
EXTRA=()
if [ "$STAGE" = pilot ]; then EXTRA+=(--response-model "$ROOT/response/response_model.json"); fi
python -u "$HERE/agent_plan.py" --stage "$STAGE" --out "$OUT" --v3-plan "$V3_PLAN" \
    --calibration "$V4_ROOT/calibrate/contact_calibration.json" "${EXTRA[@]}"
if [ "$MODE" = plan ]; then exit; fi
GROUPS_LIST="$(python -c 'import json,sys; print(" ".join(sorted({c["group"] for c in json.load(open(sys.argv[1]))["cases"]})))' "$OUT/plan.json")"
if [ -n "${GRIP_GROUP:-}" ]; then
    case " $GROUPS_LIST " in *" $GRIP_GROUP "*) GROUPS_LIST="$GRIP_GROUP";; *) echo "Unknown group" >&2; exit 2;; esac
fi
for GROUP in $GROUPS_LIST; do
    echo "[GROUP] $GROUP"
    rm -f "$OUT/logs/$GROUP-complete.json" "$OUT/logs/$GROUP-failure.txt"
    python -u "$HERE/agent_run.py" --plan "$OUT/plan.json" --group "$GROUP" \
      --headless --device cuda:0 \
      --kit_args "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/renderer/activeGpu=0" \
      2>&1 | tee -a "$OUT/logs/$GROUP.log"
    python -u "$HERE/agent_plan.py" --out "$OUT" --verify-group "$GROUP"
done
if [ -n "${GRIP_GROUP:-}" ]; then echo "[SINGLE GROUP DONE]"; exit 0; fi
python -u "$HERE/agent_analyze.py" --plan "$OUT/plan.json" | tee "$OUT/logs/analysis.log"
