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
  # AppLauncher/Kit can return zero on a failed Python simulation. Never
  # launch analysis until all planned group outputs have been verified.
  python -u - "$OUT/plan.json" "$GROUP" <<'PY'
import hashlib,json,sys
from pathlib import Path
path=Path(sys.argv[1]);group=sys.argv[2];root=path.parent
plan=json.loads(path.read_text())
sha=hashlib.sha256(path.read_bytes()).hexdigest()
cases=[c for c in plan["cases"] if c["group"]==group]
marker=root/"logs"/(group+"-complete.json")
failure=root/"logs"/(group+"-failure.txt")
if failure.exists():
    print(f"[GROUP FAILED] {group}\n{failure.read_text()}",file=sys.stderr)
    sys.exit(1)
missing=[]
for c in cases:
    folder=root/"trials"/c["id"]
    f=folder/"summary.json"
    if not f.is_file():
        missing.append(c["id"]);continue
    r=json.loads(f.read_text())
    if (r.get("id")!=c["id"] or r.get("plan_sha256")!=sha
        or r.get("status") not in ("VALID","INVALID_INIT")
        or (r["status"]=="VALID" and not (folder/"trajectory.csv").is_file())):
        missing.append(c["id"])
ok=marker.is_file()
if ok:
    m=json.loads(marker.read_text())
    ok=(m.get("group")==group and m.get("plan_sha256")==sha and m.get("case_count")==len(cases))
if missing or not ok:
    print(f"[GROUP INCOMPLETE] {group}; missing/invalid={missing}; completion_marker={ok}",file=sys.stderr)
    print(f"Inspect {root/'logs'/(group+'.log')}",file=sys.stderr)
    sys.exit(1)
print("[GROUP VERIFIED]",group,len(cases))
PY
done
if [ -n "${GRIP_GROUP:-}" ]; then
  echo "[SINGLE GROUP DONE] $GRIP_GROUP; run without GRIP_GROUP to finish all groups"
  exit 0
fi
python -u "$HERE/grip_analyze.py" --plan "$OUT/plan.json" | tee "$OUT/logs/analysis.log"
