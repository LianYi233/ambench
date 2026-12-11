#!/usr/bin/env bash
# One GPU0 Isaac process per physical scene. All planning and fitting are CPU only.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$HOME/AMBench/outputs/intrinsic_coupling"
STAGE="${1:-smoke}"
MODE="${2:-run}"
ROOT="${3:-$BASE/branch-cbag2d-v1}"
SOURCE="${4:-$BASE/branch-xz-v1/response}"
case "$STAGE" in smoke|boundary|eval) ;; *) echo "Expected smoke, boundary or eval" >&2; exit 2;; esac
case "$MODE" in fit|plan|run|analyze|pack) ;; *)
    echo "Usage: bash $0 [smoke|boundary|eval] [fit|plan|run|analyze|pack] [output_root] [v1_dir_or_csv]" >&2
    exit 2;;
esac
mkdir -p "$ROOT/$STAGE/logs"
ROOT="$(cd "$ROOT" && pwd)"
OUT="$ROOT/$STAGE"
PLAN="$OUT/plan.json"
export PYTHONPATH="$HERE/../../source/ambench:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID JAX_PLATFORMS=cpu MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Block concurrent publishers to the same experiment tree.
exec 9>"$ROOT/.cbag2d.lock"
flock -n 9 || { echo "Another CBAG-2D process is using $ROOT" >&2; exit 1; }
analyze() {
    python -u "$HERE/cbag2d_analyze.py" --plan "$PLAN" | tee "$OUT/logs/analysis.log"
}
if [[ "$MODE" == analyze || "$MODE" == pack ]]; then
    analyze
    if [[ "$MODE" == pack ]]; then
        tar -C "$ROOT" --exclude="$STAGE/videos" -czf "$ROOT/cbag2d_$STAGE.tar.gz.tmp" fit "$STAGE"
        mv "$ROOT/cbag2d_$STAGE.tar.gz.tmp" "$ROOT/cbag2d_$STAGE.tar.gz"
        echo "[CBAG ARCHIVE] $ROOT/cbag2d_$STAGE.tar.gz"
    fi
    exit 0
fi
if [[ "$MODE" == fit || ! -f "$ROOT/fit/model.json" || ! -f "$ROOT/fit/offline_summary.json" || ! -f "$ROOT/fit/offline_actions.csv" || $# -ge 4 ]]; then
    python -u "$HERE/cbag2d_policy.py" --source "$SOURCE" --out "$ROOT/fit"
fi
if [[ "$MODE" == fit ]]; then exit 0; fi
planner=(python -u "$HERE/cbag2d_plan.py" --out "$OUT" --stage "$STAGE" --model "$ROOT/fit/model.json")
"${planner[@]}"
if [[ "$MODE" == plan ]]; then exit 0; fi
CASES="$(python -c 'import json,sys; print(" ".join(c["id"] for c in json.load(open(sys.argv[1]))["cases"]))' "$PLAN")"
if [[ -n "${BRANCH_CASE:-}" ]]; then
    case " $CASES " in *" $BRANCH_CASE "*) CASES="$BRANCH_CASE";; *) echo "Unknown BRANCH_CASE" >&2; exit 2;; esac
fi
cd "$HERE/../.."
read -r -a episodes <<< "$CASES"
ready=0
i=0
for trial in "${episodes[@]}"; do
    i=$((i+1))
    echo "[CBAG $STAGE $i/${#episodes[@]}] $trial"
    if [[ -f "$OUT/trials/$trial/summary.json" ]]; then
        "${planner[@]}" --verify-case "$trial"
        echo "[SKIP COMPLETE] $trial"
        continue
    fi
    if [[ "$ready" == 0 ]]; then
        python -c 'import imageio.v2, imageio_ffmpeg, PIL; print("[FFMPEG]", imageio_ffmpeg.get_ffmpeg_exe())'
        nvidia-smi -i 0
        df -h "$OUT"
        ready=1
    fi
    python -u "$HERE/cbag2d_run.py" --plan "$PLAN" --case "$trial" --headless --device cuda:0 \
      --kit_args "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/renderer/activeGpu=0" \
      2>&1 | tee -a "$OUT/logs/$trial.log"
    "${planner[@]}" --verify-case "$trial"
done
if [[ -z "${BRANCH_CASE:-}" ]]; then analyze; fi
