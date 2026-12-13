#!/usr/bin/env bash
# Run the complement of the CBAG-2D boundary scan with the original v1 protocol.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
CORE="$REPO/scripts/intrinsic_coupling"
MODE="${1:-run}"
ROOT="${2:-$REPO/../outputs/intrinsic_coupling/branch-cbag2d-v1}"
REFS="${3:-}"

usage() {
    echo "Usage: bash $0 [run|one|plan|analyze|plot] [original_output_root] [reference_csv_directory]"
}
case "$MODE" in
    run|one|plan|analyze|plot) ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 3 )); then usage >&2; exit 2; fi
if [[ ! -f "$ROOT/boundary/plan.json" ]]; then
    echo "Missing $ROOT/boundary/plan.json. Select the root of the original CBAG-2D experiment." >&2
    exit 2
fi
ROOT="$(cd "$ROOT" && pwd -P)"
if [[ -n "$REFS" ]]; then
    REFS="$(cd "$REFS" && pwd -P)"
    if [[ ! -f "$REFS/calibration196.csv" && ! -f "$REFS/eval60.csv" ]]; then
        echo "Expected calibration196.csv or eval60.csv in $REFS" >&2
        exit 2
    fi
fi
cd "$REPO"
if [[ -f "$REPO/../activate_ambench.sh" ]]; then
    source "$REPO/../activate_ambench.sh"
elif [[ -f "$REPO/../IsaacLab/env_isaaclab/bin/activate" ]]; then
    source "$REPO/../IsaacLab/env_isaaclab/bin/activate"
fi
cd "$REPO"
set -euo pipefail
export PYTHONPATH="$CORE:$REPO/source/ambench:${PYTHONPATH:-}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cpu MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=python
if ! command -v python >/dev/null; then PY=python3; fi
OUT="$ROOT/boundary_fill84"
PLAN="$OUT/plan.json"
RUNNER="$HERE/grid_complete.py"
exec 9>>"$ROOT/.cbag2d.lock"
flock -n 9 || { echo "A CBAG job is already using $ROOT" >&2; exit 1; }
mkdir -p "$OUT/logs"

plot_results() {
    local args=(--out "$OUT/figures" --original "$OUT/baseline/trial_summary.csv")
    if [[ -f "$OUT/trial_summary.csv" ]]; then
        args+=(--extra "$OUT/trial_summary.csv")
    else
        echo "[PLOT] No complete fill yet. Showing the original 112 trials."
    fi
    if [[ -n "$REFS" ]]; then args+=(--references "$REFS"); fi
    "$PY" -u "$HERE/plot_grid.py" "${args[@]}"
    echo "[FIGURES] $OUT/figures"
}

if [[ "$MODE" != plan ]]; then
    "$PY" -u "$RUNNER" baseline --root "$ROOT" | tee "$OUT/logs/baseline.log"
fi
if [[ "$MODE" == plot ]]; then plot_results; exit 0; fi
"$PY" -u "$RUNNER" plan --root "$ROOT" | tee "$OUT/logs/planning.log"
if [[ "$MODE" == plan ]]; then exit 0; fi
if [[ "$MODE" == run || "$MODE" == one ]]; then
    mapfile -t ids < <("$PY" -c 'import json,sys; print(*(x["id"] for x in json.load(open(sys.argv[1]))["cases"]),sep="\n")' "$PLAN")
    [[ ${#ids[@]} -eq 84 ]] || { echo "Bad fill count" >&2; exit 1; }
    ready=0
    i=0
    for id in "${ids[@]}"; do
        i=$((i + 1))
        echo "[FILL $i/84] $id"
        if [[ ! -f "$OUT/trials/$id/summary.json" ]]; then
            if [[ "$ready" == 0 ]]; then
                nvidia-smi -i 0
                df -h "$OUT"
                "$PY" -c 'import imageio.v2, imageio_ffmpeg, PIL; print("[FFMPEG]", imageio_ffmpeg.get_ffmpeg_exe())'
                ready=1
            fi
            "$PY" -u "$RUNNER" episode --plan "$PLAN" --case "$id" --headless --device cuda:0 \
                --kit_args "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/renderer/activeGpu=0" \
                2>&1 | tee -a "$OUT/logs/$id.log"
        else
            echo "[RESUME] checking saved case"
        fi
        "$PY" -u "$RUNNER" verify --root "$ROOT" --case "$id"
        if [[ "$MODE" == one ]]; then exit 0; fi
    done
fi
"$PY" -u "$RUNNER" analyze --root "$ROOT" | tee "$OUT/logs/analysis.log"
# Keep the raw records safe even if an optional plotting dependency is unavailable.
tar -C "$OUT" -czf "$OUT/measurements84.tar.gz.tmp" plan.json planned_cases.csv summary.json \
    trial_summary.csv force_direction.csv xz_cells.csv video_index.csv trials
mv "$OUT/measurements84.tar.gz.tmp" "$OUT/measurements84.tar.gz"
echo "[DATA] $OUT/measurements84.tar.gz"
plot_results
