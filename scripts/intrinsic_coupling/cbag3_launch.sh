#!/usr/bin/env bash
# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
# One clean Isaac process per trial on physical GPU 0. CPU modes need no Isaac installation.
set -eo pipefail
cbag3_activate() {
    local root="$1"
    if [[ -f "$root/activate_ambench.sh" ]]; then
        source "$root/activate_ambench.sh"
    elif [[ -f "$root/IsaacLab/env_isaaclab/bin/activate" ]]; then
        source "$root/IsaacLab/env_isaaclab/bin/activate"
    fi
}
if [[ "${2:-run}" == run ]]; then
    cbag3_start_dir="$PWD"
    cbag3_activate "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
    cd "$cbag3_start_dir"
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BASE="$HOME/AMBench/outputs/intrinsic_coupling"
STAGE="${1:-smoke}"
MODE="${2:-run}"
ROOT="${3:-$BASE/branch-cbag3-v1}"
V1="${4:-$BASE/branch-cbag2d-v1}"
case "$STAGE" in
    all) stages=(smoke reach pilot) ;;
    smoke|reach|pilot) stages=("$STAGE") ;;
    *) echo "Expected smoke, reach, pilot or all" >&2; exit 2 ;;
esac
case "$MODE" in
    plan|run|analyze|offline) ;;
    *) echo "Expected plan, run, analyze or offline" >&2; exit 2 ;;
esac
ROOT="$(realpath -m "$ROOT")"
V1="$(realpath -m "$V1")"
[[ "$ROOT" != "$V1" ]] || { echo "Use a separate CBAG-3 output root" >&2; exit 2; }
cd "$REPO"
set -euo pipefail
export PYTHONPATH="$REPO/source/ambench:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID JAX_PLATFORMS=cpu MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$ROOT"
exec 9>"$ROOT/.cbag3.lock"
flock -n 9 || { echo "Another CBAG-3 process is using $ROOT" >&2; exit 1; }
ready=0
for stage in "${stages[@]}"; do
    out="$ROOT/$stage"
    plan="$out/plan.json"
    mkdir -p "$out/logs"
    if [[ "$MODE" == run || "$MODE" == plan ]]; then
        python -u "$HERE/cbag3_plan.py" --stage "$stage" --plan "$plan" --model "$V1/fit/model.json"
        if [[ "$MODE" == plan ]]; then
            python -u "$HERE/cbag3_check.py" --plan "$plan"
            continue
        fi
    fi
    audit=(python -u "$HERE/cbag3_analyze.py" --plan "$plan")
    if [[ "$MODE" == offline ]]; then audit+=(--offline); fi
    if [[ "$MODE" == run ]]; then
        ids="$(python -c 'import json,sys; print(" ".join(t["id"] for t in json.load(open(sys.argv[1]))["trials"]))' "$plan")"
        read -r -a episodes <<< "$ids"
        i=0
        for trial in "${episodes[@]}"; do
            i=$((i+1))
            echo "[CBAG3 $stage $i/${#episodes[@]}] $trial"
            if [[ -f "$out/trials/$trial/summary.json" ]]; then
                "${audit[@]}" --case "$trial"
                continue
            fi
            if [[ "$ready" == 0 ]]; then
                nvidia-smi -i 0
                df -h "$out"
                python -c 'import imageio.v2, imageio_ffmpeg, PIL; print("[FFMPEG]", imageio_ffmpeg.get_ffmpeg_exe())'
                ready=1
            fi
            python -u "$HERE/cbag3_run.py" --plan "$plan" --case "$trial" --headless --device cuda:0 \
              --kit_args "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/renderer/activeGpu=0" \
              2>&1 | tee -a "$out/logs/$trial.log"
            "${audit[@]}" --case "$trial"
        done
    fi
    "${audit[@]}" | tee "$out/logs/analysis.log"
    if [[ "$MODE" != offline ]]; then
        archive="$ROOT/cbag3_$stage.tar.gz"
        tar -C "$ROOT" --exclude="$stage/videos" -czf "$archive.tmp" "$stage"
        mv "$archive.tmp" "$archive"
        echo "[ARCHIVE] $archive"
    fi
    if [[ "$MODE" == run && "$stage" == smoke ]]; then
        python - "$out/summary.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    checks = json.load(handle)["checks"]
failed = [name for name, ok in checks.items() if not ok]
if failed:
    sys.exit("Inspect the smoke archive before more runs. Failed checks: " + ", ".join(failed))
print("[SMOKE OK] " + ", ".join(checks))
PY
    fi
done
