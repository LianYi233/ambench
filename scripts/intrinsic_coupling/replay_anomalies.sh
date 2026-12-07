#!/usr/bin/env bash
# Targeted diagnostic videos; do not edit the original v3 plan or trial outputs.
set -e -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID JAX_PLATFORMS=cpu MPLBACKEND=Agg
MODE="${1:-isolated}"
case "$MODE" in isolated|history) ;; *) echo "Usage: $0 [isolated|history] [output_dir]" >&2; exit 2;; esac
ROOT="$HOME/AMBench/outputs/intrinsic_coupling/flight-grasp-error-v3"
PLAN="${PLAN:-$ROOT/fine-wide/plan.json}"
OUT="${2:-$ROOT/anomaly-videos/$MODE-$(date +%Y%m%d-%H%M%S)}"
test -f "$PLAN" || { echo "Missing archived plan: $PLAN" >&2; exit 1; }
mkdir -p "$OUT/logs"
OUT="$(cd "$OUT" && pwd)"
python -c 'import imageio.v2, imageio_ffmpeg, PIL; print("[FFMPEG]",imageio_ffmpeg.get_ffmpeg_exe())'
EXTRA=()
if [ "$MODE" = history ]; then EXTRA+=(--history); fi
if [ "${EE_VIEW:-1}" = 0 ]; then EXTRA+=(--scene-only); fi
GROUPS_LIST="near-fixed far-fixed"
if [ "${PAIRED:-0}" = 1 ]; then GROUPS_LIST="$GROUPS_LIST near-floating far-floating"; fi
for GROUP in $GROUPS_LIST; do
  echo "[GROUP] $GROUP"
  python -u "$HERE/replay_anomalies.py" --plan "$PLAN" --out "$OUT" --group "$GROUP" \
    --headless --device cuda:0 "${EXTRA[@]}" \
    --kit_args "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/maxGpuCount=1 --/renderer/activeGpu=0" \
    2>&1 | tee "$OUT/logs/$GROUP.log"
done
echo "[VIDEOS] $OUT"
