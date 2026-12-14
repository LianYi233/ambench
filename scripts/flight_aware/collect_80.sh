#!/usr/bin/env bash
# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

# Run from the existing Isaac Lab / AM-Bench Python environment.
set -euo pipefail

# Matched collection protocol. Both input baselines use these same 80 demos.
NUM_DEMOS=80
GPU_ID=0
TASK="LemonHarvesting-Am-FAHexa-Abs-PID-Direct-v0"
PROMPT="pick the yellow lemon and place it in the bin"
EPISODE_LENGTH_S=30
STEP_HZ=120
BATTERY_CAPACITY_WH=100

FLIGHT_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
FLIGHT_REPO_ROOT="$(cd -- "$FLIGHT_SCRIPT_DIR/../.." && pwd)"
FLIGHT_RAW_ROOT="$FLIGHT_REPO_ROOT/datasets/raw/lemon_flight80"
cd "$FLIGHT_REPO_ROOT"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export JAX_PLATFORMS=cpu
export AMBENCH_GRIPPER_CONTACTS=1
export AMBENCH_LEMON_CONTACT_MODEL=compliant
export AMBENCH_LEMON_CONTACT_STIFFNESS=2000
export AMBENCH_LEMON_CONTACT_DAMPING=10

# Fail before launching Isaac when the wrong Python environment is active.
python - "$FLIGHT_REPO_ROOT" <<'PY_ENV'
import importlib.util
from pathlib import Path
import sys

missing = [name for name in ("isaaclab", "torch", "lerobot", "pyarrow", "moviepy")
           if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit("Activate the existing Isaac Lab / AM-Bench environment first. Missing: " + ", ".join(missing))
from ambench import flight_state
expected = Path(sys.argv[1]) / "source/ambench/ambench/flight_state.py"
if Path(flight_state.__file__).resolve() != expected.resolve():
    raise SystemExit("Python imports another AM-Bench checkout. Activate the environment installed for this checkout.")
PY_ENV

nvidia-smi -i "$GPU_ID" --query-gpu=name,memory.total,memory.used --format=csv,noheader
mkdir -p "$FLIGHT_REPO_ROOT/logs" "$FLIGHT_RAW_ROOT"
FLIGHT_LOG_FILE="$(mktemp "$FLIGHT_REPO_ROOT/logs/lemon-flight80-XXXXXXXX.log")"
printf 'Collecting %s successful demonstrations on GPU %s.\nLog: %s\n' "$NUM_DEMOS" "$GPU_ID" "$FLIGHT_LOG_FILE"

python -u scripts/data/record_demos_scripted.py \
  --task "$TASK" \
  --num_envs 1 \
  --num_demos "$NUM_DEMOS" \
  --env_length_s "$EPISODE_LENGTH_S" \
  --step_hz "$STEP_HZ" \
  --state_keys ee_pos ee_quat gripper_width \
  --camera_names ee_camera \
  --task_prompt "$PROMPT" \
  --dataset_root "$FLIGHT_RAW_ROOT" \
  --battery \
  --battery-capacity-wh "$BATTERY_CAPACITY_WH" \
  --battery-initial-soc 1.0 \
  --video \
  --headless \
  --device cuda:0 2>&1 | tee "$FLIGHT_LOG_FILE"

# Read this run's actual finalized session, never a placeholder or latest glob.
FLIGHT_SESSION_ROOT="$(python - "$FLIGHT_LOG_FILE" <<'PY_SESSION'
from pathlib import Path
import sys

session = None
with Path(sys.argv[1]).open(encoding="utf-8", errors="replace") as stream:
    for line in stream:
        if line.startswith("SESSION_ROOT="):
            session = line.rstrip("\r\n").split("=", 1)[1]
if not session or not Path(session).is_dir():
    raise SystemExit("Recorder did not report a finalized SESSION_ROOT. Inspect the collection log.")
print(session)
PY_SESSION
)"
printf '\nChecking the recorded session: %s\n' "$FLIGHT_SESSION_ROOT"

if ! python scripts/data/audit_flight_state.py \
  --dataset_roots "$FLIGHT_SESSION_ROOT" \
  --require_contacts \
  --output "$FLIGHT_SESSION_ROOT/flight_state_audit.json" > /dev/null; then
  cat "$FLIGHT_SESSION_ROOT/flight_state_audit.json"
  exit 1
fi

python - "$FLIGHT_SESSION_ROOT" "$NUM_DEMOS" <<'PY_CHECK'
import json
import math
from pathlib import Path
import sys

root, expected = Path(sys.argv[1]), int(sys.argv[2])
info = json.loads((root / "lerobot/meta/info.json").read_text())
audit = json.loads((root / "flight_state_audit.json").read_text())
if info["total_episodes"] != expected:
    raise SystemExit(f"Recorded {info['total_episodes']}/{expected} successful demos. Collection was incomplete.")
if not audit["ready"] or audit["datasets"][0]["episodes_checked"] != expected:
    raise SystemExit("The full flight-state audit did not verify the requested episodes.")
summary = json.loads((root / "energy_summary.json").read_text())
if summary["successful_trials"] != expected or summary["incomplete_trials"] != 0:
    raise SystemExit("Energy logs do not describe a completed collection of the requested successful demos.")
if summary["completed_trials"] != expected + summary["failed_trials"]:
    raise SystemExit("Energy trial counts are inconsistent.")
with (root / "energy_trials.jsonl").open() as stream:
    records = [json.loads(line) for line in stream if line.strip()]
successes = [record for record in records if record["completed"] and record["success"]]
if sorted(record["saved_episode_index"] for record in successes) != list(range(expected)):
    raise SystemExit("Energy logs do not map one-to-one to the saved demonstrations.")
for record in successes:
    if record["executed_steps"] <= 0:
        raise SystemExit("A successful demonstration has no recorded control steps.")
    for key in ("elapsed_s", "energy_used_j"):
        value = record["battery"][key]
        if not math.isfinite(value) or value <= 0:
            raise SystemExit(f"Invalid battery metric {key} in trial {record['trial_id']}.")
missing_videos = [i for i in range(expected)
                  if not (root / f"videos/scripted-ee_camera-env0-eps{i}.mp4").is_file()
                  or (root / f"videos/scripted-ee_camera-env0-eps{i}.mp4").stat().st_size == 0]
if missing_videos:
    raise SystemExit(f"Data saved, but preview video files are missing/empty for episodes {missing_videos}. Check encoder logs.")
print(f"[OK] {expected} successful demos, flight-state audit, terminal energy logs and nonempty preview files.")
PY_CHECK

if ! python scripts/data/validate_gripper_contacts.py \
  --dataset_root "$FLIGHT_SESSION_ROOT" \
  --expected_episodes "$NUM_DEMOS" > "$FLIGHT_SESSION_ROOT/contact_validation.log" 2>&1; then
  cat "$FLIGHT_SESSION_ROOT/contact_validation.log"
  exit 1
fi
printf '[OK] Contact telemetry checked.\nSESSION_ROOT=%s\nCOLLECTION_LOG=%s\n' "$FLIGHT_SESSION_ROOT" "$FLIGHT_LOG_FILE"
