# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Collect a paired pilot, verify it, then collect the disjoint main cohort."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPO_ROOT / "source/ambench"
# Pure protocol also supports plan-only operation before editable installation.
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))
from ambench.diversity_protocol import audit_collection, prepare_plan

TASK = "LemonHarvesting-Am-FAHexa-Abs-PID-Direct-v0"
PROMPT = "pick the yellow lemon and place it in the bin"


def read_jsonl(path: Path) -> list[dict]:
    """Read complete diagnostic rows, refusing a truncated/invalid line."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify_saved_outputs(session: Path, rows: list[dict]) -> dict:
    """Check saved episodes/videos and independent terminal battery logs."""
    errors = []
    saved = [row for row in rows if row.get("saved_episode_index") is not None]
    indices = sorted(row["saved_episode_index"] for row in saved)
    if indices != list(range(len(saved))):
        errors.append("Saved episode indices are not contiguous and unique.")
    info_path = session / "lerobot/meta/info.json"
    if not info_path.is_file():
        errors.append("No finalized LeRobot metadata.")
    else:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info.get("total_episodes") != len(saved):
            errors.append("LeRobot episode count differs from trial mappings.")
        if info.get("fps") != 120:
            errors.append("LeRobot sample rate differs from the 120 Hz protocol.")
    for row in saved:
        relative = row.get("video_path")
        video = session / relative if relative else None
        if (
            video is None
            or session.resolve() not in video.resolve().parents
            or not video.is_file()
            or video.stat().st_size == 0
        ):
            errors.append(f"Missing/empty preview for trial {row['trial_id']}.")
    energy = read_jsonl(session / "energy_trials.jsonl")
    if len(energy) != len(rows) or {r.get("trial_id") for r in energy} != {r.get("trial_id") for r in rows}:
        errors.append("Energy records do not cover each attempted trial exactly once.")
    energy_by_id = {r["trial_id"]: r for r in energy}
    for row in rows:
        item = energy_by_id.get(row["trial_id"], {})
        if any(item.get(key) != row.get(key) for key in ("completed", "success", "saved_episode_index")):
            errors.append(f"Terminal energy mapping differs for trial {row['trial_id']}.")
        if item.get("executed_steps") != row.get("executed_steps"):
            errors.append(f"Energy/control-step counts differ for trial {row['trial_id']}.")
    return {"passed": not errors, "saved_episodes": len(saved), "errors": errors}


def interrupt_collection(process: subprocess.Popen, log) -> None:
    """Let the isolated recorder flush its interrupted trial before escalation."""
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
    try:
        output, _ = process.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        print("[STOP] Recorder cleanup exceeded 30 s; requesting termination.", flush=True)
        process.terminate()
        try:
            output, _ = process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            output, _ = process.communicate(timeout=10)
    if output:
        print(output, end="", flush=True)
        log.write(output)
        log.flush()


def run_suite(suite: str, run_root: Path) -> dict:
    """Run a finite Isaac process and audit this exact session before continuing."""
    plan = prepare_plan(suite)
    plan_path = run_root / f"{suite}_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    log_path = run_root / f"{suite}_collection.log"
    command = [
        sys.executable,
        "-u",
        str(REPO_ROOT / "scripts/data/record_demos_scripted.py"),
        "--task",
        TASK,
        "--num_envs",
        "1",
        "--env_length_s",
        "35",
        "--step_hz",
        "120",
        "--state_keys",
        "ee_pos",
        "ee_quat",
        "gripper_width",
        "--camera_names",
        "ee_camera",
        "--task_prompt",
        PROMPT,
        "--dataset_root",
        str(run_root / suite),
        "--lemon_diversity_plan",
        str(plan_path),
        "--battery",
        "--battery-capacity-wh",
        "100",
        "--battery-initial-soc",
        "1.0",
        "--video",
        "--headless",
        "--device",
        "cuda:0",
    ]
    print(f"\n[DIVERSITY] {suite}: {len(plan['trials'])} planned attempts; log={log_path}", flush=True)
    session = None
    finalized = False
    with log_path.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
                if line.startswith("Dataset directory: "):
                    session = Path(line.rstrip().split(": ", 1)[1]).resolve()
                if line.startswith("SESSION_ROOT="):
                    session = Path(line.rstrip().split("=", 1)[1]).resolve()
                    finalized = True
            return_code = process.wait()
        except KeyboardInterrupt:
            interrupt_collection(process, log)
            raise
    report: dict = {
        "suite": suite,
        "session_root": str(session) if session else None,
        "process_exit_code": return_code,
        "finalized": finalized,
        "ready_for_next_stage": False,
    }
    if session is not None and session.is_dir():
        if run_root.resolve() not in session.parents:
            raise ValueError("Recorder reported a session outside this supplemental run.")
        rows = read_jsonl(session / "diversity_trials.jsonl")
        feedback = read_jsonl(session / "feedback_steps.jsonl")
        report["audit"] = audit_collection(plan, rows, feedback)
        report["saved_outputs"] = verify_saved_outputs(session, rows)
        # Full numerical dataset audit and contact check use the existing tools.
        checks = [
            (
                "flight_state",
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/data/audit_flight_state.py"),
                    "--dataset_roots",
                    str(session),
                    "--require_contacts",
                    "--output",
                    str(session / "flight_state_audit.json"),
                ],
            ),
            (
                "contacts",
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/data/validate_gripper_contacts.py"),
                    "--dataset_root",
                    str(session),
                    "--expected_episodes",
                    str(report["saved_outputs"]["saved_episodes"]),
                ],
            ),
        ]
        numerical_ok = True
        for name, check in checks:
            with (session / f"{name}_validation.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(check, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
            report[name + "_check_passed"] = result.returncode == 0
            numerical_ok = numerical_ok and result.returncode == 0
        audit = report["audit"]
        report["ready_for_next_stage"] = bool(
            return_code == 0
            and finalized
            and report["saved_outputs"]["passed"]
            and numerical_ok
            and audit["collection_complete"]
            and audit["usable_for_training"]
            and audit["diversity_evidence"] == "observed"
        )
        (session / "diversity_audit.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    report_path = run_root / f"{suite}_audit.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{suite.upper()}_AUDIT={report_path}", flush=True)
    if session:
        print(f"{suite.upper()}_SESSION_ROOT={session}", flush=True)
    return report


def collect_requested_suites(run_root: Path, pilot_only: bool) -> int:
    """Continue to the main cohort only after this run's pilot is verified."""
    reports = []
    for suite in ("pilot",) if pilot_only else ("pilot", "main"):
        report = run_suite(suite, run_root)
        reports.append(report)
        (run_root / "collection_summary.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
        if not report["ready_for_next_stage"]:
            print(
                f"[STOP] {suite} was not verified. Inspect {run_root / (suite + '_audit.json')}; no automatic retries.",
                flush=True,
            )
            return 2
    print("[OK] Requested paired collection and diagnostics completed. Training was not started.", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-only", action="store_true", help="Stop after the 8-attempt calibration pilot.")
    parser.add_argument(
        "--plan-only", action="store_true", help="Print both plans without simulator, GPU or file writes."
    )
    args = parser.parse_args()
    if args.plan_only:
        print(json.dumps({suite: prepare_plan(suite) for suite in ("pilot", "main")}, indent=2))
        return 0
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        parser.error("Use collect_diverse.sh; this collection is restricted to GPU 0.")
    missing = [
        name
        for name in ("isaaclab", "torch", "lerobot", "pyarrow", "moviepy")
        if importlib.util.find_spec(name) is None
    ]
    if missing:
        parser.error("Activate the existing Isaac Lab / AM-Bench environment. Missing: " + ", ".join(missing))
    # The child must import this checkout without inheriting our in-process sys.path edit.
    probe = subprocess.run(
        [sys.executable, "-c", "import ambench.flight_state; print(ambench.flight_state.__file__)"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if probe.returncode or Path(probe.stdout.strip()).resolve() != (SOURCE_ROOT / "ambench/flight_state.py").resolve():
        parser.error("The active environment imports another AM-Bench checkout; activate/install this checkout.")
    subprocess.run(
        ["nvidia-smi", "-i", "0", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"], check=True
    )
    root = REPO_ROOT / "datasets/raw/lemon_flight_diverse"
    root.mkdir(parents=True, exist_ok=True)
    run_root = Path(
        tempfile.mkdtemp(prefix="run-" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "-", dir=root)
    )
    source_paths = [
        "scripts/data/record_demos_scripted.py",
        "scripts/flight_aware/run_diverse_collection.py",
        "source/ambench/ambench/diversity_protocol.py",
        "source/ambench/ambench/recording/lemon_diversity.py",
        "source/ambench/ambench/policies/scripted/adaptive_lemon_clock.py",
        "source/ambench/ambench/policies/scripted/lemon_harvesting_adaptive.py",
    ]
    provenance = {path: hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest() for path in source_paths}
    (run_root / "source_hashes.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"DIVERSITY_RUN_ROOT={run_root}", flush=True)
    return collect_requested_suites(run_root, args.pilot_only)


if __name__ == "__main__":
    raise SystemExit(main())
