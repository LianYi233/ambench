# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Check stage selection and saved-output contracts without starting Isaac."""

from __future__ import annotations

import importlib.util
import io
import json
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[4]
SPEC = importlib.util.spec_from_file_location(
    "diversity_launcher_under_test", REPO / "scripts/flight_aware/run_diverse_collection.py"
)
LAUNCHER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LAUNCHER)


def saved_session(path: Path) -> list[dict]:
    (path / "lerobot/meta").mkdir(parents=True)
    (path / "lerobot/meta/info.json").write_text(json.dumps({"fps": 120, "total_episodes": 1}))
    (path / "videos").mkdir()
    # This check promises existence/nonempty only, not successful decoding.
    (path / "videos/preview.mp4").write_bytes(b"preview fixture")
    rows = [{
        "trial_id": 0,
        "completed": True,
        "success": True,
        "saved_episode_index": 0,
        "video_path": "videos/preview.mp4",
        "executed_steps": 10,
    }]
    (path / "energy_trials.jsonl").write_text(json.dumps(rows[0]) + "\n")
    (path / "diversity_trials.jsonl").write_text(json.dumps(rows[0]) + "\n")
    (path / "feedback_steps.jsonl").write_text("{}\n")
    return rows


def test_saved_output_mapping_valid(tmp_path):
    rows = saved_session(tmp_path)
    assert LAUNCHER.verify_saved_outputs(tmp_path, rows) == {
        "passed": True,
        "saved_episodes": 1,
        "errors": [],
    }


@pytest.mark.parametrize("fault", ["empty_video", "missing_metadata", "wrong_energy_steps", "duplicate_index"])
def test_saved_output_rejects_incomplete_or_ambiguous_records(tmp_path, fault):
    rows = saved_session(tmp_path)
    if fault == "empty_video":
        (tmp_path / "videos/preview.mp4").write_bytes(b"")
    elif fault == "missing_metadata":
        (tmp_path / "lerobot/meta/info.json").unlink()
    elif fault == "wrong_energy_steps":
        (tmp_path / "energy_trials.jsonl").write_text(json.dumps({**rows[0], "executed_steps": 11}) + "\n")
    else:
        rows.append({**rows[0], "trial_id": 1})
    result = LAUNCHER.verify_saved_outputs(tmp_path, rows)
    assert result["passed"] is False
    assert result["errors"]


def test_preview_must_belong_to_current_session(tmp_path):
    session = tmp_path / "session"
    rows = saved_session(session)
    (tmp_path / "outside.mp4").write_bytes(b"not this session")
    rows[0]["video_path"] = "../outside.mp4"
    assert LAUNCHER.verify_saved_outputs(session, rows)["passed"] is False


class InterruptProcess:
    def __init__(self, timeout_count=0):
        self.events = []
        self.timeout_count = timeout_count

    def poll(self):
        return None

    def send_signal(self, value):
        self.events.append(("signal", value))

    def communicate(self, timeout):
        self.events.append(("communicate", timeout))
        if self.timeout_count:
            self.timeout_count -= 1
            raise subprocess.TimeoutExpired("recorder", timeout)
        return "flushed interrupted trial\n", None

    def terminate(self):
        self.events.append(("terminate",))

    def kill(self):
        self.events.append(("kill",))


def test_interrupt_first_allows_recorder_cleanup():
    process = InterruptProcess()
    log = io.StringIO()
    LAUNCHER.interrupt_collection(process, log)
    assert process.events == [("signal", signal.SIGINT), ("communicate", 30)]
    assert "flushed interrupted trial" in log.getvalue()


def test_hung_cleanup_escalates_with_bounded_timeouts():
    process = InterruptProcess(timeout_count=2)
    LAUNCHER.interrupt_collection(process, io.StringIO())
    assert process.events == [
        ("signal", signal.SIGINT),
        ("communicate", 30),
        ("terminate",),
        ("communicate", 10),
        ("kill",),
        ("communicate", 10),
    ]


@pytest.mark.parametrize("finalized, exit_code, expected", [(True, 0, True), (False, 0, False), (True, 1, False)])
def test_suite_requires_current_finalized_successful_process(tmp_path, monkeypatch, finalized, exit_code, expected):
    session = tmp_path / "pilot/session"
    saved_session(session)
    lines = f"Dataset directory: {session}\n"
    if finalized:
        lines += f"SESSION_ROOT={session}\n"
    process = SimpleNamespace(stdout=io.StringIO(lines), wait=lambda: exit_code)
    launches = []
    checks = []

    def popen(command, **kwargs):
        launches.append((command, kwargs))
        return process

    def run(command, **kwargs):
        checks.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(LAUNCHER.subprocess, "Popen", popen)
    monkeypatch.setattr(LAUNCHER.subprocess, "run", run)
    monkeypatch.setattr(
        LAUNCHER,
        "audit_collection",
        lambda *args: {
            "collection_complete": True,
            "usable_for_training": True,
            "diversity_evidence": "observed",
        },
    )
    report = LAUNCHER.run_suite("pilot", tmp_path)
    assert launches[0][1]["start_new_session"] is True
    assert "--num_demos" not in launches[0][0]
    assert len(checks) == 2
    assert report["ready_for_next_stage"] is expected
    assert json.loads((tmp_path / "pilot_plan.json").read_text())["expected_trials"] == 8
    assert json.loads((tmp_path / "pilot_audit.json").read_text()) == report


@pytest.mark.parametrize(
    "pilot_passes, pilot_only, called, exit_code",
    [
        (False, False, ["pilot"], 2),
        (True, True, ["pilot"], 0),
        (True, False, ["pilot", "main"], 0),
    ],
)
def test_main_cohort_depends_on_verified_pilot(tmp_path, monkeypatch, pilot_passes, pilot_only, called, exit_code):
    suites = []

    def collect(suite, root):
        assert root == tmp_path
        suites.append(suite)
        return {"suite": suite, "ready_for_next_stage": pilot_passes if suite == "pilot" else True}

    monkeypatch.setattr(LAUNCHER, "run_suite", collect)
    assert LAUNCHER.collect_requested_suites(tmp_path, pilot_only) == exit_code
    assert suites == called
    reports = json.loads((tmp_path / "collection_summary.json").read_text())
    assert [r["suite"] for r in reports] == called


def test_plan_only_avoids_runtime_checks_and_file_writes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run_diverse_collection.py", "--plan-only"])
    monkeypatch.setattr(LAUNCHER, "REPO_ROOT", tmp_path)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("Plan-only must not probe or launch the simulator/GPU")

    monkeypatch.setattr(LAUNCHER.importlib.util, "find_spec", forbidden)
    monkeypatch.setattr(LAUNCHER.subprocess, "run", forbidden)
    assert LAUNCHER.main() == 0
    plans = json.loads(capsys.readouterr().out)
    assert len(plans["pilot"]["trials"]) == 8
    assert len(plans["main"]["trials"]) == 40
    assert list(tmp_path.iterdir()) == []
