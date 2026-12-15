# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Paired collection claims must survive failed, missing, and unresponsive cases."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [
    str(REPO / "source/ambench/ambench"),
    str(REPO / "source/ambench/ambench/policies/scripted"),
]
from adaptive_lemon_clock import AdaptiveLemonClock, GateTelemetry
from diversity_protocol import audit_collection, prepare_plan, validate_plan


def synthetic_collection(responsive: bool = True) -> tuple[dict, list[dict], list[dict]]:
    """Run the real pure clock with known telemetry; no simulated task claim."""
    plan = prepare_plan("pilot")
    trials, all_feedback = [], []
    for case in plan["trials"]:
        clock = AdaptiveLemonClock(1.0 / 120.0)
        feedback = []
        intervention = {"applied": False}
        pulse_remaining = 0
        linear = angular = [0.0, 0.0, 0.0]
        while clock.trajectory_step <= 1660:
            virtual = clock.trajectory_step
            if not pulse_remaining:
                linear = angular = [0.0, 0.0, 0.0]
            telemetry = GateTelemetry(
                base_speed_m_s=math.sqrt(sum(value * value for value in linear)),
                base_angular_speed_deg_s=math.degrees(math.sqrt(sum(value * value for value in angular))),
                ee_position_error_m=0.002,
                ee_orientation_error_deg=0.1,
                left_contact_force_n=1.5 if virtual >= 650 else 0.0,
                right_contact_force_n=1.5 if virtual >= 650 else 0.0,
            )
            record = clock.advance(telemetry)
            assert not record["failed"]
            gripper = 1.0
            if 600 < virtual < 650:
                gripper = 1.0 - 2.0 * (virtual - 600) / 50
            elif 650 <= virtual <= 1570:
                gripper = -1.0
            elif 1570 < virtual < 1620:
                gripper = -1.0 + 2.0 * (virtual - 1570) / 50
            record.update(
                {
                    "trial_id": case["trial_id"],
                    "command_executed": True,
                    "actual_action": [virtual * 0.0001, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, gripper],
                }
            )
            feedback.append(record)
            pulse_remaining = max(0, pulse_remaining - 1)
            if virtual == case["trigger_virtual_step"] and not intervention["applied"]:
                attenuation = 0.9 if responsive else 0.02
                linear = [value * attenuation for value in case["world_delta_velocity_m_s"]]
                angular = [value * attenuation for value in case["world_delta_angular_velocity_rad_s"]]
                intervention = {
                    "applied": True,
                    "virtual_step": virtual,
                    "call_index": record["call_index"],
                    "time_s": record["time_s"],
                    "before_linear_velocity_m_s": [0.0, 0.0, 0.0],
                    "before_angular_velocity_rad_s": [0.0, 0.0, 0.0],
                    "written_linear_velocity_m_s": case["world_delta_velocity_m_s"],
                    "written_angular_velocity_rad_s": case["world_delta_angular_velocity_rad_s"],
                    "observed_next_linear_velocity_m_s": linear,
                    "observed_next_angular_velocity_rad_s": angular,
                    "observed_next_time_s": (record["call_index"] + 1) / 120,
                }
                pulse_remaining = 5
        trials.append(
            {
                **case,
                "completed": True,
                "success": True,
                "saved_episode_index": case["trial_id"],
                "termination_reason": "synthetic_success_fixture",
                "scene_signature": f"scene-{case['pair_seed']}",
                "waypoint_signature": f"waypoint-{case['trajectory_seed']}",
                "intervention": intervention,
                "held_steps": sum(row["held"] for row in feedback),
                "decision_steps": sum(row["held"] and not row["stable"] for row in feedback),
                "executed_steps": len(feedback),
                "video_path": f"videos/test-{case['trial_id']}.mp4",
                "battery": {"elapsed_s": len(feedback) / 120, "energy_used_j": 100.0},
            }
        )
        all_feedback.extend(feedback)
    return plan, trials, all_feedback


@pytest.fixture(scope="module")
def collection() -> tuple[dict, list[dict], list[dict]]:
    return synthetic_collection()


def test_plans_pair_geometry_and_keep_pilot_main_seeds_separate() -> None:
    pilot, main = prepare_plan("pilot"), prepare_plan("main")
    assert pilot["expected_trials"] == 8
    assert main["expected_trials"] == 40
    assert set(row["pair_seed"] for row in pilot["trials"]).isdisjoint(row["pair_seed"] for row in main["trials"])
    for plan in (pilot, main):
        validate_plan(plan)
        for layout in range(plan["layout_count"]):
            rows = [row for row in plan["trials"] if row["layout_id"] == layout]
            assert len(rows) == len({row["condition"] for row in rows}) == 4
            assert len({row["pair_seed"] for row in rows}) == len({row["trajectory_seed"] for row in rows}) == 1
            assert rows[1]["trigger_virtual_step"] == rows[2]["trigger_virtual_step"] == 550
            assert rows[3]["trigger_virtual_step"] == 600


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("trial_id", True),
        ("condition", "../../old80"),
        ("pair_seed", 1),
        ("world_delta_velocity_m_s", [float("nan"), 0, 0]),
    ],
)
def test_edited_case_plans_are_rejected(key: str, value: object) -> None:
    plan = prepare_plan()
    plan["trials"][1][key] = value
    with pytest.raises(ValueError):
        validate_plan(plan)


def test_real_pure_clock_feedback_supports_matched_response(collection) -> None:
    report = audit_collection(*collection)
    assert report["collection_complete"] and report["protocol_valid"] and report["usable_for_training"]
    assert report["diversity_evidence"] == "observed"
    assert report["successful_trials"] == 8
    assert len(report["candidate_episode_indices"]) == 8
    assert all(row["state_response_observed"] for row in report["pair_comparisons"])
    assert not report["errors"]


def test_writing_an_impulse_without_state_response_is_not_diversity_evidence() -> None:
    report = audit_collection(*synthetic_collection(responsive=False))
    assert report["collection_complete"] and report["usable_for_training"]
    assert report["diversity_evidence"] == "not_observed"
    assert all(row["held_step_difference"] == 0 for row in report["pair_comparisons"])


def test_failed_attempt_is_kept_and_not_counted_as_a_demonstration(collection) -> None:
    plan, trials, feedback = copy.deepcopy(collection)
    trials[1].update(success=False, saved_episode_index=None, termination_reason="task_timeout")
    for trial in trials[2:]:
        trial["saved_episode_index"] -= 1
    report = audit_collection(plan, trials, feedback)
    assert report["collection_complete"]
    assert report["protocol_valid"]
    assert report["successful_trials"] == 7
    assert not report["usable_for_training"]
    assert len(report["trials"]) == 8 and len(report["candidate_episode_indices"]) == 7


@pytest.mark.parametrize("duplicate", [False, True])
def test_missing_or_repeated_attempt_is_not_a_complete_collection(collection, duplicate: bool) -> None:
    plan, trials, feedback = copy.deepcopy(collection)
    trials = trials[:-1] + ([copy.deepcopy(trials[0])] if duplicate else [])
    report = audit_collection(plan, trials, feedback)
    assert not report["collection_complete"]
    assert not report["usable_for_training"]


@pytest.mark.parametrize("signature", ["scene_signature", "waypoint_signature"])
def test_geometry_drift_invalidates_matched_claims(collection, signature: str) -> None:
    plan, trials, feedback = copy.deepcopy(collection)
    trials[1][signature] = "different_geometry"
    report = audit_collection(plan, trials, feedback)
    assert report["collection_complete"]
    assert not report["protocol_valid"]
    assert not report["groups"][0]["geometry_matched"]
    assert all(not row["comparable_successful_pair"] for row in report["pair_comparisons"][:3])
    assert report["candidate_episode_indices"] == [4, 5, 6, 7]


def test_duplicate_episode_ids_are_not_offered_as_candidates(collection) -> None:
    plan, trials, feedback = copy.deepcopy(collection)
    trials[1]["saved_episode_index"] = 0
    report = audit_collection(plan, trials, feedback)
    assert not report["usable_for_training"]
    assert report["candidate_episode_indices"] == [2, 3, 4, 5, 6, 7]


def test_posttransition_observation_is_required_and_checked(collection) -> None:
    plan, trials, feedback = copy.deepcopy(collection)
    trials[1]["intervention"]["observed_next_linear_velocity_m_s"] = None
    report = audit_collection(plan, trials, feedback)
    assert not report["protocol_valid"]
    assert not report["trials"][1]["intervention"]["verified"]
    trials[1]["intervention"]["observed_next_linear_velocity_m_s"] = [0.0, 0.0, 0.0]
    report = audit_collection(plan, trials, feedback)
    assert not report["protocol_valid"]
    assert any("post-transition" in error for error in report["trials"][1]["errors"])


@pytest.mark.parametrize("gate", ["pull", "release"])
def test_false_contact_gate_release_cannot_pass(collection, gate: str) -> None:
    plan, trials, feedback = copy.deepcopy(collection)
    row = next(row for row in feedback if row["trial_id"] == 0 and row["gate_name"] == gate and row["gate_released"])
    row["left_contact_force_n"] = 0.0
    report = audit_collection(plan, trials, feedback)
    assert not report["usable_for_training"]
    assert any("bilateral contact" in error for error in report["trials"][0]["errors"])


def test_missing_feedback_step_is_detected(collection) -> None:
    plan, trials, feedback = copy.deepcopy(collection)
    del feedback[10]
    report = audit_collection(plan, trials, feedback)
    assert not report["protocol_valid"]
    assert any("missing/repeated" in error for error in report["trials"][0]["errors"])


def test_declared_success_without_a_close_or_release_is_rejected(collection) -> None:
    plan, trials, feedback = copy.deepcopy(collection)
    for row in feedback:
        if row["trial_id"] == 0:
            row["actual_action"][-1] = 1.0
    report = audit_collection(plan, trials, feedback)
    assert not report["usable_for_training"]
    assert any("gripper sequence" in error for error in report["trials"][0]["errors"])


def test_standalone_audit_preserves_the_full_collection_report(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(REPO / "source/ambench"))
    spec = importlib.util.spec_from_file_location(
        "_diversity_protocol_cli", REPO / "scripts/flight_aware/diversity_protocol.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "diversity_plan.json").write_text(json.dumps(prepare_plan()), encoding="utf-8")
    full_report = tmp_path / "diversity_audit.json"
    full_report.write_text('{"full_collection_report": true}\n', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["diversity_protocol.py", "audit", "--session-root", str(tmp_path)])
    assert module.main() == 1
    assert full_report.read_text(encoding="utf-8") == '{"full_collection_report": true}\n'
    report = json.loads((tmp_path / "diversity_protocol_audit.json").read_text(encoding="utf-8"))
    assert not report["collection_complete"]
