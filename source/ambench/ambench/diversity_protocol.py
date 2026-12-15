# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Paired supplemental demonstration plans and descriptive collection audits.

This module is independent of Isaac, Torch, and policy training. Conditions are
collector interventions, never observations supplied to the scripted expert.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

CONDITIONS = ("stable", "forward_drift", "lateral_drift", "precontact_disturbance")
SUITES = {"pilot": (2, 92000), "main": (10, 93000)}
GATES = ("approach", "close", "pull", "release")
PLAN_FIELDS = (
    "trial_id",
    "group_id",
    "layout_id",
    "pair_seed",
    "trajectory_seed",
    "condition",
    "world_delta_velocity_m_s",
    "world_delta_angular_velocity_rad_s",
    "trigger_virtual_step",
    "expected_policy_state",
)


def prepare_plan(suite: str = "pilot") -> dict:
    """Return a fixed, once-per-case plan with matched scene and waypoint seeds."""
    if not isinstance(suite, str) or suite not in SUITES:
        raise ValueError(f"Unknown suite {suite!r}; choose pilot or main.")
    layouts, seed_start = SUITES[suite]
    trials = []
    for layout_id in range(layouts):
        sign = 1.0 if layout_id % 2 == 0 else -1.0
        changes = (
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], None, "none"),
            ([0.15, 0.0, 0.0], [0.0, 0.0, 0.0], 550, "approach"),
            ([0.0, sign * 0.15, 0.0], [0.0, 0.0, 0.0], 550, "approach"),
            ([0.0, -sign * 0.12, 0.0], [0.0, 0.0, sign * 0.10], 600, "close"),
        )
        for condition, (linear, angular, trigger, gate) in zip(CONDITIONS, changes, strict=True):
            pair_seed = seed_start + layout_id
            trials.append(
                {
                    "trial_id": len(trials),
                    "group_id": f"{suite}-layout-{layout_id:03d}",
                    "layout_id": layout_id,
                    "pair_seed": pair_seed,
                    "trajectory_seed": pair_seed + 1_000_000,
                    "condition": condition,
                    "world_delta_velocity_m_s": linear,
                    "world_delta_angular_velocity_rad_s": angular,
                    "trigger_virtual_step": trigger,
                    "expected_policy_state": gate,
                }
            )
    return {
        "schema_version": 1,
        "protocol": "paired_flight_state_supplement_v1",
        "suite": suite,
        "step_hz": 120,
        "expected_trials": len(trials),
        "layout_count": layouts,
        "conditions": list(CONDITIONS),
        "intervention_model": (
            "One additive world-frame root-link velocity impulse after recording an action and before its "
            "physics transition. The expert observes the response on the next returned observation. "
            "This is a disturbance proxy, not a calibrated wind or force model."
        ),
        "sampling": "One bounded attempt per planned case; failures and unobserved interventions remain in the log.",
        "trials": trials,
    }


def validate_plan(plan: dict) -> None:
    """Reject edited, incomplete, or mixed-cohort plans before any simulation."""
    if not isinstance(plan, dict):
        raise ValueError("The diversity plan must be a JSON object.")
    expected = prepare_plan(plan.get("suite"))
    for key in ("schema_version", "protocol", "step_hz", "expected_trials", "layout_count", "conditions"):
        if plan.get(key) != expected[key]:
            raise ValueError(f"Invalid diversity plan field {key!r}.")
    trials = plan.get("trials")
    if not isinstance(trials, list) or len(trials) != len(expected["trials"]):
        raise ValueError("The diversity plan does not contain the complete scheduled cohort.")
    for trial, reference in zip(trials, expected["trials"], strict=True):
        if not isinstance(trial, dict):
            raise ValueError("Each planned trial must be an object.")
        for key in PLAN_FIELDS:
            if trial.get(key) != reference[key]:
                raise ValueError(f"Trial {reference['trial_id']} has an invalid {key!r}.")
        for key in ("trial_id", "layout_id", "pair_seed", "trajectory_seed"):
            if type(trial[key]) is not int:
                raise ValueError(f"Trial field {key!r} must be an integer.")


def audit_collection(plan: dict, trial_rows: Sequence[dict], feedback_rows: Sequence[dict] | None = None) -> dict:
    """Audit planned attempts, matched geometry, intervention telemetry, and gates.

    ``collection_complete`` counts terminal attempts, including failures.
    ``usable_for_training`` is stricter: the entire planned suite must contain
    successful saved demonstrations with verified protocol telemetry. It does
    not replace raw LeRobot, video, or flight-state validation. Valid subsets
    are listed separately; a failed suite is never silently redefined.

    ``diversity_evidence`` describes matched differences in state-dependent
    holds and command timing. It does not prove learned coordination, causal
    policy benefit, energy optimality, or sufficient training-data coverage.
    """
    validate_plan(plan)
    planned = {trial["trial_id"]: trial for trial in plan["trials"]}
    rows_by_id: dict[int, list[dict]] = defaultdict(list)
    feedback_by_id: dict[int, list[dict]] = defaultdict(list)
    errors = []
    for row in trial_rows:
        if not isinstance(row, dict) or type(row.get("trial_id")) is not int or row["trial_id"] not in planned:
            errors.append("A trial result has an unknown or invalid trial_id.")
        else:
            rows_by_id[row["trial_id"]].append(row)
    for row in feedback_rows or ():
        if not isinstance(row, dict) or type(row.get("trial_id")) is not int or row["trial_id"] not in planned:
            errors.append("A feedback record has an unknown or invalid trial_id.")
        else:
            feedback_by_id[row["trial_id"]].append(row)

    trial_reports = []
    for trial_id, expected in planned.items():
        records = rows_by_id.get(trial_id, [])
        if len(records) != 1:
            trial_reports.append(
                {
                    "trial_id": trial_id,
                    "group_id": expected["group_id"],
                    "condition": expected["condition"],
                    "completed": False,
                    "success": False,
                    "saved_episode_index": None,
                    "errors": [f"Expected exactly one result, found {len(records)}."],
                }
            )
            continue
        row = records[0]
        issues = []
        for key in ("group_id", "layout_id", "pair_seed", "trajectory_seed", "condition"):
            if row.get(key) != expected[key]:
                issues.append(f"Result does not match planned {key}.")
        if type(row.get("completed")) is not bool or type(row.get("success")) is not bool:
            issues.append("completed and success must be explicit booleans.")
        completed = row.get("completed") is True
        success = row.get("success") is True
        if not completed:
            issues.append("Attempt was not completed.")
        if not isinstance(row.get("termination_reason"), str) or not row["termination_reason"]:
            issues.append("Missing terminal reason.")
        for key in ("scene_signature", "waypoint_signature"):
            if not isinstance(row.get(key), str) or not row[key]:
                issues.append(f"Missing measured {key}.")
        saved_index = row.get("saved_episode_index")
        if success:
            if type(saved_index) is not int or saved_index < 0:
                issues.append("Successful trial has no valid saved episode index.")
            if not isinstance(row.get("video_path"), str) or not row["video_path"]:
                issues.append("Successful trial has no preview-video reference.")
            battery = row.get("battery")
            if not isinstance(battery, dict) or any(
                not _finite(battery.get(key)) or battery[key] <= 0 for key in ("energy_used_j", "elapsed_s")
            ):
                issues.append("Successful trial has no positive finite terminal energy/time accounting.")
        elif saved_index is not None:
            issues.append("Failed trials must not be mapped to a successful training episode.")

        feedback = feedback_by_id.get(trial_id, [])
        details = _audit_feedback(feedback, success, issues)
        intervention = _audit_intervention(expected, row.get("intervention"), feedback, issues)
        for key, actual in (
            ("held_steps", details["held_steps"]),
            ("decision_steps", details["decision_steps"]),
            ("executed_steps", details["executed_steps"]),
        ):
            if key in row and row[key] != actual:
                issues.append(f"Reported {key} disagrees with feedback records.")
        if isinstance(row.get("events"), dict):
            for name in ("close_s", "reopen_s"):
                value = row["events"].get(name)
                measured = details["events"][name]
                if value is not None and (
                    not _finite(value) or measured is None or abs(value - measured) > 1.0 / plan["step_hz"] + 1e-7
                ):
                    issues.append(f"Reported {name} disagrees with recorded action crossing.")
        trial_reports.append(
            {
                "trial_id": trial_id,
                "group_id": expected["group_id"],
                "condition": expected["condition"],
                "completed": completed,
                "success": success,
                "saved_episode_index": saved_index,
                "scene_signature": row.get("scene_signature"),
                "waypoint_signature": row.get("waypoint_signature"),
                **details,
                "intervention": intervention,
                "errors": issues,
            }
        )

    saved = [item["saved_episode_index"] for item in trial_reports if item["success"]]
    if any(type(value) is not int for value in saved) or sorted(saved) != list(range(len(saved))):
        errors.append("Saved successful episodes are not mapped exactly once to contiguous indices.")

    groups = []
    pair_comparisons = []
    for group_id in dict.fromkeys(trial["group_id"] for trial in plan["trials"]):
        members = [row for row in trial_reports if row["group_id"] == group_id]
        signatures_match = all(
            len({row.get(key) for row in members}) == 1 and bool(members[0].get(key))
            for key in ("scene_signature", "waypoint_signature")
        )
        if not signatures_match:
            errors.append(f"{group_id}: measured scene or waypoint geometry is not identical across conditions.")
        baseline = next(row for row in members if row["condition"] == "stable")
        group_ready = signatures_match and all(row["success"] and not row["errors"] for row in members)
        groups.append({"group_id": group_id, "geometry_matched": signatures_match, "successful_quartet": group_ready})
        for row in members:
            if row["condition"] == "stable":
                continue
            comparable = (
                signatures_match
                and baseline["success"]
                and not baseline["errors"]
                and row["success"]
                and not row["errors"]
            )
            close_delta = reopen_delta = held_delta = None
            changed = False
            if comparable:
                close_delta = row["events"]["close_s"] - baseline["events"]["close_s"]
                reopen_delta = row["events"]["reopen_s"] - baseline["events"]["reopen_s"]
                held_delta = row["held_steps"] - baseline["held_steps"]
                changed = any(abs(value) >= 0.5 / plan["step_hz"] for value in (close_delta, reopen_delta))
                changed = changed or held_delta != 0
            responded = bool(
                comparable
                and changed
                and row["intervention"].get("observed_motion_change")
                and row["intervention"].get("state_blocked_steps_after_pulse", 0) > 0
            )
            pair_comparisons.append(
                {
                    "group_id": group_id,
                    "condition": row["condition"],
                    "comparable_successful_pair": comparable,
                    "close_time_difference_s": close_delta,
                    "reopen_time_difference_s": reopen_delta,
                    "held_step_difference": held_delta,
                    "state_response_observed": responded,
                }
            )
    conditions = {}
    for condition in CONDITIONS:
        members = [row for row in trial_reports if row["condition"] == condition]
        pairs = [row for row in pair_comparisons if row["condition"] == condition]
        conditions[condition] = {
            "planned": len(members),
            "completed": sum(row["completed"] for row in members),
            "successful": sum(row["success"] for row in members),
            "verified_successful": sum(row["success"] and not row["errors"] for row in members),
            "comparable_pairs": sum(row["comparable_successful_pair"] for row in pairs),
            "responsive_pairs": sum(row["state_response_observed"] for row in pairs),
        }
    observed_conditions = [name for name in CONDITIONS[1:] if conditions[name]["responsive_pairs"] > 0]
    comparable_count = sum(row["comparable_successful_pair"] for row in pair_comparisons)
    evidence = "observed" if len(observed_conditions) == 3 else "partial" if observed_conditions else "not_observed"
    if comparable_count == 0:
        evidence = "insufficient"
    complete = len(trial_rows) == len(planned) and all(row["completed"] for row in trial_reports)
    complete = complete and not any(len(rows) != 1 for rows in rows_by_id.values())
    protocol_valid = not errors and all(not row["errors"] for row in trial_reports)
    matched_groups = {group["group_id"] for group in groups if group["geometry_matched"]}
    return {
        "schema_version": 1,
        "suite": plan["suite"],
        "scheduled_trials": len(planned),
        "recorded_trial_rows": len(trial_rows),
        "completed_trials": sum(row["completed"] for row in trial_reports),
        "successful_trials": sum(row["success"] for row in trial_reports),
        "collection_complete": complete,
        "protocol_valid": protocol_valid,
        "usable_for_training": complete and protocol_valid and all(row["success"] for row in trial_reports),
        "diversity_evidence": evidence,
        "candidate_episode_indices": [
            row["saved_episode_index"]
            for row in trial_reports
            if row["success"]
            and not row["errors"]
            and row["group_id"] in matched_groups
            and saved.count(row["saved_episode_index"]) == 1
        ],
        "condition_summary": conditions,
        "groups": groups,
        "pair_comparisons": pair_comparisons,
        "trials": trial_reports,
        "errors": errors,
        "interpretation": {
            "collection_complete": "All scheduled attempts ended; this includes failed attempts.",
            "usable_for_training": (
                "The whole scheduled suite passed protocol metadata checks and succeeded. "
                "Raw LeRobot frames, flight-state columns, and video files still require their own validation."
            ),
            "candidate_episode_indices": (
                "Successful unique saved indices passing per-trial checks and their group's matched-geometry check. "
                "These are protocol candidates; raw dataset and artifact validation is still required."
            ),
            "diversity_evidence": (
                "Observed means each disturbed condition has at least one successful geometry-matched pair "
                "with measured intervention response, state-blocked gate feedback, and changed hold duration "
                "or command timing. This is descriptive evidence, not learned coordination or sample sufficiency."
            ),
            "motion_visibility": "One-step measured change >=0.005 m/s or >=0.005 rad/s; not an exact impulse replay.",
            "limits": "No validation of optimality, real-wind realism, visual diversity, or learned-policy generalization.",
        },
    }


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _vector(value: object, length: int = 3) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != length or not all(_finite(item) for item in value):
        return None
    return [float(item) for item in value]


def _norm(values: Sequence[float]) -> float:
    return math.sqrt(sum(value * value for value in values))


def _audit_feedback(rows: Sequence[dict], success: bool, issues: list[str]) -> dict:
    events = {"close_s": None, "reopen_s": None}
    released = {}
    held_steps = 0
    decision_steps = 0
    executed_steps = 0
    state_blocked_steps = 0
    failed = False
    previous_index = previous_time = previous_virtual = None
    for row in rows:
        index, time_s = row.get("call_index"), row.get("time_s")
        before, after = row.get("virtual_before"), row.get("virtual_after")
        if (
            type(index) is not int
            or not _finite(time_s)
            or time_s < 0
            or not _finite(before)
            or not _finite(after)
            or before < 0
        ):
            issues.append("Invalid feedback index, time, or virtual clock.")
            continue
        if previous_index is not None and (
            index != previous_index + 1 or time_s <= previous_time or before != previous_virtual
        ):
            issues.append("Feedback has missing/repeated steps or a discontinuous virtual clock.")
        if after < before or after - before > 1.0 + 1e-7 or row.get("held") is True and after != before:
            issues.append("Feedback virtual-clock advancement disagrees with the hold decision.")
        previous_index, previous_time, previous_virtual = index, time_s, after
        executed = row.get("command_executed", True) is True
        executed_steps += executed
        held_steps += executed and row.get("held") is True
        decision_steps += executed and row.get("held") is True and row.get("stable") is False
        reasons = row.get("reasons", [])
        if not isinstance(reasons, list):
            issues.append("Feedback reasons must be a list.")
            reasons = []
        state_blocked_steps += bool(
            row.get("held") is True and any(str(reason).startswith("wait_") for reason in reasons)
        )
        failed = failed or row.get("failed") is True
        gate = row.get("gate_name")
        if row.get("gate_released") is True:
            thresholds = row.get("gate_thresholds", {})
            threshold_keys = (
                "base_speed_m_s",
                "base_angular_speed_deg_s",
                "ee_position_error_m",
                "ee_orientation_error_deg",
                "contact_force_n",
                "stable_dwell_s",
                "max_gate_wait_s",
                "hysteresis_ratio",
            )
            if not isinstance(thresholds, dict) or any(
                not _finite(thresholds.get(key)) or thresholds[key] <= 0 for key in threshold_keys
            ):
                issues.append("Gate release lacks finite positive thresholds.")
                continue
            if gate not in GATES or gate in released:
                issues.append("A gate was released twice or has an unknown name.")
            if row.get("stable") is not True or row.get("failed") is True or not _finite(row.get("stable_elapsed_s")):
                issues.append("A gate released without a verified stable state.")
            elif row["stable_elapsed_s"] < thresholds["stable_dwell_s"] - 1e-9:
                issues.append("A gate released before its continuous stable dwell.")
            if not _finite(row.get("gate_elapsed_s")) or row["gate_elapsed_s"] > thresholds["max_gate_wait_s"] + 1e-7:
                issues.append("A gate released after its bounded wait expired.")
            for key in threshold_keys[:4]:
                if not _finite(row.get(key)) or row[key] > thresholds[key] * thresholds["hysteresis_ratio"] + 1e-7:
                    issues.append(f"A gate released outside the measured {key} bound.")
            if gate in ("pull", "release") and row.get("requires_bilateral_contact") is not True:
                issues.append("Transport/contact gate lacks its bilateral-contact requirement.")
            if row.get("requires_bilateral_contact") is True and any(
                not _finite(row.get(key)) or row[key] < thresholds["contact_force_n"]
                for key in ("left_contact_force_n", "right_contact_force_n")
            ):
                issues.append("Transport/contact gate released without bilateral contact.")
            released[gate] = time_s
        action = _vector(row.get("actual_action"), 8)
        if action is None:
            issues.append("Feedback has no finite eight-dimensional actual action.")
            continue
        if executed and action[-1] < 0 and events["close_s"] is None:
            events["close_s"] = time_s
            if "close" not in released:
                issues.append("Gripper closed before the close gate released.")
        if executed and action[-1] > 0 and events["close_s"] is not None and events["reopen_s"] is None:
            events["reopen_s"] = time_s
            if "release" not in released:
                issues.append("Gripper reopened before the release gate released.")
        if before > 650 and "pull" not in released:
            issues.append("Pull trajectory advanced before the contact gate released.")
    if not rows:
        issues.append("No per-step feedback was recorded.")
    if success and (set(released) != set(GATES) or any(value is None for value in events.values()) or failed):
        issues.append("Successful trial lacks the complete nonfailed gate and gripper sequence.")
    return {
        "feedback_steps": len(rows),
        "executed_steps": executed_steps,
        "held_steps": held_steps,
        "decision_steps": decision_steps,
        "state_blocked_steps": state_blocked_steps,
        "gate_release_times_s": released,
        "events": events,
        "expert_failed": failed,
    }


def _audit_intervention(expected: dict, intervention: object, feedback: Sequence[dict], issues: list[str]) -> dict:
    previous_issue_count = len(issues)
    if not isinstance(intervention, dict):
        issues.append("Missing intervention record, including explicit no-intervention records for stable cases.")
        return {"verified": False}
    if expected["condition"] == "stable":
        if intervention.get("applied") is not False:
            issues.append("Stable control has an intervention or lacks an explicit applied=false flag.")
        return {"verified": intervention.get("applied") is False, "observed_motion_change": False}
    required_vectors = (
        "before_linear_velocity_m_s",
        "before_angular_velocity_rad_s",
        "written_linear_velocity_m_s",
        "written_angular_velocity_rad_s",
        "observed_next_linear_velocity_m_s",
        "observed_next_angular_velocity_rad_s",
    )
    vectors = {name: _vector(intervention.get(name)) for name in required_vectors}
    if intervention.get("applied") is not True or any(value is None for value in vectors.values()):
        issues.append("Scheduled intervention was not applied and observed in a subsequent physical transition.")
        return {"verified": False}
    if intervention.get("virtual_step") != expected["trigger_virtual_step"]:
        issues.append("Intervention was applied at the wrong virtual trajectory step.")
    index = intervention.get("call_index")
    time_s, observed_time = intervention.get("time_s"), intervention.get("observed_next_time_s")
    if type(index) is not int or not _finite(time_s) or not _finite(observed_time) or observed_time <= time_s:
        issues.append("Intervention lacks an ordered action-transition/observation timestamp.")
        return {"verified": False}
    write_error = []
    measured_change = []
    for kind, units, requested_key in (
        ("linear", "m_s", "world_delta_velocity_m_s"),
        ("angular", "rad_s", "world_delta_angular_velocity_rad_s"),
    ):
        before = vectors[f"before_{kind}_velocity_{units}"]
        written = vectors[f"written_{kind}_velocity_{units}"]
        observed = vectors[f"observed_next_{kind}_velocity_{units}"]
        requested = expected[requested_key]
        write_error.append(_norm([written[i] - before[i] - requested[i] for i in range(3)]))
        measured_change.append(_norm([observed[i] - before[i] for i in range(3)]))
    if max(write_error) > 1e-5:
        issues.append("Written root-link velocity change does not match the planned intervention.")
    following = [row for row in feedback if row.get("call_index") == index + 1]
    if len(following) != 1:
        issues.append("No unique next-step expert feedback observed the intervention.")
    else:
        row = following[0]
        comparisons = (
            (row.get("base_speed_m_s"), _norm(vectors["observed_next_linear_velocity_m_s"]), 1e-5),
            (
                row.get("base_angular_speed_deg_s"),
                math.degrees(_norm(vectors["observed_next_angular_velocity_rad_s"])),
                1e-4,
            ),
            (row.get("time_s"), observed_time, 1e-7),
        )
        if any(not _finite(actual) or abs(actual - value) > tolerance for actual, value, tolerance in comparisons):
            issues.append("Next expert feedback disagrees with the logged post-transition observation.")
    blocked = 0
    for row in feedback:
        reasons = row.get("reasons", [])
        if (
            type(row.get("call_index")) is int
            and row["call_index"] > index
            and row.get("virtual_before") == expected["trigger_virtual_step"]
            and row.get("held") is True
            and isinstance(reasons, list)
            and any(
                reason in {"wait_base_speed", "wait_base_angular_speed", "wait_ee_position", "wait_ee_orientation"}
                for reason in reasons
            )
        ):
            blocked += 1
    return {
        "verified": len(issues) == previous_issue_count,
        "write_error_linear_m_s": write_error[0],
        "write_error_angular_rad_s": write_error[1],
        "observed_linear_change_m_s": measured_change[0],
        "observed_angular_change_rad_s": measured_change[1],
        "observed_motion_change": measured_change[0] >= 0.005 or measured_change[1] >= 0.005,
        "state_blocked_steps_after_pulse": blocked,
    }
