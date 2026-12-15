# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Known statistical signals and leakage boundaries for the offline probe."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts/flight_aware"))
from similarity_probe import run_predictability_probe


def prepared_signal(count=12, velocity_signal=False):
    """Aligned feature fixtures; these test prediction, not simulator physics."""
    rng = np.random.default_rng(73)
    phase_id = np.repeat(np.arange(3), 12)
    phase_u = np.tile((np.arange(12) + 0.5) / 12, 3)
    length = len(phase_id)
    aligned = []
    for _ in range(count):
        quaternion = np.tile([1.0, 0.0, 0.0, 0.0], (length, 1))
        position = np.zeros((length, 3))
        velocity = np.zeros((length, 3))
        if velocity_signal:
            velocity[:, 0] = rng.normal(0, 0.5)
            velocity[:, 1] = rng.normal(0, 0.3) * (0.5 + phase_u)
        target_position = np.column_stack((0.02 * phase_id + 0.03 * phase_u, 0.01 * (1 - phase_u), 0.005 * phase_id))
        if velocity_signal:
            target_position += 0.15 * velocity
        rotation_vector = np.column_stack((np.zeros(length), np.zeros(length), 0.03 * phase_u))
        command = np.where(phase_id == 1, -1.0, 1.0)
        target_quaternion = np.column_stack(
            (np.cos(rotation_vector[:, 2] / 2), np.zeros(length), np.zeros(length), np.sin(rotation_vector[:, 2] / 2))
        )
        aligned.append(
            {
                "phase_id": phase_id.copy(),
                "phase_u": phase_u.copy(),
                "ee_pos": position.copy(),
                "ee_quat": quaternion.copy(),
                "base_pos": position.copy(),
                "base_quat": quaternion.copy(),
                "base_lin_vel": velocity,
                "base_ang_vel": np.zeros((length, 3)),
                "gripper_width": np.full(length, 0.04),
                "relative_action_xyz": target_position,
                "relative_action_rotvec": rotation_vector,
                "action": np.column_stack((target_position, target_quaternion, command)),
            }
        )
    return {"ids": list(range(count)), "aligned": aligned}


def test_related_episodes_stay_together_in_outer_and_inner_splits():
    prepared = prepared_signal()
    groups = [index // 2 for index in prepared["ids"]]
    report = run_predictability_probe(prepared, groups=groups, folds=3, seed=19)
    assert report["status"] == "ok"
    assignments = {row["episode_id"]: row for row in report["fold_assignments"]}
    assert len(assignments) == len(groups)
    for first in range(0, len(groups), 2):
        assert assignments[first]["outer_fold"] == assignments[first + 1]["outer_fold"]
    observed_test_ids = []
    for fold in report["folds"]:
        train_groups = set(fold["train_group_indices"])
        test_groups = set(fold["test_group_indices"])
        assert train_groups.isdisjoint(test_groups)
        assert set(fold["train_episode_ids"]).isdisjoint(fold["test_episode_ids"])
        inner_groups = [group for block in fold["inner_validation_group_indices"] for group in block]
        assert set(inner_groups) == train_groups
        assert len(inner_groups) == len(set(inner_groups))
        assert set(inner_groups).isdisjoint(test_groups)
        observed_test_ids.extend(fold["test_episode_ids"])
    assert sorted(observed_test_ids) == prepared["ids"]
    json.dumps(report, allow_nan=False)


def test_phase_signal_does_not_create_spurious_flight_benefit():
    report = run_predictability_probe(prepared_signal(9), folds=3)
    phase_error = report["models"]["phase_only"]["position_rmse_mm"]
    flight_error = report["models"]["phase_ee_flight"]["position_rmse_mm"]
    assert phase_error < 0.1
    assert report["constant_reference"]["position_rmse_mm"] > 100 * phase_error
    assert flight_error == pytest.approx(phase_error, abs=1e-8)
    assert abs(report["velocity_increment"]["position_rmse_mm_reduction"]) < 1e-8


def test_recorded_velocity_signal_predicts_unseen_episodes():
    report = run_predictability_probe(prepared_signal(18, velocity_signal=True), folds=3, seed=4)
    pose_error = report["models"]["phase_ee_base_pose"]["position_rmse_mm"]
    flight_error = report["models"]["phase_ee_flight"]["position_rmse_mm"]
    assert pose_error > 20
    assert flight_error < 0.1 * pose_error
    assert report["velocity_increment"]["position_rmse_mm_reduction_percent"] > 90
    assert "causal" in report["definitions"]["limitations"]


def test_quaternion_sign_changes_do_not_change_predictors():
    prepared = prepared_signal(9, velocity_signal=True)
    equivalent = copy.deepcopy(prepared)
    for episode in equivalent["aligned"]:
        episode["ee_quat"][::2] *= -1
        episode["base_quat"][1::2] *= -1
    original = run_predictability_probe(prepared, folds=3)
    flipped = run_predictability_probe(equivalent, folds=3)
    assert original["fold_assignments"] == flipped["fold_assignments"]
    assert original["models"] == flipped["models"]


def test_fewer_than_three_groups_is_skipped_without_a_claim():
    report = run_predictability_probe(prepared_signal(8), groups=[0] * 8)
    assert report["status"] == "skipped"
    assert report["group_count"] == 1
    assert "models" not in report
    assert "At least three" in report["reason"]


def test_wrong_group_count_and_invalid_orientation_are_rejected():
    prepared = prepared_signal(6)
    with pytest.raises(ValueError, match="one label per episode"):
        run_predictability_probe(prepared, groups=[0, 1, 2])
    prepared["aligned"][0]["ee_quat"][0] = 0
    with pytest.raises(ValueError, match="nonzero"):
        run_predictability_probe(prepared)
