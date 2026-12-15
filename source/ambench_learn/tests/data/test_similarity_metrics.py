# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Known physical transformations for the offline demonstration distances."""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts/flight_aware"))
from similarity_metrics import pairwise_metrics, prepare_episodes


def make_episode() -> dict[str, np.ndarray]:
    time_s = np.arange(721) / 120.0
    n = len(time_s)
    quaternion = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    base = np.column_stack((0.1 * time_s, np.zeros(n), np.ones(n)))
    relative = np.column_stack((0.5 + 0.02 * time_s, 0.01 * time_s, np.zeros(n)))
    ee = base + relative
    command = np.where((time_s >= 2.0) & (time_s < 5.0), -1.0, 1.0)
    width = np.where(command > 0, 0.09, 0.044)
    action = np.column_stack((ee + np.array([0.01, 0.0, 0.0]), quaternion, command))
    return {
        "time_s": time_s,
        "ee_pos": ee,
        "ee_quat": quaternion.copy(),
        "base_pos": base,
        "base_quat": quaternion.copy(),
        "base_lin_vel": np.tile([0.1, 0.0, 0.0], (n, 1)),
        "base_ang_vel": np.zeros((n, 3)),
        "gripper_width": width,
        "gripper_command": command,
        "action": action,
        "contact_force_n": np.column_stack((2.0 * (command < 0), 2.1 * (command < 0))),
    }


def test_identical_recordings_and_quaternion_sign_changes_have_zero_distance():
    first = make_episode()
    second = copy.deepcopy(first)
    for key in ("ee_quat", "base_quat"):
        second[key][::2] *= -3.0
    second["action"][1::3, 3:7] *= -2.0
    prepared = prepare_episodes({7: second, 2: first}, points_per_phase=17)
    assert prepared["ids"] == [2, 7]
    assert prepared["aligned"][0]["phase_id"].shape == (51,)
    assert np.array_equal(np.bincount(prepared["aligned"][0]["phase_id"]), [17, 17, 17])
    for name, matrix in pairwise_metrics(prepared).items():
        assert np.allclose(matrix, 0.0, atol=1e-12), name


def test_world_translation_is_preserved_but_shape_and_relative_motion_are_not_changed():
    first, second = make_episode(), make_episode()
    shift = np.array([0.3, -0.4, 0.0])
    for key in ("ee_pos", "base_pos"):
        second[key] += shift
    second["action"][:, :3] += shift
    metrics = pairwise_metrics(prepare_episodes({0: first, 1: second}))
    for key in (
        "ee_position_m",
        "base_position_m",
        "action_position_m",
        "ee_event_position_max_m",
        "ee_close_window_max_m",
    ):
        assert metrics[key][0, 1] == pytest.approx(0.5)
    for key in ("ee_shape_m", "base_shape_m", "relative_shape_m", "relative_position_m", "relative_action_position_m"):
        assert metrics[key][0, 1] == pytest.approx(0.0, abs=1e-12)


def test_slower_execution_keeps_aligned_geometry_but_changes_real_time_and_speed():
    first, second = make_episode(), make_episode()
    second["time_s"] *= 2.0
    second["base_lin_vel"] /= 2.0
    prepared = prepare_episodes({0: first, 1: second})
    metrics = pairwise_metrics(prepared)
    assert metrics["ee_position_m"][0, 1] == pytest.approx(0.0, abs=1e-12)
    assert metrics["relative_shape_m"][0, 1] == pytest.approx(0.0, abs=1e-12)
    assert metrics["timing_max_s"][0, 1] == pytest.approx(6.0)
    assert metrics["base_velocity_m_s"][0, 1] == pytest.approx(0.05)
    assert np.allclose(prepared["phase_durations_s"][1], 2 * prepared["phase_durations_s"][0])


def test_absolute_timestamp_origin_does_not_change_elapsed_timing_or_geometry():
    first, second = make_episode(), make_episode()
    second["time_s"] += 100.0
    metrics = pairwise_metrics(prepare_episodes({0: first, 1: second}))
    assert metrics["timing_max_s"][0, 1] == pytest.approx(0.0)
    assert metrics["ee_position_m"][0, 1] == pytest.approx(0.0, abs=1e-12)


def test_rigid_rotating_base_does_not_create_relative_arm_motion():
    first, second = make_episode(), make_episode()
    n = len(second["time_s"])
    relative_position = np.array([0.55, -0.2, 0.1])
    relative_rotation = Rotation.from_euler("xy", [15.0, -10.0], degrees=True)
    for episode, rotating in ((first, False), (second, True)):
        yaw = 0.2 * episode["time_s"] if rotating else np.zeros(n)
        rotations = Rotation.from_euler("z", yaw[:, None]) * Rotation.from_euler("y", 25.0, degrees=True)
        episode["base_pos"][:] = [0.0, 0.0, 1.0]
        episode["base_quat"] = rotations.as_quat()[:, [3, 0, 1, 2]]
        episode["ee_pos"] = episode["base_pos"] + rotations.apply(relative_position)
        episode["ee_quat"] = (rotations * relative_rotation).as_quat()[:, [3, 0, 1, 2]]
        episode["base_lin_vel"][:] = 0.0
        episode["base_ang_vel"][:] = [0.0, 0.0, 0.2 if rotating else 0.0]
    prepared = prepare_episodes({0: first, 1: second})
    assert np.allclose(prepared["aligned"][1]["relative_ee_pos"], relative_position, atol=1e-12)
    metrics = pairwise_metrics(prepared)
    assert metrics["ee_position_m"][0, 1] > 0.1
    assert metrics["relative_position_m"][0, 1] == pytest.approx(0.0, abs=1e-12)
    assert metrics["relative_orientation_deg"][0, 1] == pytest.approx(0.0, abs=1e-10)


def test_local_action_error_uses_measured_ee_frame():
    episode = make_episode()
    rotation = Rotation.from_euler("z", 90.0, degrees=True)
    episode["ee_quat"][:] = rotation.as_quat()[[3, 0, 1, 2]]
    target_rotation = rotation * Rotation.from_euler("x", 20.0, degrees=True)
    episode["action"][:, 3:7] = target_rotation.as_quat()[[3, 0, 1, 2]]
    episode["action"][:, :3] = episode["ee_pos"] + [0.0, 0.02, 0.0]
    aligned = prepare_episodes({0: episode})["aligned"][0]
    assert np.allclose(aligned["relative_action_xyz"], [0.02, 0.0, 0.0], atol=1e-12)
    assert np.allclose(aligned["relative_action_rotvec"], [np.deg2rad(20.0), 0.0, 0.0], atol=1e-12)


def test_brief_close_adjacent_change_is_retained_in_dense_window_and_event_metrics():
    first, second = make_episode(), make_episode()
    # A 50 ms displacement near contact can be diluted in whole-phase RMS.
    active = np.abs(second["time_s"] - 2.05) <= 0.025
    second["ee_pos"][active, 2] += 0.10
    metrics = pairwise_metrics(prepare_episodes({0: first, 1: second}, points_per_phase=20))
    assert metrics["ee_close_window_max_m"][0, 1] > 0.09
    assert metrics["relative_close_window_max_m"][0, 1] > 0.09
    assert metrics["ee_position_m"][0, 1] < 0.03
    third = make_episode()
    third["ee_pos"][third["time_s"] == 2.0, 0] += 0.08
    event_metrics = pairwise_metrics(prepare_episodes({0: first, 1: third}))
    assert event_metrics["ee_event_position_max_m"][0, 1] == pytest.approx(0.08)


def test_phase_p95_keeps_a_change_confined_to_short_release_phase():
    first, second = make_episode(), make_episode()
    second["ee_pos"][second["time_s"] >= 5.0, 1] += 0.1
    metrics = pairwise_metrics(prepare_episodes({0: first, 1: second}))
    assert metrics["ee_position_phase_p95_m"][0, 1] == pytest.approx(0.1)
    assert metrics["ee_position_m"][0, 1] < 0.06


@pytest.mark.parametrize("invalid", ["no_close", "no_reopen", "retry", "zero_quaternion", "reversed_time"])
def test_invalid_or_unsupported_recordings_are_rejected(invalid):
    episode = make_episode()
    if invalid == "no_close":
        episode["gripper_command"][:] = 1.0
    elif invalid == "no_reopen":
        episode["gripper_command"][episode["time_s"] >= 2.0] = -1.0
    elif invalid == "retry":
        episode["gripper_command"][episode["time_s"] > 5.5] = -1.0
    elif invalid == "zero_quaternion":
        episode["ee_quat"][100] = 0.0
    else:
        episode["time_s"][100] = episode["time_s"][99]
    episode["action"][:, -1] = episode["gripper_command"]
    with pytest.raises(ValueError):
        prepare_episodes({0: episode})
