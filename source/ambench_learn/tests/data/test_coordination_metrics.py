# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Physical motion cases that guard against confusing base-carried EE motion with arm motion."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "coordination_metrics", Path(__file__).resolve().parents[4] / "scripts/flight_aware/coordination_metrics.py"
)
METRICS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(METRICS)
analyze_motion = METRICS.analyze_motion


def identity(n):
    return np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))


def test_rigid_arm_carried_by_translating_base_is_base_only():
    time = np.linspace(0, 2, 241)
    base = np.column_stack([0.1 * time, 0 * time, 1 + 0 * time])
    ee = base + [0.4, 0.0, -0.2]
    result = analyze_motion(time, ee, identity(len(time)), base, identity(len(time)))
    assert np.all(result["mode"] == 1)
    assert result["summary"]["base_translation_path_m"] == pytest.approx(0.2)
    assert result["summary"]["relative_translation_path_m"] == pytest.approx(0, abs=1e-12)
    assert result["summary"]["first_relative_motion_s"] is None
    assert result["summary"]["overlap_active_fraction"] == 0


def test_rigid_arm_carried_by_rotating_base_is_not_arm_motion():
    time = np.linspace(0, 2, 241)
    angle = 0.4 * time
    base = np.tile([0.0, 0.0, 1.0], (len(time), 1))
    quat = np.column_stack([np.cos(angle / 2), 0 * time, 0 * time, np.sin(angle / 2)])
    ee = base + np.column_stack([0.4 * np.cos(angle), 0.4 * np.sin(angle), -0.2 + 0 * time])
    result = analyze_motion(time, ee, quat, base, quat)
    assert np.all(result["mode"] == 1)
    assert result["summary"]["base_translation_path_m"] == 0
    assert result["summary"]["base_rotation_path_rad"] == pytest.approx(0.8)
    assert result["summary"]["relative_translation_path_m"] == pytest.approx(0, abs=1e-12)
    assert result["summary"]["relative_rotation_path_rad"] == pytest.approx(0, abs=1e-12)
    np.testing.assert_allclose(result["base_carried_ee_delta_w"], np.diff(ee, axis=0), atol=1e-14)
    np.testing.assert_allclose(result["relative_ee_delta_w"], 0, atol=1e-14)


def test_arm_motion_with_stationary_tilted_base_uses_relative_orientation():
    time = np.linspace(0, 2, 241)
    beta = 0.5
    alpha = 0.3 * time
    cb, sb = np.cos(beta / 2), np.sin(beta / 2)
    ca, sa = np.cos(alpha / 2), np.sin(alpha / 2)
    base_quat = np.tile([cb, 0, sb, 0], (len(time), 1))
    # Pitch(base) followed by roll(relative EE); rotations do not commute.
    ee_quat = np.column_stack([cb * ca, cb * sa, sb * ca, -sb * sa])
    base = np.tile([0.0, 0.0, 1.0], (len(time), 1))
    relative_x = 0.4 + 0.1 * time
    ee = base + np.column_stack([np.cos(beta) * relative_x, 0 * time, -np.sin(beta) * relative_x])
    result = analyze_motion(time, ee, ee_quat, base, base_quat)
    assert np.all(result["mode"] == 2)
    assert result["summary"]["relative_translation_path_m"] == pytest.approx(0.2)
    assert result["summary"]["relative_rotation_path_rad"] == pytest.approx(0.6)
    assert result["summary"]["first_base_motion_s"] is None


def test_simultaneous_motion_and_world_ee_cancellation_are_detected():
    time = np.linspace(0, 2, 241)
    base = np.column_stack([0.1 * time, 0 * time, 1 + 0 * time])
    for ee in (
        base + np.column_stack([0.4 + 0 * time, 0.2 * time, -0.2 + 0 * time]),
        np.tile([0.4, 0.0, 0.8], (len(time), 1)),
    ):
        result = analyze_motion(time, ee, identity(len(time)), base, identity(len(time)))
        assert np.all(result["mode"] == 3)
        assert result["summary"]["overlap_active_fraction"] == 1
        np.testing.assert_allclose(
            result["base_carried_ee_delta_w"] + result["relative_ee_delta_w"], np.diff(ee, axis=0), atol=1e-14
        )
    assert result["summary"]["ee_translation_path_m"] == 0
    assert result["summary"]["relative_translation_path_m"] == pytest.approx(0.2)


def test_sequential_motion_is_not_smeared_into_false_overlap():
    time = np.linspace(0, 4, 481)
    base = np.column_stack([0.1 * np.minimum(time, 2), 0 * time, 1 + 0 * time])
    ee = base + np.column_stack([0.4 + 0.1 * np.maximum(time - 2, 0), 0 * time, -0.2 + 0 * time])
    result = analyze_motion(time, ee, identity(len(time)), base, identity(len(time)))
    assert result["summary"]["mode_duration_s"]["both"] == 0
    assert result["summary"]["mode_duration_s"]["base_only"] == pytest.approx(2)
    assert result["summary"]["mode_duration_s"]["relative_ee_only"] == pytest.approx(2)
    assert result["summary"]["onset_delta_s"] == pytest.approx(2)


def test_quaternion_sign_flips_have_identical_motion_results():
    time = np.linspace(0, 2, 241)
    base = np.column_stack([0.1 * time, 0 * time, 1 + 0 * time])
    ee = base + [0.4, 0.0, -0.2]
    quat = identity(len(time))
    first = analyze_motion(time, ee, quat, base, quat)
    ee_flip = quat * np.where(np.arange(len(time)) % 2 == 0, -1, 1)[:, None]
    base_flip = quat * np.where(np.arange(len(time)) % 3 == 0, -1, 1)[:, None]
    flipped = analyze_motion(time, ee, ee_flip, base, base_flip)
    assert first["summary"] == flipped["summary"]
    np.testing.assert_array_equal(first["mode"], flipped["mode"])
    np.testing.assert_array_equal(first["relative_ee_quat"], flipped["relative_ee_quat"])


def test_nonuniform_intervals_keep_physical_duration_weights():
    time = np.array([0.0, 0.04, 0.11, 0.19, 0.3, 0.5, 0.7, 0.8, 1.0])
    base = np.column_stack([0.1 * time, 0 * time, 1 + 0 * time])
    result = analyze_motion(time, base + [0.4, 0, -0.2], identity(len(time)), base, identity(len(time)))
    assert result["summary"]["observed_duration_s"] == pytest.approx(1)
    assert result["summary"]["mode_duration_s"]["base_only"] == pytest.approx(1)
    np.testing.assert_allclose(result["base_linear_speed_m_s"], 0.1)


def test_missing_time_is_excluded_from_paths_and_activity():
    time = np.r_[np.linspace(0, 0.5, 11), np.linspace(3, 3.5, 11)]
    base = np.column_stack([0.1 * time, 0 * time, 1 + 0 * time])
    result = analyze_motion(time, base + [0.4, 0, -0.2], identity(len(time)), base, identity(len(time)))
    assert result["mode"][10] == -1
    assert np.isnan(result["base_linear_speed_m_s"][10])
    assert result["summary"]["gap_duration_s"] == pytest.approx(2.5)
    assert result["summary"]["observed_duration_s"] == pytest.approx(1)
    assert result["summary"]["base_translation_path_m"] == pytest.approx(0.1)


def test_short_motion_runs_cannot_be_joined_across_a_gap():
    time = np.array([0.0, 0.1, 1.0, 1.1])
    base = np.column_stack([0.1 * time, 0 * time, 1 + 0 * time])
    result = analyze_motion(time, base + [0.4, 0, -0.2], identity(len(time)), base, identity(len(time)), min_run_s=0.15)
    np.testing.assert_array_equal(result["mode"], [0, -1, 0])
    assert result["summary"]["active_union_s"] == 0
    assert result["summary"]["overlap_active_fraction"] is None


@pytest.mark.parametrize("times", [[0, 0, 1], [0, 1, 0.5], [0, np.nan, 1]])
def test_invalid_timestamps_are_rejected(times):
    with pytest.raises(ValueError):
        analyze_motion(times, np.zeros((3, 3)), identity(3), np.zeros((3, 3)), identity(3))


def test_zero_quaternion_and_invalid_options_are_rejected():
    with pytest.raises(ValueError, match="Zero quaternion"):
        analyze_motion([0, 1], np.zeros((2, 3)), np.zeros((2, 4)), np.zeros((2, 3)), identity(2))
    with pytest.raises(ValueError, match="nonnegative"):
        analyze_motion([0, 1], np.zeros((2, 3)), identity(2), np.zeros((2, 3)), identity(2), window_s=-0.1)
