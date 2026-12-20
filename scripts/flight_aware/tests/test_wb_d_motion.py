# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Check per-rollout measurements without a simulator or policy server."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wb_d_motion import Motion


def _obs() -> dict:
    state = dict(
        base_lin_vel=np.array([1.0, 0, 0]),
        ee_lin_vel=np.zeros(3),
        arm_joint_vel=np.zeros(4),
        ee_pos=np.array([0.03, 0.04, 1.0]),
        lemon_pos=np.array([0, 0, 1.0]),
    )
    return {"policy": [state]}


def _diag(step: int, force: float = 0, pickup: bool = False, terminal: bool = False) -> dict:
    return dict(time_s=step / 120, terminal=terminal, pickup_verified=pickup, gripper_contact_force_n=[0, force])


def test_first_transition_and_buffer_reuse() -> None:
    obs = _obs()
    motion = Motion(obs)
    state = obs["policy"][0]
    state["base_lin_vel"][:] = [0, 1, 0]  # Same speed but a different direction.
    state["ee_lin_vel"][:] = [0.003, 0.004, 0]
    state["arm_joint_vel"][:] = [0, 0, 0, -2.0]
    motion.sample(obs, _diag(1, 0.05))
    motion.sample(obs, _diag(2, 0.06))
    state["ee_pos"][:] = 0
    motion.sample(obs, _diag(3, 0.3, pickup=True))
    motion.sample({}, _diag(4, pickup=True, terminal=True))
    result = json.loads(json.dumps(motion.summary(), allow_nan=False))
    assert result["first_contact_s"] == 2 / 120
    assert result["first_pickup_s"] == 3 / 120
    assert result["first_contact_ee_to_lemon_root_mm"] == pytest.approx(50)
    stats = result["motion"]
    assert stats["steps"] == 3 and stats["first_3s"] is None
    assert stats["base_dv_p95_mm_s"] == pytest.approx(900 * np.sqrt(2))
    assert stats["ee_dv_p95_mm_s"] == pytest.approx(4.5)
    assert stats["joint_dv_p95_rad_s"] == pytest.approx(1.8)


def test_terminal_events_without_motion() -> None:
    motion = Motion(_obs())
    motion.sample({}, _diag(1, 1.0, pickup=True, terminal=True))
    result = motion.summary()
    assert result["first_contact_s"] == result["first_pickup_s"] == 1 / 120
    assert result["first_contact_ee_to_lemon_root_mm"] is None
    assert result["motion"]["steps"] == 0
    assert result["motion"]["base_dv_p95_mm_s"] is None


def test_prefix_is_independent_of_long_failure_tail() -> None:
    obs = _obs()
    motion = Motion(obs)
    for step in range(1, 401):
        obs["policy"][0]["base_lin_vel"][0] += 0.001 if step <= 360 else 1.0
        motion.sample(obs, _diag(step))
    result = motion.summary()
    assert result["first_contact_s"] is None and result["first_pickup_s"] is None
    assert result["motion"]["first_3s"]["base_dv_p95_mm_s"] == pytest.approx(1)
    assert result["motion"]["base_dv_p95_mm_s"] == pytest.approx(1000)


def test_nonfinite_velocity_rejected() -> None:
    obs = _obs()
    obs["policy"][0]["ee_lin_vel"][1] = np.nan
    with pytest.raises(ValueError, match="velocities"):
        Motion(obs)
