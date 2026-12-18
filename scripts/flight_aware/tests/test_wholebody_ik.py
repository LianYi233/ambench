# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Numerical tests for the FA-Hexa offline reconstruction, independent of Isaac."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wholebody_ik import WholeBodyIK, _observe_joints


def _poses(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Compose the URDF transforms directly, without the planar inverse's complex algebra.
    n = len(joints)
    r = Rotation.from_euler("xyz", np.linspace([0, 0, 0], [0.1, -0.05, 1.8], n))
    p = np.linspace([0, 0, 1], [1.3, -0.4, 1.7], n)
    base = np.column_stack((p, r.as_quat()[:, [3, 0, 1, 2]]))
    p += r.apply([0.088, 0, 0.06475])
    r = r * Rotation.from_euler("y", joints[:, 0, None])
    p += r.apply([-0.3795, 0, 0.059])
    r = r * Rotation.from_euler("y", -joints[:, 1, None])
    p += r.apply([0.4475, 0, 0])
    r = r * Rotation.from_euler("y", joints[:, 2, None])
    p += r.apply([0.071, 0, 0])
    r = r * Rotation.from_euler("x", joints[:, 3, None])
    ee = np.column_stack((p, r.as_quat()[:, [3, 0, 1, 2]]))
    ee[::2, 3:] *= -1
    return ee.astype(np.float32), base.astype(np.float32)


@pytest.mark.parametrize("end", [[2.268928, 0, 0.872665, 7], [0, 2.268928, -0.872665, -7]])
def test_arm_inverse_near_limits_and_roll_wrap(end: list[float]) -> None:
    q = np.linspace(np.zeros(4), end, 256)
    ee, base = _poses(q)
    report = {}
    estimated = _observe_joints(ee, base, None, report)
    np.testing.assert_allclose(estimated, q, atol=1e-5)
    np.testing.assert_equal(_observe_joints(ee, base, q, report), q)
    assert report["joint_source"] == "measured"
    with pytest.raises(ValueError, match="disagree"):
        _observe_joints(ee, base, q + 0.05, report)


def test_inconsistent_state_fails_closed() -> None:
    ee, base = _poses(np.zeros((8, 4)))
    ee[0, 1] += 0.02
    with pytest.raises(ValueError, match="forward kinematics"):
        _observe_joints(ee, base, None, {})
    ee[1, 3:] = 0
    with pytest.raises(ValueError, match="quaternion"):
        _observe_joints(ee, base, None, {})


def test_expert_replay_uses_current_command_and_initial_seeds() -> None:
    torch = pytest.importorskip("torch")
    q = np.linspace([0] * 4, [0.15, 0.05, -0.04, 0.07], 12)
    ee, base = _poses(q)
    finger = np.tile([0.01, 0.02], (len(q), 1))
    width = finger.sum(axis=1, keepdims=True)
    actions = np.column_stack((ee, np.linspace(1, -1, len(q))))
    actions[:, 0] += 0.01
    expected_base = base.copy()
    expected_base[:, 0] += 0.01

    class Solver:
        _ik_failure_count = 0
        fail = False

        def reset(self):
            self.t = 0

        def compute(self, p, quat, base_pos_limits, **seed):
            t = self.t
            self.t += 1
            assert base_pos_limits == {"max_x": 0.95, "min_z": 0.0}
            np.testing.assert_allclose(p[0], actions[t, :3], atol=1e-6)
            np.testing.assert_allclose(quat[0], actions[t, 3:7], atol=1e-6)
            if t < 2:
                np.testing.assert_allclose(seed["prev_base_pos"][0], base[t, :3])
                np.testing.assert_allclose(seed["prev_joint_cfg"][0], np.r_[q[t], finger[t]], atol=1e-5)
            else:
                assert not seed
            if self.fail:
                self._ik_failure_count += 1
            row = expected_base[t : t + 1]
            return torch.tensor(q[t : t + 1]), torch.tensor(row[:, :3]), torch.tensor(row[:, 3:7])

    backend = WholeBodyIK.__new__(WholeBodyIK)
    backend.controller = Solver()
    backend.limits = {"max_x": 0.95, "min_z": 0.0}
    backend.order = list(range(6))
    backend.arm = list(range(4))
    observed, targets, report = backend.relabel(ee, base, width, actions, finger_joints=finger)
    np.testing.assert_allclose(observed, q, atol=1e-5)
    np.testing.assert_allclose(targets, np.c_[expected_base, q, actions[:, -1]], atol=1e-6)
    assert report["max_target_fk_m"] < 1e-5
    assert report["p95_base_tracking_m"] == pytest.approx(0.01, abs=1e-6)
    json.dumps(report, allow_nan=False)
    backend.controller.fail = True
    with pytest.raises(RuntimeError, match="fell back"):
        backend.relabel(ee, base, width, actions, finger_joints=finger)
