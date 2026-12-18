# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Reconstruct FA-Hexa joint observations and replay the 120 Hz expert IK.

This is a kinematic reconstruction, not a new physics rollout. Only the
recorded absolute EE command drives each IK step. Never use a future pose
as a control target. All poses use environment-local positions and wxyz.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

# hexa_scorpion.urdf base_link -> ee_link. In the x - iz plane a positive
# pitch is multiplication by exp(i * theta). Joint 2 has the opposite axis.
_SHOULDER = 0.088 - 0.06475j
_FIRST = -0.3795 - 0.059j
_SECOND = 0.4475
_WRIST = 0.071
_LOWER = np.array([0.0, 0.0, -0.872665, -10.0])
_UPPER = np.array([2.268928, 2.268928, 0.872665, 10.0])
_ARM = ("arm_link1_pitch_joint", "arm_link2_pitch_joint", "arm_link3_pitch_joint", "arm_link4_roll_joint")


def _matrix(name: str, values: np.ndarray, rows: int, columns: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (rows, columns) or not np.isfinite(values).all():
        raise ValueError(f"Expected finite {name} with shape {(rows, columns)}, got {values.shape}.")
    return values


def _rotation(poses: np.ndarray) -> Rotation:
    quat = poses[:, 3:7]
    if np.max(np.abs(np.linalg.norm(quat, axis=1) - 1)) > 0.002:
        raise ValueError("Invalid pose quaternion in whole-body relabeling.")
    return Rotation.from_quat(quat[:, [1, 2, 3, 0]])


def _relative(ee: np.ndarray, base: np.ndarray) -> tuple[np.ndarray, Rotation]:
    inv = _rotation(base).inv()
    return inv.apply(ee[:, :3] - base[:, :3]), inv * _rotation(ee)


def _fk(joints: np.ndarray) -> tuple[np.ndarray, Rotation]:
    a, b, c, roll = joints.T
    pitch = a - b + c
    p = _SHOULDER + _FIRST * np.exp(1j * a) + _SECOND * np.exp(1j * (a - b)) + _WRIST * np.exp(1j * pitch)
    return np.column_stack((p.real, np.zeros_like(a), -p.imag)), Rotation.from_euler("YX", np.c_[pitch, roll])


def _inverse(pos: np.ndarray, rot: Rotation) -> np.ndarray:
    matrix = rot.as_matrix()
    pitch = np.arctan2(-matrix[:, 2, 0], matrix[:, 0, 0])
    # The recorded robot starts near zero roll. Preserve continuity across +/- pi.
    roll = np.unwrap(np.arctan2(-matrix[:, 1, 2], matrix[:, 1, 1]))
    wrist = pos[:, 0] - 1j * pos[:, 2] - _SHOULDER - _WRIST * np.exp(1j * pitch)
    cosine = (np.abs(wrist) ** 2 - abs(_FIRST) ** 2 - _SECOND**2) / (2 * abs(_FIRST) * _SECOND)
    # For the legal elbow interval [0, 2.269], the included angle lies in (0, pi).
    b = -np.angle(_FIRST) - np.arccos(np.clip(cosine, -1, 1))
    a = np.angle(wrist / (_FIRST + _SECOND * np.exp(-1j * b)))
    c = np.angle(np.exp(1j * (pitch - a + b)))
    return np.column_stack((a, b, c, roll))


def _check_limits(joints: np.ndarray) -> None:
    if np.any((joints < _LOWER - 0.01) | (joints > _UPPER + 0.01)):
        raise ValueError("Joint value outside FA-Hexa URDF limits (0.01 rad tolerance).")


def _observe_joints(
    ee: np.ndarray,
    base: np.ndarray,
    measured: np.ndarray | None,
    report: dict[str, Any],
) -> np.ndarray:
    pos, rot = _relative(ee, base)
    joints = _inverse(pos, rot)
    report["joint_source"] = "inverse_kinematics_from_measured_links"
    if measured is not None:
        measured = _matrix("measured arm joints", measured, len(ee), 4)
        report["max_joint_disagreement_rad"] = float(np.max(np.abs(joints - measured)))
        if report["max_joint_disagreement_rad"] > 0.01:
            raise ValueError(f"Analytic joints and measured trace disagree: {report}")
        joints = measured
        report["joint_source"] = "measured"
    _check_limits(joints)
    # Physical actuators are limited to 5 rad/s. A 120 Hz jump of 0.08 rad
    # allows solver tolerance but rejects discontinuities and wrong sampling.
    if np.max(np.abs(np.diff(joints, axis=0))) > 0.08 or np.max(np.abs(joints[0])) > 0.08:
        raise ValueError("Expected one full 120 Hz FA-Hexa episode, starting at its reset pose.")
    fk_pos, fk_rot = _fk(joints)
    report["max_state_fk_m"] = float(np.linalg.norm(pos - fk_pos, axis=1).max())
    report["max_state_fk_rad"] = float((rot.inv() * fk_rot).magnitude().max())
    if report["max_state_fk_m"] > 0.002 or report["max_state_fk_rad"] > 0.005:
        raise ValueError(f"Measured poses are incompatible with FA-Hexa forward kinematics: {report}")
    return joints


class WholeBodyIK:
    """Replay the stock single-environment lemon expert's warm-started IK."""

    def __init__(self) -> None:
        # Import concrete simulator configuration only after AppLauncher.
        from ambench.controllers.pyroki_ik_ctrl import PyrokiIKController
        from ambench.tasks.lemon_harvesting.lemon_harvesting_env_cfg import (
            LemonHarvestingEnvFAHexaAbsPIDCfg,
        )

        cfg = LemonHarvestingEnvFAHexaAbsPIDCfg()
        robot = cfg.robot_profile.robot
        ik = cfg.robot_profile.control.ik
        if (
            tuple(robot.arm_joint_names) != _ARM
            or robot.end_effector.command_to_link_quat_wxyz is not None
            or ik.target_link_name != "ee_link"
            or not all(ik.fix_base_orientation)
            or cfg.decimation != 1
            or not np.isclose(cfg.sim.dt, 1 / 120)
        ):
            raise ValueError("IK relabeling requires the stock FA-Hexa lemon robot, link frames and 120 Hz settings.")
        self.controller = PyrokiIKController(num_envs=1, device="cpu", config=ik)
        # ik_compute overrides static IK limits using the front of the wall.
        self.limits = {"max_x": cfg.wall_position[0] - cfg.wall.size[0] / 2 - ik.safety_margin, "min_z": 0.0}
        names = self.controller.joint_names
        expected = (*_ARM, *robot.gripper.joint_names)
        if set(names) != set(expected) or len(names) != 6:
            raise ValueError(f"Unrecognized Pyroki joints: {names}")
        self.order = [expected.index(name) for name in names]
        self.arm = [names.index(name) for name in _ARM]

    def _replay(self, base: np.ndarray, measured: np.ndarray, actions: np.ndarray) -> np.ndarray:
        import torch

        ctrl = self.controller
        ctrl.reset()
        before = ctrl._ik_failure_count
        targets = np.empty((len(actions), 12), dtype=np.float32)
        targets[:, -1] = actions[:, -1]
        commands = torch.as_tensor(actions, dtype=torch.float32)
        # ik_compute uses the actual state for episode_length_buf 0 and 1.
        # Subsequent calls warm-start from the controller's previous solution.
        for t, cmd in enumerate(commands):
            seed = {}
            if t < 2:
                seed = {
                    "prev_joint_cfg": torch.as_tensor(measured[t, self.order][None], dtype=torch.float64),
                    "prev_base_pos": torch.as_tensor(base[t : t + 1, :3], dtype=torch.float64),
                    "prev_base_quat": torch.as_tensor(base[t : t + 1, 3:7], dtype=torch.float64),
                }
            q, p, r = ctrl.compute(cmd[None, :3], cmd[None, 3:7], base_pos_limits=self.limits, **seed)
            if ctrl._ik_failure_count != before:
                raise RuntimeError(f"Pyroki fell back to the previous solution at raw frame {t}.")
            targets[t, :3] = p[0].numpy()
            targets[t, 3:7] = r[0].numpy()
            targets[t, 7:11] = q[0, self.arm].numpy()
        return targets

    def relabel(
        self,
        ee: np.ndarray,
        base: np.ndarray,
        width: np.ndarray,
        actions: np.ndarray,
        *,
        measured_joints: np.ndarray | None = None,
        finger_joints: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Return observed joints, 12D absolute expert targets and reconstruction diagnostics."""
        n = len(ee)
        if n < 2:
            raise ValueError("IK replay requires at least two consecutive raw frames.")
        ee = _matrix("ee", ee, n, 7)
        base = _matrix("base", base, n, 7)
        width = _matrix("width", width, n, 1)
        actions = _matrix("actions", actions, n, 8)
        _rotation(actions)
        report: dict[str, Any] = {"raw_steps": n, "measured_fingers": finger_joints is not None}
        joints = _observe_joints(ee, base, measured_joints, report)
        # Only the first two IK seeds use fingers. Both are downstream of ee_link.
        if finger_joints is None:
            fingers = np.repeat(width / 2, 2, axis=1)
        else:
            fingers = _matrix("finger joints", finger_joints, n, 2)
            if not np.allclose(fingers.sum(axis=1), width[:, 0], atol=1e-5, rtol=0):
                raise ValueError("Finger joints do not match gripper width.")
        targets = _matrix("IK targets", self._replay(base, np.c_[joints, fingers], actions), n, 12)
        _check_limits(targets[:, 7:11])
        pos, rot = _relative(actions, targets)
        fk_pos, fk_rot = _fk(targets[:, 7:11])
        errors = {
            "target_fk_m": np.linalg.norm(pos - fk_pos, axis=1),
            "target_fk_rad": (rot.inv() * fk_rot).magnitude(),
            "base_tracking_m": np.linalg.norm(targets[:, :3] - base[:, :3], axis=1),
            "base_tracking_rad": (_rotation(base).inv() * _rotation(targets)).magnitude(),
            "arm_tracking_rad": np.linalg.norm(targets[:, 7:11] - joints, axis=1),
        }
        for name, values in errors.items():
            report[f"p95_{name}"] = float(np.percentile(values, 95))
            report[f"max_{name}"] = float(values.max())
        # Gross mismatch screens. IK optimizes a weighted objective, so EE
        # tracking is approximate even before the physical controller acts.
        bounds = {
            "target_fk_m": 0.05,
            "target_fk_rad": 0.20,
            "base_tracking_m": 0.12,
            "base_tracking_rad": 0.15,
            "arm_tracking_rad": 0.20,
        }
        if any(report[f"p95_{key}"] > value for key, value in bounds.items()):
            raise ValueError(f"IK replay disagrees with the expert trajectory: {report}")
        return joints.astype(np.float32), targets.astype(np.float32), report
