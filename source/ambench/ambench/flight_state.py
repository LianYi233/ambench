# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Measured UAV state schema shared by recording, export and policy inputs.

Position is in world axes relative to the parallel environment's origin.
Orientation is a scalar-first (w, x, y, z) world quaternion. Linear and
angular velocities are world-axis quantities, in m/s and rad/s respectively.
This module deliberately has no Isaac Lab or learning-framework dependency.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

FLIGHT_STATE_DIMS = {
    "base_pos": 3,
    "base_quat": 4,
    "base_lin_vel": 3,
    "base_ang_vel": 3,
}
FLIGHT_STATE_DIM = sum(FLIGHT_STATE_DIMS.values())
FLIGHT_STATE_FRAME = "env_origin_world_wxyz"

# The first four state fields form the measured anchor for OpenPI's
# base_joint_relative decoder. The resulting physical actions are absolute.
WHOLEBODY_STATE_FIELDS = (
    "base_pos",
    "base_quat",
    "arm_joint_pos",
    "gripper_width",
    "base_lin_vel",
    "base_ang_vel",
    "ee_pos_in_base",
    "ee_quat_in_base",
)
WHOLEBODY_ACTION_FIELDS = ("base_pos", "base_quat", "arm_joint_pos", "gripper_command")


def validate_flight_field(name: str, value: object) -> np.ndarray:
    """Validate one measured field, preserving the recorded quaternion values."""
    if name not in FLIGHT_STATE_DIMS:
        raise KeyError(f"Unknown flight-state field: {name}")
    try:
        array = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Flight field {name} must contain numeric values.") from exc
    expected = (FLIGHT_STATE_DIMS[name],)
    if array.shape != expected or not np.isfinite(array).all():
        raise ValueError(f"Flight field {name} needs finite shape {expected}, got {array.shape}.")
    if name == "base_quat" and np.linalg.norm(array.astype(np.float64)) < 1e-8:
        raise ValueError("Flight field base_quat cannot be a zero quaternion.")
    return array.copy()


def assemble_flight_state(observation: Mapping[str, object], *, prefix: str = "") -> np.ndarray:
    """Concatenate 13 measured values with deterministic quaternion normalization.

    Missing telemetry is an error: neither zero filling nor finite-difference
    reconstruction is an equivalent observation. Quaternion normalization and
    sign canonicalization happen here for both training and live inference.
    """
    fields = []
    for name in FLIGHT_STATE_DIMS:
        key = prefix + name
        if key not in observation:
            raise KeyError(f"Flight-aware policy requires measured {key}.")
        value = validate_flight_field(name, observation[key])
        if name == "base_quat":
            value = (value.astype(np.float64) / np.linalg.norm(value.astype(np.float64))).astype(np.float32)
            # At a half turn w can be zero; use the first nonzero component
            # to keep q and -q identical even in this case.
            significant = np.flatnonzero(np.abs(value) > 1e-8)
            if value[significant[0]] < 0:
                value *= -1
        fields.append(value)
    return np.concatenate(fields).astype(np.float32, copy=False)
