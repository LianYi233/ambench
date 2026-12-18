# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Observation transforms for the EE and whole-body AM-Bench policies."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np
from ambench.flight_state import FLIGHT_STATE_DIM, assemble_flight_state

EE_STATE_DIM = 8
WHOLEBODY_ACTION_DIM = 12
WHOLEBODY_STATE_DIM = 25
FORCE_FIELD = "gripper_contact_force_n"
FORCE_KEY = "am_bench/" + FORCE_FIELD
VARIANTS = {
    "ee": (False, False),
    "force": (True, False),
    "ee-flight": (False, True),
    "force-flight": (True, True),
    "wholebody": (False, True),
}


def variant_state_dim(variant: str) -> int:
    """Return the unpadded state dimension for a named matched baseline."""
    if variant == "wholebody":
        return WHOLEBODY_STATE_DIM
    force_aware, flight_aware = VARIANTS[variant]
    return EE_STATE_DIM + 2 * force_aware + FLIGHT_STATE_DIM * flight_aware


@dataclasses.dataclass(frozen=True)
class FlightAwareInputs:
    """Retain the upstream EE anchor/cache and append measured sensor state.

    The base transform still owns image processing and action coordinates.
    In the EE-local-relative representation its first seven state entries
    are the identity EE pose; this wrapper preserves that original behavior.
    """

    base_inputs: Callable[[dict], dict]
    force_aware: bool = False
    flight_aware: bool = True

    def __call__(self, data: dict) -> dict:
        extras = []
        if self.force_aware:
            if FORCE_KEY not in data:
                raise KeyError(f"Force-aware policy requires measured {FORCE_KEY}.")
            force = np.asarray(data[FORCE_KEY], dtype=np.float32)
            if force.shape != (2,) or not np.isfinite(force).all() or (force < 0).any():
                raise ValueError("Finger contact forces need finite, nonnegative shape (2,).")
            extras.append(force)
        if self.flight_aware:
            extras.append(assemble_flight_state(data, prefix="am_bench/"))

        result = self.base_inputs(data)
        state = np.asarray(result["state"], dtype=np.float32)
        if state.shape != (EE_STATE_DIM,):
            raise ValueError(f"Expected the original 8D EE state, got {state.shape}.")
        result["state"] = np.concatenate([state, *extras]).astype(np.float32, copy=False)
        return result


@dataclasses.dataclass(frozen=True)
class WholeBodyInputs:
    """Keep OpenPI's 12D base/joint anchor, then add world velocities and base-relative EE pose."""

    base_inputs: Callable[[dict], dict]

    def __call__(self, data: dict) -> dict:
        flight = assemble_flight_state(data, prefix="am_bench/")
        ee_pos = _vector(data, "ee_pos", 3)
        ee_quat = _vector(data, "ee_quat", 4)
        _vector(data, "arm_joint_pos", 4)
        # LeRobot v2.1 encodes a single-element feature as a scalar Value;
        # the online client sends a length-one array.
        gripper_width = _vector(data, "gripper_width", 1)
        relative_pose = _relative_pose(flight[:3], flight[3:7], ee_pos, ee_quat)
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[1] != WHOLEBODY_ACTION_DIM or not np.isfinite(actions).all():
                raise ValueError("Expected finite absolute body/joint action labels with shape (H, 12).")
            if np.any(np.linalg.norm(actions[:, 3:7], axis=-1) < 1e-8):
                raise ValueError("Base target quaternion must be nonzero.")

        # The upstream transform calculates the labels and records this same
        # canonical anchor for decoding. Never substitute measured velocities
        # or EE state for the expert's commanded targets.
        result = self.base_inputs({**data, "am_bench/base_quat": flight[3:7], "am_bench/gripper_width": gripper_width})
        anchor = np.asarray(result["state"], dtype=np.float32)
        if anchor.shape != (WHOLEBODY_ACTION_DIM,):
            raise ValueError("Whole-body actions require the upstream base_joint_relative transform.")
        result["state"] = np.concatenate([anchor, flight[7:], relative_pose]).astype(np.float32, copy=False)
        return result


def _vector(data: dict, field: str, size: int) -> np.ndarray:
    value = np.asarray(data["am_bench/" + field], dtype=np.float32)
    if size == 1 and value.ndim == 0:
        value = value.reshape(1)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"{field} must be a finite {size}D measurement.")
    return value


def _relative_pose(base_pos: np.ndarray, base_q: np.ndarray, ee_pos: np.ndarray, ee_q: np.ndarray) -> np.ndarray:
    """Return (R_b^T (p_e - p_b), conjugate(q_b) * q_e) with scalar-first quaternions."""
    if np.linalg.norm(ee_q) < 1e-8:
        raise ValueError("ee_quat must be nonzero.")
    w, v = base_q[0], -base_q[1:]
    delta = ee_pos - base_pos
    pos = delta + 2 * np.cross(v, np.cross(v, delta) + w * delta)
    scalar = w * ee_q[0] - np.dot(v, ee_q[1:])
    vector = w * ee_q[1:] + ee_q[0] * v + np.cross(v, ee_q[1:])
    relative = np.concatenate([[scalar], vector])
    relative /= np.linalg.norm(relative)
    if relative[np.flatnonzero(np.abs(relative) > 1e-8)[0]] < 0:
        relative *= -1
    return np.concatenate([pos, relative])
