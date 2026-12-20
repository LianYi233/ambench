# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""WholeBody D motion diagnostics from one 120 Hz energy-budget rollout."""

from __future__ import annotations

import numpy as np
from wb_b_plans import HZ


class Motion:
    """Track motion starting at the admitted reset and events from pre-reset diagnostics."""

    def __init__(self, initial_obs: dict) -> None:
        self.velocities = [_velocities(initial_obs)]
        self.first_contact_s: float | None = None
        self.first_pickup_s: float | None = None
        self.contact_distance_mm: float | None = None

    def sample(self, obs: dict, diagnostics: dict) -> None:
        """Retain terminal events but never measure motion across the simulator's auto-reset."""
        if self.first_pickup_s is None and diagnostics["pickup_verified"]:
            self.first_pickup_s = float(diagnostics["time_s"])
        if self.first_contact_s is None and np.float32(max(diagnostics["gripper_contact_force_n"])) > np.float32(0.05):
            self.first_contact_s = float(diagnostics["time_s"])
            if not diagnostics["terminal"]:
                # Both origins are in the environment-local frame. This is not fingertip clearance.
                state = obs["policy"][0]
                offset = state["ee_pos"] - state["lemon_pos"]
                if hasattr(offset, "detach"):
                    offset = offset.detach().cpu().numpy()
                if np.isfinite(offset).all():
                    self.contact_distance_mm = float(np.linalg.norm(offset)) * 1000
        if not diagnostics["terminal"]:
            self.velocities.append(_velocities(obs))

    def summary(self) -> dict:
        """Use the same per-step vector differences as C, including the first transition."""
        delta = np.diff(np.stack(self.velocities), axis=0)
        prefix = 3 * HZ
        return {
            "first_contact_s": self.first_contact_s,
            "first_contact_ee_to_lemon_root_mm": self.contact_distance_mm,
            "first_pickup_s": self.first_pickup_s,
            "motion": {
                "steps": len(delta),
                **_p95(delta),
                "first_3s": _p95(delta[:prefix]) if len(delta) >= prefix else None,
            },
        }


def _velocities(obs: dict) -> np.ndarray:
    state = obs["policy"][0]
    vectors = (state["base_lin_vel"], state["ee_lin_vel"], state["arm_joint_vel"])
    # Snapshot mutable sensor buffers with a single device-to-host copy per step.
    if hasattr(vectors[0], "detach"):
        import torch

        values = torch.cat(vectors).detach().cpu().numpy()
    else:
        values = np.concatenate(vectors)
    if values.shape != (10,) or not np.isfinite(values).all():
        raise ValueError("Expected finite 3D base, 3D end-effector and four joint velocities.")
    return values


def _p95(delta: np.ndarray) -> dict[str, float | None]:
    keys = ("base_dv_p95_mm_s", "ee_dv_p95_mm_s", "joint_dv_p95_rad_s")
    return {
        key: float(np.percentile(np.linalg.norm(part, axis=1), 95)) * scale if len(part) else None
        for key, part, scale in zip(keys, np.split(delta, (3, 6), axis=1), (1000, 1000, 1), strict=True)
    }
