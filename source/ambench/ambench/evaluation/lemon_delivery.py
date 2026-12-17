# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Measured fruit delivery checks, independent of the simulator lifecycle."""

from __future__ import annotations

import torch


def update_pickup_evidence(
    previous: torch.Tensor,
    grasped_and_detached: torch.Tensor,
    pose_valid: torch.Tensor,
    in_bin: torch.Tensor,
    forces: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """Latch target-specific bilateral contact outside the bin after co-motion evidence."""
    bilateral = torch.isfinite(forces).all(dim=-1) & (forces > threshold).all(dim=-1)
    return previous | (pose_valid & ~in_bin & grasped_and_detached & bilateral)


def update_lemon_delivery(
    lemon_min_container: torch.Tensor,
    lemon_max_container: torch.Tensor,
    contact_force_n: torch.Tensor,
    previous_steps: torch.Tensor,
    goal_min: torch.Tensor,
    goal_max: torch.Tensor,
    pose_valid: torch.Tensor,
    *,
    required_steps: int,
    pickup_verified: torch.Tensor | None = None,
    release_force_threshold_n: float,
    geometry_tolerance_m: float = 0.002,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Require in-bin geometry center and measured release in consecutive samples.

    Fruit bounds use the container frame in meters. Contact magnitudes are the two
    finger forces filtered to the target lemon, in newtons. Invalid readings
    fail closed. The return values are the updated sample count, in-bin flag,
    released flag, and confirmed delivery flag. The fruit center must be inside
    the side walls and above the floor, and its upper bound below the rim. The
    lower bounding-box corners are not a floor test: they can lie below the
    actual surface of a rotated rounded fruit. In-bin and release remain physical diagnostics.
    When the caller provides pickup history, only subsequent samples count
    toward task completion. No minimum release width is required.
    """
    center = (lemon_min_container + lemon_max_container) * 0.5
    in_bin = (
        pose_valid
        & torch.isfinite(lemon_min_container).all(dim=-1)
        & torch.isfinite(lemon_max_container).all(dim=-1)
        & (lemon_min_container <= lemon_max_container).all(dim=-1)
        & (center >= goal_min - geometry_tolerance_m).all(dim=-1)
        & (center <= goal_max + geometry_tolerance_m).all(dim=-1)
        & (lemon_max_container[:, 2] <= goal_max[2] + geometry_tolerance_m)
    )
    released = (
        torch.isfinite(contact_force_n).all(dim=-1)
        & (contact_force_n >= 0.0).all(dim=-1)
        & (contact_force_n <= release_force_threshold_n).all(dim=-1)
    )
    candidate = in_bin & released
    if pickup_verified is not None:
        candidate = candidate & pickup_verified
    steps = torch.where(candidate, previous_steps + 1, torch.zeros_like(previous_steps))
    return steps, in_bin, released, steps >= required_steps
