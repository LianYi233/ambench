# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Continuous grasp confirmation from gripper-local fruit positions."""

import torch


def update_stable_grasp(
    candidate: torch.Tensor,
    relative_pos: torch.Tensor,
    steps: torch.Tensor,
    reference_pos: torch.Tensor,
    *,
    max_drift_m: float = 0.02,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Count consecutive valid samples; restart after separation or excessive drift."""
    start = candidate & (steps == 0)
    reference_pos = torch.where(start.unsqueeze(-1), relative_pos, reference_pos)
    drift = torch.linalg.vector_norm(relative_pos - reference_pos, dim=-1)
    stable = candidate & (drift <= max_drift_m)
    steps = torch.where(stable, steps + 1, 0)
    return steps, reference_pos
