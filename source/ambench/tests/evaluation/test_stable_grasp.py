# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

import math

import torch

from ambench.evaluation.stable_grasp import update_stable_grasp


def test_stable_grasp_requires_consecutive_samples_and_latches():
    dt = 1.0 / 120.0
    required = math.ceil(0.3 / dt)
    steps = torch.zeros(3, dtype=torch.long)
    reference = torch.zeros(3, 3)
    relative = torch.tensor([[0.05, 0.0, 0.0]] * 3)
    confirmed = torch.zeros(3, dtype=torch.bool)

    for t in range(required + 1):
        # Env 0 holds continuously; env 1 loses the fruit; env 2 is interrupted.
        candidate = torch.tensor([t < required, t < 5, t != 20])
        steps, reference = update_stable_grasp(candidate, relative, steps, reference)
        confirmed |= steps >= required
        if t < required - 1:
            assert not confirmed.any()

    assert confirmed.tolist() == [True, False, False]
    assert steps[0].item() == 0  # Opening at release does not undo confirmation.


def test_stable_grasp_resets_on_relative_position_drift():
    steps = torch.zeros(2, dtype=torch.long)
    reference = torch.zeros(2, 3)
    relative = torch.tensor([[0.05, 0.0, 0.0]] * 2)
    candidate = torch.ones(2, dtype=torch.bool)

    for _ in range(10):
        steps, reference = update_stable_grasp(candidate, relative, steps, reference)

    relative[0, 2] += 0.03  # Falling fruit, still within the coarse distance threshold.
    relative[1, 2] += 0.01  # Small motion within tolerance.
    steps, reference = update_stable_grasp(candidate, relative, steps, reference)
    assert steps.tolist() == [0, 11]
