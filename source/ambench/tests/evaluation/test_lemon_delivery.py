# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Physical delivery checks do not use gripper width or an earlier grasp latch."""

import math

import torch

from ambench.evaluation.lemon_delivery import update_lemon_delivery


def check_delivery(
    minimum: list[list[float]],
    maximum: list[list[float]],
    contacts: list[list[float]],
    steps: torch.Tensor,
    *,
    valid: list[bool] | None = None,
    required: int = 37,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    count = len(minimum)
    return update_lemon_delivery(
        torch.tensor(minimum, dtype=torch.float32),
        torch.tensor(maximum, dtype=torch.float32),
        torch.tensor(contacts, dtype=torch.float32),
        steps,
        torch.tensor([-0.195, -0.145, 0.0]),
        torch.tensor([0.195, 0.145, 0.17]),
        torch.ones(count, dtype=torch.bool) if valid is None else torch.tensor(valid),
        required_steps=required,
        release_force_threshold_n=0.05,
        geometry_tolerance_m=0.002,
    )


def test_delivery_requires_a_full_measured_confirmation_window():
    dt = 1.0 / 120.0
    required = math.ceil(0.3 / dt) + 1
    steps = torch.zeros(1, dtype=torch.long)
    for sample in range(required):
        steps, in_bin, released, confirmed = check_delivery(
            [[-0.03, -0.02, 0.01]], [[0.03, 0.02, 0.10]], [[0.0, 0.0]], steps, required=required
        )
        assert in_bin.item() and released.item()
        assert confirmed.item() == (sample * dt >= 0.3)


def test_center_outside_walls_or_upper_extent_above_rim_is_rejected():
    minimum = [[-0.02, -0.02, 0.03], [0.18, -0.02, 0.03], [-0.02, -0.02, 0.13]]
    maximum = [[0.02, 0.02, 0.10], [0.24, 0.02, 0.10], [0.02, 0.02, 0.19]]
    _, in_bin, released, confirmed = check_delivery(
        minimum, maximum, [[0.0, 0.0]] * 3, torch.zeros(3, dtype=torch.long), required=1
    )
    assert in_bin.tolist() == [True, False, False]
    assert released.tolist() == [True, True, True]
    assert confirmed.tolist() == [True, False, False]


def test_contact_on_either_finger_prevents_confirmed_release():
    _, in_bin, released, confirmed = check_delivery(
        [[-0.02, -0.02, 0.01]] * 4,
        [[0.02, 0.02, 0.10]] * 4,
        [[2.0, 0.0], [0.0, 2.0], [2.0, 2.0], [0.0, 0.0]],
        torch.full((4,), 50, dtype=torch.long),
    )
    assert in_bin.all()
    assert released.tolist() == [False, False, False, True]
    assert confirmed.tolist() == [False, False, False, True]


def test_confirmation_restarts_after_either_geometry_or_contact_interruption():
    steps = torch.full((3,), 36, dtype=torch.long)
    minimum = [[-0.02, -0.02, 0.01], [-0.02, -0.02, 0.30], [-0.02, -0.02, 0.01]]
    maximum = [[0.02, 0.02, 0.10], [0.02, 0.02, 0.40], [0.02, 0.02, 0.10]]
    steps, _, _, confirmed = check_delivery(minimum, maximum, [[0.1, 0.0], [0.0, 0.0], [0.0, 0.0]], steps)
    assert steps.tolist() == [0, 0, 37]
    assert confirmed.tolist() == [False, False, True]
    steps, _, _, confirmed = check_delivery(
        [[-0.02, -0.02, 0.01]] * 3, [[0.02, 0.02, 0.10]] * 3, [[0.0, 0.0]] * 3, steps
    )
    assert steps.tolist() == [1, 1, 38]
    assert confirmed.tolist() == [False, False, True]


def test_invalid_pose_force_or_bounds_cannot_look_like_release():
    minimum = [[-0.02, -0.02, 0.01]] * 5
    maximum = [[0.02, 0.02, 0.10]] * 5
    minimum[3] = [float("nan"), 0.0, 0.01]
    minimum[4] = [0.04, -0.02, 0.01]
    steps, _, _, confirmed = check_delivery(
        minimum,
        maximum,
        [[float("nan"), 0.0], [-1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        torch.full((5,), 50, dtype=torch.long),
        valid=[True, True, False, True, True],
    )
    assert steps.tolist() == [0, 0, 0, 0, 0]
    assert not confirmed.any()


def test_fruit_below_container_or_above_rim_is_rejected():
    _, in_bin, _, confirmed = check_delivery(
        [[-0.02, -0.02, -0.07], [-0.02, -0.02, 0.20]],
        [[0.02, 0.02, -0.01], [0.02, 0.02, 0.28]],
        [[0.0, 0.0]] * 2,
        torch.full((2,), 50, dtype=torch.long),
    )
    assert not in_bin.any()
    assert not confirmed.any()


def test_rounded_fruit_on_floor_is_not_rejected_by_empty_bounding_box_corners():
    _, in_bin, _, confirmed = check_delivery(
        [[-0.04, -0.03, -0.01]],
        [[0.04, 0.03, 0.10]],
        [[0.0, 0.0]],
        torch.full((1,), 50, dtype=torch.long),
    )
    assert in_bin.item()
    assert confirmed.item()
