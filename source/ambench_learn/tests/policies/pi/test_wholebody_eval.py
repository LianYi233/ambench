# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the direct FA-Hexa policy boundary without starting Isaac Sim."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ambench.flight_state import (
    FLIGHT_STATE_DIMS,
    FLIGHT_STATE_FRAME,
    WHOLEBODY_ACTION_FIELDS,
    WHOLEBODY_STATE_FIELDS,
)
from ambench_learn.data.action_semantics import BASE_JOINT_ABSOLUTE, EE_ABSOLUTE
from ambench_learn.policies.pi.eval_utils import (
    build_openpi_example,
    expand_policy_actions,
    validate_openpi_state_metadata,
)


def test_wholebody_server_requires_matching_state_and_action_contract() -> None:
    metadata = {
        "flight_aware": True,
        "force_aware": False,
        "flight_state_fields": list(FLIGHT_STATE_DIMS),
        "flight_state_frame": FLIGHT_STATE_FRAME,
        "input_variant": "wholebody",
        "state_dim": 25,
        "state_fields": list(WHOLEBODY_STATE_FIELDS),
        "physical_action_dim": 12,
        "physical_action_fields": list(WHOLEBODY_ACTION_FIELDS),
        "action_representation": "base_joint_relative",
    }
    validate_openpi_state_metadata(metadata, flight_aware=True, wholebody=True)
    with pytest.raises(ValueError, match="--wholebody"):
        validate_openpi_state_metadata(metadata, flight_aware=True)
    for name, wrong in (
        ("state_dim", 21),
        ("input_variant", "ee-flight"),
        ("action_representation", "ee_local_relative"),
        ("physical_action_dim", 8),
        ("state_fields", list(reversed(WHOLEBODY_STATE_FIELDS))),
        ("physical_action_fields", list(reversed(WHOLEBODY_ACTION_FIELDS))),
    ):
        with pytest.raises(ValueError, match=name):
            validate_openpi_state_metadata({**metadata, name: wrong}, flight_aware=True, wholebody=True)


def test_wholebody_sends_measured_arm_ee_and_flight_state_with_wrist_camera_only() -> None:
    camera = SimpleNamespace(data=SimpleNamespace(output={"rgb": torch.zeros(1, 8, 8, 3)}))
    env = SimpleNamespace(unwrapped=SimpleNamespace(ee_camera=camera, base_camera=camera))
    state = {
        "ee_pos": torch.tensor([1.0, 2.0, 3.0]),
        "ee_quat": torch.tensor([1.0, 0.0, 0.0, 0.0]),
        "gripper_width": torch.tensor([0.04]),
        "base_pos": torch.tensor([0.7, 2.0, 2.7]),
        "base_quat": torch.tensor([1.0, 0.0, 0.0, 0.0]),
        "base_lin_vel": torch.tensor([0.1, 0.2, 0.3]),
        "base_ang_vel": torch.tensor([0.4, 0.5, 0.6]),
        "arm_joint_pos": torch.tensor([0.2, 0.1, 0.3, -0.5]),
    }
    kwargs = {"env_index": 0, "prompt": "pick", "flight_aware": True, "wholebody": True}
    example = build_openpi_example({"policy": [state]}, env, action_semantics=BASE_JOINT_ABSOLUTE, **kwargs)
    for key, value in state.items():
        np.testing.assert_array_equal(example["am_bench/" + key], value.numpy())
    assert "am_bench/ee_image" in example and "am_bench/base_image" not in example
    with pytest.raises(ValueError):
        build_openpi_example({"policy": [state]}, env, action_semantics=EE_ABSOLUTE, **kwargs)
    del state["arm_joint_pos"]
    with pytest.raises(KeyError, match="arm_joint_pos"):
        build_openpi_example({"policy": [state]}, env, action_semantics=BASE_JOINT_ABSOLUTE, **kwargs)


def test_wholebody_interpolation_uses_local_anchor_after_initialization_hold() -> None:
    previous = torch.tensor([[1.0, 0.2, 0.8, 1.0, 0, 0, 0, 0, 0, 0, 0, -1]])
    env = SimpleNamespace(
        action_space=SimpleNamespace(shape=(12,)),
        unwrapped=SimpleNamespace(
            actions=previous,
            device="cpu",
            scene=SimpleNamespace(env_origins=torch.tensor([[5.0, 5.0, 0.0]])),
            is_first_step=torch.tensor([False]),
        ),
    )
    command = np.array([[1.06, 0.2, 0.8, -1, 0, 0, 0, 0.12, 0.24, 0, 0, 1]], dtype=np.float32)
    plan = expand_policy_actions(
        command, env, action_semantics=BASE_JOINT_ABSOLUTE, n_action_steps=1, action_execution_stride=6
    )
    assert len(plan) == 6
    torch.testing.assert_close(plan[0][:3], torch.tensor([1.01, 0.2, 0.8]))
    torch.testing.assert_close(plan[0][7:9], torch.tensor([0.02, 0.04]))
    torch.testing.assert_close(plan[-1][3:7], torch.tensor([1.0, 0, 0, 0]))
    np.testing.assert_allclose(plan[-1][7:].numpy(), command[0, 7:])
