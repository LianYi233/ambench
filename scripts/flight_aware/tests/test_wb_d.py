# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise paired inference across many replans and independent trial resets."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wb_c_noise as paired
from test_wb_b import _metadata, runtime  # noqa: F401
from wb_c_plans import make_block

import wb_d


@pytest.mark.parametrize("variant", ["D0", "D1", "D2"])
def test_online_plans_and_reset(runtime, variant):
    import torch

    from ambench_learn.data.action_semantics import BASE_JOINT_ABSOLUTE
    from ambench_learn.policies.pi.eval_utils import build_openpi_example, expand_policy_actions

    env, app, _ = runtime
    server = {**_metadata(), "paired_noise_protocol": paired.PROTOCOL}
    wb_d.validate_server(server, "/model/10000")
    with pytest.raises(ValueError, match="serve-c"):
        wb_d.validate_server(_metadata(), "/model/10000")

    def infer(example, *, noise):
        pred = np.zeros((50, 12), dtype=np.float32)
        pred[:, 0] = example["am_bench/base_pos"][0] + np.arange(50) ** 2 / 10000 + noise[:, 0] / 1000
        pred[:, 3] = 1
        pred[:, 7:] = noise[:, 7:12] / 100
        return {"actions": pred}

    policy = paired.PairedPolicy(SimpleNamespace(infer=infer))
    for seed in (2100, 2101):
        env.reset(seed)
        obs = env.step(torch.tensor([[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0.0]]))[0]
        trial = wb_d.Trial(variant, seed, obs)
        prev = None
        for k in range(4):
            example = build_openpi_example(
                obs,
                env,
                env_index=0,
                action_semantics=BASE_JOINT_ABSOLUTE,
                prompt="pick",
                flight_aware=True,
                wholebody=True,
            )
            prediction = trial.infer(policy, example, k * 150)["actions"]
            linear = expand_policy_actions(
                prediction, env, action_semantics=BASE_JOINT_ABSOLUTE, n_action_steps=25, action_execution_stride=6
            )
            expected = make_block(
                {"D0": "C0", "D1": "C1", "D2": "C3"}[variant], prediction, torch.stack(list(linear)).numpy(), prev
            )
            block = trial.apply(prediction, linear)
            np.testing.assert_array_equal(torch.stack(list(block)).numpy(), expected)
            for action in block:
                obs = env.step(action[None])[0]
            prev = prediction
        saved = trial.summary()
        assert saved["noise_sha256"] == [paired.digest(paired.draw_noise(seed, i)) for i in range(4)]
        assert saved["first_xyz_correction_mm"][0] == 0
        assert all((x > 0) == (variant == "D2") for x in saved["first_xyz_correction_mm"][1:])


def test_paired_acks_and_energy_at_terminal_contact():
    obs = {"policy": [dict(base_lin_vel=np.zeros(3), ee_lin_vel=np.zeros(3), arm_joint_vel=np.zeros(4))]}
    trial = wb_d.Trial("D2", 2101, obs)
    with pytest.raises(ValueError, match="acknowledgement"):
        trial.infer(SimpleNamespace(infer=lambda x: {}), {"am_bench/ee_image": np.zeros(1)}, 0)
    with pytest.raises(ValueError, match="replan"):
        trial.infer(None, {}, 1)
    trial.sample(
        {},
        dict(timestep=360, time_s=3, pickup_verified=False, terminal=True, gripper_contact_force_n=[1.0, 0]),
        dict(elapsed_s=[3.0], energy_used_j=[3000.0], rotor_energy_j=[2980.0]),
    )
    marks = trial.summary()["milestones"]
    assert set(marks) == {"first_contact", "first_3s"}
    assert marks["first_contact"]["rotor_energy_j"] == 2980
