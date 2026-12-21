# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Run the W scheduler, paired server and episode logging without Isaac or trained weights."""

import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ik_w as w
import wb_c_noise as paired


@dataclass
class Config:
    cost_weights: dict
    fix_base_position: tuple = (False,) * 3
    fix_base_orientation: tuple = (True,) * 3


def scene():
    ik = NS(config=Config({w.BASE: 6.0, "rest_arm": 0.1, "smoothness_base_ori": 0.1}), failure_count=0)
    limits = np.array([[[-1.0, 1.0]] * 4])
    env = NS(
        num_envs=1,
        control_pipeline=NS(ik_controller=ik),
        robot_io=NS(arm_joint_ids=[0, 1, 2, 3]),
        robot=NS(data=NS(soft_joint_pos_limits=limits)),
    )
    state = dict(
        base_pos=np.zeros(3),
        arm_joint_pos=np.zeros(4),
        ee_pos=np.zeros(3),
        base_lin_vel=np.zeros(3),
        ee_lin_vel=np.zeros(3),
        arm_joint_vel=np.zeros(4),
    )
    actions = np.zeros((50, 8), dtype=np.float32)
    actions[:, 3] = 1
    actions[:, 0] = np.arange(50) * 0.01
    actions[:, 7] = 1
    return ik, env, {"policy": [state]}, actions


def test_rule_inputs():
    ik, env, obs, actions = scene()
    assert w.planned_phase(actions, 24, 1) == "travel"
    actions[25:, 7] = -1
    assert w.planned_phase(actions, 24, 1) == "gripper"
    assert w.planned_phase(actions, 0, -1) == "gripper"
    actions[:, 0] = 0
    assert w.planned_phase(actions, 5, 1) == "precision"
    assert w.choose_target("W3", "travel", 0.8, 0.03) == w.choose_target("W3", "travel", 0.0, 0.5) < 0
    assert w.choose_target("W3", "gripper", 0.0, 0.2) > 0
    assert w.choose_target("W4", "precision", 0, 0.5) > 0 > w.choose_target("W4", "precision", 0, 0.02)
    assert w.choose_target("W4", "travel", 0.5, 0.3) > 0 > w.choose_target("W4", "travel", 0, 0.3)
    limits = env.robot.data.soft_joint_pos_limits[0]
    assert w.joint_margin(np.array([0, 0, 0, -0.9]), limits) == pytest.approx(0.05)
    assert w.joint_margin(np.array([0, 1.01, 0, 0]), limits) == 0
    with pytest.raises(ValueError):
        w.smoothness(np.nan)


@pytest.mark.parametrize("variant", w.RULES)
def test_closed_loop(variant, tmp_path):
    ik, env, obs, actions = scene()
    config, weights = ik.config, ik.config.cost_weights.copy()
    state = obs["policy"][0]
    state["base_lin_vel"][0] = 0.5
    observed = []

    def apply(cmd):
        assert cmd is commands
        cfg = ik.config
        assert (cfg is config) == (variant == "W0")
        assert cfg.cost_weights["rest_arm"] == cfg.cost_weights["smoothness_base_ori"] == 0.1
        observed.append((cfg.cost_weights[w.BASE], cfg.cost_weights.get(w.ARM, 0.1)))
        state["base_pos"][0] += 0.002
        state["arm_joint_pos"][0] += 0.001
        return (True,)

    def infer(x, *, noise):
        assert set(x) == {"am_bench/ee_image", "prompt"}
        return {"actions": actions}

    env.step = apply
    client = paired.PairedPolicy(NS(infer=infer))
    example = {"am_bench/ee_image": np.zeros((2, 2, 3)), "prompt": "pick"}
    trial = w.Trial(variant, 2300, obs, env, tmp_path)
    for i in range(367):
        if i % 150 == 0:
            trial.infer(client, example, i)
        commands = actions[(i // 6) % 25]
        assert trial.step(env, commands, obs, i) == (True,)
        assert ik.config is config and ik.config.cost_weights == weights
        terminal = i == 366
        if terminal:  # Don't integrate jumps across Isaac's auto-reset.
            state["base_pos"][0] = 1000
        trial.sample(
            obs,
            dict(
                terminal=terminal,
                timestep=i + 1,
                time_s=(i + 1) / 120,
                gripper_contact_force_n=[0, 0],
                pickup_verified=False,
            ),
            dict(elapsed_s=[(i + 1) / 120], rotor_energy_j=[1], energy_used_j=[2]),
        )
    record = json.loads(json.dumps(trial.summary(), allow_nan=False))
    assert record["initial_state"]["arm_joint_pos"] == [0] * 4
    assert record["noise_sha256"] == [paired.digest(paired.draw_noise(2300, i)) for i in range(3)]
    a = record["allocation"]
    assert a["steps"] == 367 and record["motion"]["steps"] == 366
    assert a["first_3s_base_path_m"] == pytest.approx(0.72)
    assert a["arm_path_rad"] == pytest.approx(0.366)
    assert a["base_path_m"] == pytest.approx(0.732)
    assert a["mean_base_weight"] == pytest.approx(np.mean(observed, axis=0)[0])
    assert a["mean_joint_weight"] == pytest.approx(np.mean(observed, axis=0)[1])
    rs = np.log(np.asarray(observed)[:, 0] / 6)
    assert np.max(np.abs(np.diff(rs))) <= 0.0250001
    if variant in w.FIXED:
        np.testing.assert_allclose(rs, w.FIXED[variant])
    else:
        assert rs[-1] == pytest.approx(-0.6 if variant == "W3" else 0.6, abs=1e-6)
    with (tmp_path / "ik_weights.csv").open() as stream:
        trace = list(csv.DictReader(stream))
    assert len(trace) == 62 and int(trace[-1]["end_step"]) == 367
    assert float(trace[-1]["r"]) == pytest.approx(rs[-1])
    second = w.Trial(variant, 2301, obs, env, tmp_path)
    assert second.r == w.FIXED.get(variant, 0) and not second.trace and not second.noise


@pytest.mark.parametrize("exception", [True, False])
def test_failed_ik_does_not_contaminate_next_reset(exception, tmp_path):
    ik, env, obs, actions = scene()
    original = ik.config

    def fail(cmd):
        assert ik.config is not original
        if exception:
            raise RuntimeError("interrupted")
        ik.failure_count += 1

    env.step = fail
    trial = w.Trial("W1", 2300, obs, env, tmp_path)
    trial.actions = actions
    with pytest.raises((RuntimeError, ValueError), match="interrupted|fell back"):
        trial.step(env, None, obs, 0)
    assert ik.config is original
    assert trial.summary()["allocation"]["steps"] == 0
    assert not (tmp_path / "ik_weights.csv").exists()


@pytest.mark.parametrize("problem", ["limits", "envs", "controller", "weights", "variant"])
def test_requirements(problem, tmp_path):
    ik, env, obs, _ = scene()
    if problem == "envs":
        env.num_envs = 2
    if problem == "limits":
        env.robot.data.soft_joint_pos_limits[0, 1, 1] = np.nan
    if problem == "controller":
        env.control_pipeline.ik_controller = None
    if problem == "weights":
        ik.config.cost_weights[w.BASE] = 1
    with pytest.raises(ValueError):
        w.Trial("X" if problem == "variant" else "W4", 2300, obs, env, tmp_path)


@pytest.mark.parametrize("problem", ["shape", "nan", "quat", "ack"])
def test_bad_policy_response(problem, tmp_path):
    _, env, obs, actions = scene()
    trial = w.Trial("W0", 2300, obs, env, tmp_path)
    if problem == "quat":
        actions[5, 3:7] = 0
    if problem == "shape":
        actions = np.zeros((50, 12))
    if problem == "nan":
        actions[0, 0] = np.nan

    def infer(x):
        ack = paired.digest(x[paired.NOISE_KEY])
        return {"actions": actions, paired.ACK_KEY: "wrong" if problem == "ack" else ack}

    with pytest.raises(ValueError, match="quaternion|EE actions|acknowledgement"):
        trial.infer(NS(infer=infer), {"am_bench/ee_image": np.zeros(1)}, 0)
