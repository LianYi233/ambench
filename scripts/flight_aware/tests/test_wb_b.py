# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the real reset, expansion and replay with a CPU test double for physics and inference."""

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wb_b as b


def _sample() -> tuple[np.ndarray, np.ndarray]:
    predictions = np.zeros((3, 50, 12), dtype=np.float32)
    predictions[:, :, 3] = -1
    predictions[:, :, 0] = np.arange(150).reshape(3, 50)
    goals = np.concatenate([predictions[0, :25], predictions[1, :25], predictions[2, :10]])
    linear = goals.repeat(6, axis=0)
    linear[:, 3] = 1
    return predictions, linear


def test_check_replanned_targets_and_quaternion_sign() -> None:
    chunks, commands = _sample()
    b.check_frozen(chunks, commands)
    commands[155, 0] = chunks[0, 25, 0]
    with pytest.raises(ValueError, match="endpoints"):
        b.check_frozen(chunks, commands)


@pytest.mark.parametrize("field", ["shape", "nan", "zero_quat"])
def test_bad_model_output(field: str) -> None:
    chunk = _sample()[0][0]
    if field == "shape":
        chunk = chunk[:, :8]
    elif field == "nan":
        chunk[-1, 1] = np.nan
    else:
        chunk[0, 3:7] = 0
    with pytest.raises(ValueError):
        b._check_prediction(chunk)


def _metadata() -> dict:
    from ambench.flight_state import (
        FLIGHT_STATE_DIMS,
        FLIGHT_STATE_FRAME,
        WHOLEBODY_ACTION_FIELDS,
        WHOLEBODY_STATE_FIELDS,
    )

    return dict(
        input_variant="wholebody",
        flight_aware=True,
        force_aware=False,
        state_dim=25,
        physical_action_dim=12,
        action_representation="base_joint_relative",
        flight_state_fields=list(FLIGHT_STATE_DIMS),
        flight_state_frame=FLIGHT_STATE_FRAME,
        state_fields=list(WHOLEBODY_STATE_FIELDS),
        physical_action_fields=list(WHOLEBODY_ACTION_FIELDS),
        checkpoint="/model/10000",
        serve_seed=2000,
        dataset_id=b.DATASET,
    )


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> tuple:
    torch = pytest.importorskip("torch")
    pytest.importorskip("lerobot.datasets.lerobot_dataset")
    from ambench_learn.data import action_semantics

    class Env:
        dt, num_envs, device = 1 / 120, 1, "cpu"
        base_link_idx, ee_link_idx = 0, 1
        action_space = NS(shape=(1, 12))
        sim = NS(is_stopped=lambda: False)
        scene = NS(env_origins=torch.tensor([[0.25, 0.0, 0.0]]))
        arm_targets = torch.zeros(1, 4)
        gripper_targets = torch.zeros(1, 2)
        robot_io = NS(compute_gripper_targets=lambda x: x[:, None].expand(-1, 2))
        ee_camera = NS(data=NS(output={"rgb": torch.zeros(1, 8, 8, 3)}))
        contact = False

        def __init__(self):
            self.unwrapped = self
            self.battery = NS(
                snapshot=lambda: {
                    "rotor_energy_j": torch.tensor([self.t * 8.0]),
                    "energy_used_wh": torch.tensor([self.t / 450]),
                }
            )

        def reset(self, seed):
            self.t = 0
            links = torch.zeros(1, 2, 13)
            links[:, :, 3] = 1
            self.robot = NS(data=NS(body_link_state_w=links))
            self.lemon_object = NS(data=NS(root_pos_w=torch.tensor([[1.0, float(seed % 10), 1.0]])))
            self.lime_objects = []
            self.container = NS(data=NS(root_pos_w=torch.zeros(1, 3)))

        def begin_validated_rollout(self):
            assert self.t == 60
            self.t = 0

        def step(self, action):
            self.t += 1
            self.actions = action.clone()
            a = action[0]
            state = {key: torch.zeros(3) for key in b.sim.FIELDS}
            state.update(
                base_pos=a[:3],
                base_quat=a[3:7],
                ee_pos=a[:3] + a[7:10],
                ee_quat=a[3:7],
                arm_joint_pos=a[7:11],
                arm_joint_vel=torch.zeros(4),
                gripper_width=a[11:],
                gripper_contact_force_n=torch.zeros(2),
            )
            done = torch.tensor([False])
            diag = dict(
                lemon_pos_w=self.lemon_object.data.root_pos_w,
                pose_valid=~done,
                lemon_in_bin=done,
                gripper_contact_force_n=torch.ones(1, 2) if self.contact else torch.zeros(1, 2),
            )
            return {"policy": [state]}, None, done, done, {"task_diagnostics": diag, "battery": self.battery.snapshot()}

    env = Env()
    calls = []

    def infer(example):
        assert "am_bench/ee_image" in example and "am_bench/base_image" not in example
        calls.append((env.t, example["am_bench/base_pos"].copy()))
        pred = _sample()[0][0].copy()
        pred[:, 0] = np.arange(50) ** 2 / 10000 + len(calls) * 0.01
        pred[:, 7] = np.arange(50) ** 2 / 5000
        return {"actions": pred}

    client = NS(infer=infer, get_server_metadata=_metadata)
    ws = NS(WebsocketClientPolicy=lambda **kwargs: client)
    monkeypatch.setitem(sys.modules, "openpi_client.websocket_client_policy", ws)
    monkeypatch.setattr(
        action_semantics, "resolve_eval_action_semantics", lambda _: action_semantics.BASE_JOINT_ABSOLUTE
    )
    return env, NS(is_running=lambda: True, is_exiting=lambda: False), calls


def test_capture_reset_replay_and_reuse(runtime: tuple, tmp_path: Path) -> None:
    env, app, calls = runtime
    args = argparse.Namespace(output_dir=tmp_path, expected_checkpoint="/model/10000", from_capture=None)
    b.compare(env, app, args)
    assert [t for t, _ in calls] == [0, 150, 300] * 3
    assert calls[1][1][0] == pytest.approx(0.0676)
    assert len(b.read_jsonl(tmp_path / "initialization.jsonl")) == 15
    assert b.read_json(tmp_path / "medians.json")["scene_count"] == 3
    with (tmp_path / "trace.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 4320
    second = tmp_path / "second"
    second.mkdir()
    args.from_capture, args.output_dir = tmp_path, second
    b.compare(env, app, args)
    assert len(calls) == 9
    for path in ("trace.csv", "summary.csv", "phases.csv", "medians.json"):
        assert (second / path).read_bytes() == (tmp_path / path).read_bytes()
    with (tmp_path / f"frozen-{b.SEEDS[0]}.npz").open("ab") as f:
        f.write(b"tampering")
    with pytest.raises(ValueError, match="digest"):
        b.load_cases(tmp_path, tmp_path)


@pytest.mark.parametrize("key", ["dataset_id", "checkpoint", "serve_seed", "state_dim", "physical_action_dim"])
def test_mismatched_service(runtime: tuple, key: str) -> None:
    with pytest.raises(ValueError, match=key):
        b.check_server({**_metadata(), key: "wrong"}, "/model/10000")


def test_unexpected_contact_aborts_capture(runtime: tuple, tmp_path: Path) -> None:
    env, app, calls = runtime
    original = env.begin_validated_rollout

    def contact_after_hold():
        original()
        env.contact = True

    env.begin_validated_rollout = contact_after_hold
    with pytest.raises(RuntimeError, match="contact step"):
        b.compare(
            env, app, argparse.Namespace(output_dir=tmp_path, expected_checkpoint="/model/10000", from_capture=None)
        )
    assert len(calls) == 1 and not (tmp_path / "capture.json").exists()
