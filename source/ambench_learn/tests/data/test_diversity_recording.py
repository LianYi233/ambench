# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise collection ordering and terminal accounting without Isaac or Torch.

The fake simulator deliberately keeps velocity-write observations stale and
returns a reset state at termination. It does not model task physics or claim
that the expert succeeds on the real robot.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[4]
SOURCE = REPO / "source/ambench/ambench"


def _load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, SOURCE / relative)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


PROTOCOL = _load("diversity_recording_protocol", "diversity_protocol.py")
ENERGY = _load("diversity_recording_energy", "energy_logging.py")


class Tensor(np.ndarray):
    """Only the tensor operations used by the collector boundary."""

    def __new__(cls, value, dtype=float):
        return np.asarray(value, dtype=dtype).view(cls)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)

    def clone(self):
        return self.copy()

    def unsqueeze(self, axis):
        return np.expand_dims(self, axis)


def battery_snapshot(step: int) -> dict:
    values = {name: Tensor([0.0]) for name in ENERGY.ENERGY_METRICS}
    values.update(
        elapsed_s=Tensor([step / 120]),
        energy_used_j=Tensor([2.0 * step]),
        energy_used_wh=Tensor([2.0 * step / 3600]),
        power_w=Tensor([240.0]),
        remaining_wh=Tensor([100.0 - 2.0 * step / 3600]),
        soc=Tensor([1.0 - 2.0 * step / 360000]),
    )
    return values


class FakeEnv:
    def __init__(self, **options):
        self.options = options
        self.unwrapped = self
        self.num_envs = 1
        self.step_dt = 1 / 120
        self.device = "cpu"
        self._enable_gripper_contacts = True
        self._strict_success = True
        self.base_link_idx = 0
        self.cfg = SimpleNamespace(
            robot_profile=SimpleNamespace(robot=SimpleNamespace(robot_id="fa_hexa")),
            episode_length_s=35.0,
        )
        self.scene = SimpleNamespace(env_origins=Tensor([[10.0, 20.0, 0.0]]))
        self.sim = SimpleNamespace(is_stopped=lambda: False)
        self.battery = SimpleNamespace(snapshot=lambda: battery_snapshot(self.current_step))
        self.robot = SimpleNamespace(
            data=SimpleNamespace(root_link_state_w=Tensor([[0.0] * 13])),
            body_names=["base_link"],
            write_root_link_velocity_to_sim=self._write_velocity,
        )
        self.lime_objects = [SimpleNamespace(data=SimpleNamespace(root_pos_w=Tensor([[11.9, 20.2, 1.2]])))]
        self.trial = -1
        self.current_step = 0
        self.events = []
        self.reset_seeds = []
        self.pending_velocity = None
        self.current_observation = None
        self.generated_waypoints = []

    def reset(self, seed):
        self.trial += 1
        self.current_step = 0
        self.pending_velocity = None
        self.reset_seeds.append(seed)
        self.events.append(("reset", self.trial, seed))
        # Deliberately consume a different amount of scene RNG between cases.
        np.random.seed(seed)
        np.random.uniform(size=1 + self.trial)
        self.layout = (seed % 100) * 0.001
        if self.trial == self.options.get("mismatched_geometry_trial"):
            self.layout += 0.1
        self._set_observation(Tensor([0.0] * 6))
        return {"policy": [self.current_observation]}, {}

    def _set_observation(self, velocity):
        position = Tensor([self.layout, 0.0, 1.0])
        self.current_observation = {
            "ee_pos": position + Tensor([0.3 + self.current_step * 0.01, 0.0, 0.0]),
            "ee_quat": Tensor([1.0, 0.0, 0.0, 0.0]),
            "base_pos": position,
            "base_quat": Tensor([1.0, 0.0, 0.0, 0.0]),
            "base_lin_vel": velocity[:3].clone(),
            "base_ang_vel": velocity[3:].clone(),
            "gripper_width": Tensor([0.05]),
            "gripper_contact_force_n": Tensor([2.0, 2.0]),
            "arm_joint_pos": Tensor([0.0] * 6),
            "arm_joint_vel": Tensor([0.0] * 6),
            "lemon_pos": Tensor([1.92, self.layout, 1.3]),
            "container_pos": Tensor([0.5, 0.5, 0.95]),
        }
        root = np.concatenate([position + self.scene.env_origins[0], [1.0, 0.0, 0.0, 0.0], velocity])
        self.robot.data.root_link_state_w = Tensor([root])

    def _get_observations(self):
        raise AssertionError("The collector must consume step-returned observations, not reread stale caches.")

    def _write_velocity(self, value, env_ids):
        assert env_ids.tolist() == [0]
        self.events.append(("impulse", self.trial, self.current_step, value[0].tolist()))
        self.pending_velocity = value[0].clone()
        # The observation and body-link cache intentionally remain unchanged.

    def step(self, action):
        self.events.append(("step", self.trial, self.current_step))
        self.current_step += 1
        terminal_impulse = self.pending_velocity is not None and self.trial == self.options.get(
            "terminal_impulse_trial"
        )
        previous = self.current_observation
        velocity = (
            self.pending_velocity
            if self.pending_velocity is not None
            else Tensor([*previous["base_lin_vel"], *previous["base_ang_vel"]])
        )
        self.pending_velocity = None
        self._set_observation(velocity * 0.5)
        done = self.current_step == 5 or terminal_impulse
        success = done and self.trial != self.options.get("timeout_trial")
        info = {
            "battery": battery_snapshot(self.current_step),
            "success_criteria": {
                "lemon_grasped_and_detached": Tensor(
                    [success and self.trial != self.options.get("missing_criterion_trial")], dtype=bool
                ),
                "lemon_delivered_released": Tensor([success], dtype=bool),
            },
        }
        returned = {"policy": [self.current_observation]}
        if done:
            reset_observation = dict(self.current_observation)
            reset_observation["ee_pos"] = Tensor([-999.0] * 3)
            returned = {"policy": [reset_observation], "battery": battery_snapshot(0)}
        return returned, None, Tensor([success], dtype=bool), Tensor([done and not success], dtype=bool), info


class FakePolicy:
    """Short action recipe so these tests isolate orchestration, not policy gates."""

    VIRTUAL = (550, 600, 650, 1570, 1620)

    def __init__(self, env, inject_noise):
        assert inject_noise is False
        self.env = env
        self.calls = 0
        self.failed = False
        self.failure_reason = None
        self.trajectory_generated = False
        self.diagnostics = {}
        self.waypoints = []

    def generate_trajectory(self, obs, env_id):
        value = float(np.random.uniform())
        self.env.generated_waypoints.append(value)
        self.waypoints = [SimpleNamespace(t=0, xyz=Tensor([value, 0.0, 1.0]), quat=Tensor([1.0, 0, 0, 0]), gripper=1)]

    def config_dict(self):
        return {"test_fixture": True}

    def summary(self):
        gates = ["approach", "close", "pull", "release"]
        if self.failed or self.env.trial == self.env.options.get("missing_gate_trial"):
            gates = gates[:2]
        return {"policy_calls": self.calls, "released_gates": gates}

    @property
    def nominal_step(self):
        return self.VIRTUAL[min(self.calls, 4)]

    def advance(self, obs, env_id):
        if self.env.trial == self.env.options.get("interrupt_trial") and self.calls == 2:
            raise KeyboardInterrupt("test interruption")
        current = obs["policy"][env_id]
        self.env.events.append(("policy", self.env.trial, self.calls, current["base_lin_vel"].tolist()))
        if self.env.trial == self.env.options.get("gate_timeout_trial") and self.calls == 2:
            self.failed = True
            self.failure_reason = "pull_gate_timeout"
        self.diagnostics = {
            "virtual_before": self.VIRTUAL[self.calls],
            "call_index": self.calls,
            "held": False,
            "stable": True,
        }
        gripper = (1, 1, -1, -1, 1)[self.calls]
        if self.env.trial == self.env.options.get("no_close_trial"):
            gripper = 1
        self.calls += 1
        return Tensor([[*current["ee_pos"], 1.0, 0.0, 0.0, 0.0, gripper]])


class FakeRecorder:
    def __init__(self, env):
        self.env = env
        self.save_failed_episodes = False
        self.successful_episode_count = 0
        self.frames = []
        self.saved = []
        self.finished = []

    def reset(self, ids):
        assert ids == [0]
        self.frames = []

    def add_step(self, observations, action):
        self.env.events.append(("record", self.env.trial, self.env.current_step))
        self.frames.append({key: value.tolist() for key, value in observations[0].items()})

    def finish_episode(self, env_id, success):
        assert env_id == 0
        self.finished.append((self.env.trial, success))
        if success:
            self.successful_episode_count += 1
            self.saved.append((self.env.trial, self.frames))
        self.frames = []


@pytest.fixture
def runtime(monkeypatch):
    torch = types.ModuleType("torch")
    torch.tensor = lambda value, dtype=float, device=None: Tensor(value, dtype=dtype)
    torch.long = np.int64
    torch.allclose = np.allclose
    torch.manual_seed = lambda seed: None
    torch.inference_mode = contextlib.nullcontext
    adaptive = types.ModuleType("ambench.policies.scripted.lemon_harvesting_adaptive")
    adaptive.LemonHarvestingAdaptivePolicy = FakePolicy
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "ambench.diversity_protocol", PROTOCOL)
    monkeypatch.setitem(sys.modules, "ambench.policies.scripted.lemon_harvesting_adaptive", adaptive)
    return _load("diversity_recording_runtime", "recording/lemon_diversity.py")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run(runtime, root, **options):
    env = FakeEnv(**options)
    recorder = FakeRecorder(env)
    energy = ENERGY.EnergyLog(root, model={"test_fixture": True})
    try:
        saved = runtime.run_lemon_diversity_collection(
            env, recorder, PROTOCOL.prepare_plan("pilot"), root, SimpleNamespace(is_running=lambda: True), energy
        )
    finally:
        energy.close()
    return env, recorder, energy, saved, read_rows(root / "diversity_trials.jsonl")


def test_prestate_record_then_impulse_then_physics_with_next_real_observation(runtime, tmp_path):
    env, recorder, energy, saved, rows = run(runtime, tmp_path)
    assert saved == len(rows) == 8
    events = env.events
    for index, event in enumerate(events):
        if event[0] != "impulse":
            continue
        _, trial, step, written = event
        assert events[index - 1] == ("record", trial, step)
        assert events[index - 2][:3] == ("policy", trial, step)
        assert events[index + 1] == ("step", trial, step)
        assert events[index + 2][:3] == ("policy", trial, step + 1)
        np.testing.assert_allclose(events[index + 2][3], np.asarray(written[:3]) * 0.5)
        np.testing.assert_allclose(
            rows[trial]["intervention"]["observed_next_linear_velocity_m_s"], events[index + 2][3]
        )
        assert rows[trial]["intervention"]["observed_next_time_s"] == pytest.approx((step + 1) / 120)
    assert sum(event[0] == "impulse" for event in events) == 6
    assert all(frame["ee_pos"][0] != -999 for _, frames in recorder.saved for frame in frames)
    assert all(row["battery"]["energy_used_j"] == 10 for row in rows)
    assert all(row["executed_steps"] == record["executed_steps"] == 5 for row, record in zip(rows, energy.records))


def test_one_attempt_per_plan_matches_geometry_and_reseeds_waypoints(runtime, tmp_path):
    env, _, _, _, rows = run(runtime, tmp_path)
    plan = PROTOCOL.prepare_plan("pilot")
    assert env.reset_seeds == [case["pair_seed"] for case in plan["trials"]]
    assert [row["trial_id"] for row in rows] == list(range(8))
    for start in (0, 4):
        assert len(set(env.generated_waypoints[start : start + 4])) == 1
        assert len({row["scene_signature"] for row in rows[start : start + 4]}) == 1
        assert len({row["waypoint_signature"] for row in rows[start : start + 4]}) == 1


@pytest.mark.parametrize("option", ["timeout_trial", "missing_criterion_trial", "missing_gate_trial", "no_close_trial"])
def test_failed_or_unverified_success_stays_out_of_training_without_retry(runtime, tmp_path, option):
    env, recorder, energy, saved, rows = run(runtime, tmp_path, **{option: 1})
    assert saved == 7 and len(rows) == len(env.reset_seeds) == 8
    assert rows[1]["completed"] and not rows[1]["success"]
    assert rows[1]["saved_episode_index"] is None
    assert [trial for trial, _ in recorder.saved] == [0, 2, 3, 4, 5, 6, 7]
    assert [row["saved_episode_index"] for row in rows] == [0, None, 1, 2, 3, 4, 5, 6]
    assert not energy.records[1]["success"] and energy.records[1]["battery"]["energy_used_j"] == 10


def test_terminal_impulse_does_not_use_auto_reset_observation_as_its_response(runtime, tmp_path):
    _, recorder, _, saved, rows = run(runtime, tmp_path, terminal_impulse_trial=1)
    assert saved == 7
    row = rows[1]
    assert row["task_success"] and not row["success"]
    assert row["intervention"]["applied"]
    assert row["intervention"]["observed_next_linear_velocity_m_s"] is None
    assert row["intervention"]["observed_next_time_s"] is None
    assert row["battery"]["energy_used_j"] == 2
    assert all(trial != 1 for trial, _ in recorder.saved)


def test_gate_failure_records_final_diagnostic_without_physics_or_training_frame(runtime, tmp_path):
    env, recorder, energy, saved, rows = run(runtime, tmp_path, gate_timeout_trial=2)
    assert saved == 7
    row = rows[2]
    assert row["completed"] and row["termination_reason"] == "pull_gate_timeout"
    assert row["executed_steps"] == energy.records[2]["executed_steps"] == 2
    feedback = [item for item in read_rows(tmp_path / "feedback_steps.jsonl") if item["trial_id"] == 2]
    assert len(feedback) == 3
    assert feedback[-1]["recorded_frame_index"] is None
    assert feedback[-1]["command_executed"] is False
    assert sum(event[:2] == ("step", 2) for event in env.events) == 2
    assert all(trial != 2 for trial, _ in recorder.saved)


def test_interrupt_preserves_partial_trial_energy_and_does_not_start_next_case(runtime, tmp_path):
    with pytest.raises(KeyboardInterrupt, match="test interruption"):
        run(runtime, tmp_path, interrupt_trial=2)
    rows = read_rows(tmp_path / "diversity_trials.jsonl")
    energy = read_rows(tmp_path / "energy_trials.jsonl")
    assert [row["trial_id"] for row in rows] == [0, 1, 2]
    assert len(energy) == 3
    assert rows[-1]["termination_reason"] == "interrupted"
    assert not rows[-1]["completed"] and rows[-1]["saved_episode_index"] is None
    assert rows[-1]["executed_steps"] == energy[-1]["executed_steps"] == 2
    assert energy[-1]["battery"]["energy_used_j"] == 4


def test_actual_geometry_mismatch_stops_before_collecting_the_invalid_pair(runtime, tmp_path):
    with pytest.raises(ValueError, match="different geometry or waypoints"):
        run(runtime, tmp_path, mismatched_geometry_trial=1)
    rows = read_rows(tmp_path / "diversity_trials.jsonl")
    assert len(rows) == 2
    assert rows[1]["termination_reason"] == "runtime_error"
    assert rows[1]["executed_steps"] == 0 and rows[1]["saved_episode_index"] is None
    assert rows[1]["battery"]["energy_used_j"] == 0
