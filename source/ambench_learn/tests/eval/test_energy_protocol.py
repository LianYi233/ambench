# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import ast
import collections
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ambench.energy_logging import EnergyLog, add_battery_args
from ambench.evaluation.success_criteria import SuccessCriteriaTracker
from ambench_learn.eval.protocol import (
    TaskDiagnosticsLog,
    add_energy_protocol_args,
    classify_step_outcome,
    mark_unfinished_rollouts,
    validate_energy_protocol_args,
)
from ambench_learn.eval.run import EvalRun, summarize_eval_rollouts

ROOT = Path(__file__).resolve().parents[4]


def energy_args(**overrides) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_battery_args(parser)
    add_energy_protocol_args(parser)
    args = parser.parse_args(["--battery", "--evaluation-protocol", "energy_budget"])
    args.task = "LemonHarvesting-Am-FAHexa-Abs-PID-Direct-v0"
    args.episode_length_s = None
    for name, value in overrides.items():
        setattr(args, name, value)
    return args


@pytest.mark.parametrize(
    "override,match",
    [
        ({"battery": False}, "requires --battery"),
        ({"episode_length_s": 30.0}, "no episode time limit"),
        ({"battery_initial_soc": 0.0}, "positive"),
        ({"battery_initial_soc": 1.1}, "at most 1"),
        ({"battery_idle_power_w": 0.0}, "positive"),
        ({"delivery_confirm_s": float("nan")}, "finite"),
        ({"release_force_threshold_n": -0.1}, "nonnegative"),
    ],
)
def test_energy_protocol_rejects_invalid_configuration(override, match) -> None:
    with pytest.raises(ValueError, match=match):
        validate_energy_protocol_args(energy_args(**override), {"AMBENCH_GRIPPER_CONTACTS": "1"})


def test_energy_protocol_requires_measured_contacts() -> None:
    with pytest.raises(ValueError, match="AMBENCH_GRIPPER_CONTACTS"):
        validate_energy_protocol_args(energy_args(), {})
    validate_energy_protocol_args(energy_args(), {"AMBENCH_GRIPPER_CONTACTS": "1"})


@pytest.mark.parametrize("task_success", [False, True])
def test_depletion_is_failure_including_same_step_success(task_success: bool) -> None:
    assert classify_step_outcome(
        terminated=True,
        truncated=False,
        task_success=task_success,
        battery_depleted=True,
        energy_budget=True,
    ) == (False, True, "battery_depleted")


def test_energy_protocol_rejects_unexpected_time_truncation() -> None:
    with pytest.raises(RuntimeError, match="unexpectedly truncated"):
        classify_step_outcome(
            terminated=False,
            truncated=True,
            task_success=False,
            battery_depleted=False,
            energy_budget=True,
        )


def test_energy_protocol_rejects_missing_task_success_metadata() -> None:
    with pytest.raises(ValueError, match="requires task_success"):
        classify_step_outcome(
            terminated=True, truncated=False, task_success=None, battery_depleted=True, energy_budget=True
        )


def test_legacy_termination_contract_is_preserved() -> None:
    assert classify_step_outcome(
        terminated=True,
        truncated=False,
        task_success=None,
        battery_depleted=None,
        energy_budget=False,
    ) == (True, True, "success")


def test_diagnostics_survive_auto_reset_mutation(tmp_path) -> None:
    log = TaskDiagnosticsLog(tmp_path / "diagnostics.jsonl")
    positions = torch.tensor([[1.0, 2.0, 3.0]])
    result = log.sample(
        rollout_idx=0,
        env_index=0,
        timestep=5,
        time_s=0.5,
        snapshot={"lemon_pos_w": positions},
        terminal=True,
        task_success=True,
        battery_depleted=False,
    )
    positions.zero_()
    log.close()
    assert result["lemon_pos_w"] == [1.0, 2.0, 3.0]
    assert json.loads(log.path.read_text())["lemon_pos_w"] == [1.0, 2.0, 3.0]


class FakeEnv:
    """Exercise runner behavior around a simulated same-step auto-reset."""

    def __init__(self, *, deplete: bool = False) -> None:
        self.unwrapped = self
        self.num_envs = 1
        self.device = "cpu"
        self.action_space = SimpleNamespace(shape=(1, 8))
        self.max_episode_length = 2
        self.deplete = deplete
        self.steps = 0
        self.battery = SimpleNamespace(snapshot=lambda: self.snapshot(0))

    @staticmethod
    def snapshot(step: int, *, depleted: bool = False) -> dict:
        energy_wh = 100.0 if depleted else float(step)
        remaining = 100.0 - energy_wh
        values = {
            "rotor_power_w": 3600.0,
            "arm_power_w": 0.0,
            "idle_power_w": 0.0,
            "power_w": 3600.0,
            "rotor_energy_j": 3600 * energy_wh,
            "arm_energy_j": 0.0,
            "idle_energy_j": 0.0,
            "energy_used_j": 3600 * energy_wh,
            "energy_used_wh": energy_wh,
            "remaining_wh": remaining,
            "soc": remaining / 100,
            "elapsed_s": float(step),
            "depleted": depleted,
        }
        return {key: torch.tensor([value]) for key, value in values.items()}

    def reset(self, **kwargs):
        self.steps = 0
        return {}, {}

    def step(self, actions):
        self.steps += 1
        terminal = self.steps == 5
        depleted = terminal and self.deplete
        success = terminal and not depleted
        info = {
            "battery": self.snapshot(self.steps, depleted=depleted),
            "task_success": torch.tensor([success]),
            "battery_depleted": torch.tensor([depleted]),
            "success_criteria": {"lemon_delivered_released": torch.tensor([success])},
            "task_diagnostics": {
                "lemon_in_bin": torch.tensor([success]),
                "lemon_pos_w": torch.tensor([[1.0, 2.0, 3.0]]),
            },
        }
        # Returned observations deliberately describe a reset state on termination.
        return (
            {"reset_observation": terminal},
            torch.tensor([0.0]),
            torch.tensor([terminal]),
            torch.tensor([False]),
            info,
        )


class FakeEvalRun:
    def __init__(self) -> None:
        self.tracking_enabled = False
        self.rollout_records = []

    def start_rollout(self, **kwargs) -> None:
        pass

    def print_progress(self, **kwargs) -> None:
        pass

    def print_rollout_finished(self, *args, **kwargs) -> None:
        pass

    def finish_rollout(self, rollout_idx, **kwargs):
        extra = kwargs.pop("extra")
        record = {"rollout_idx": rollout_idx, **kwargs, **extra}
        self.rollout_records.append(record)
        return record


def load_rollout_runner():
    """Load the actual loop without importing or starting Isaac Sim."""
    path = ROOT / "source/ambench_learn/ambench_learn/policies/pi/eval.py"
    module = ast.parse(path.read_text())
    function = next(
        node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "_run_rollout_batch"
    )
    isolated = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            function,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(isolated)
    namespace = {
        "collections": collections,
        "itertools": itertools,
        "torch": torch,
        "np": np,
        "RecordVideo": type("NoVideoWrapper", (), {}),
        # This fixture begins at the policy boundary. Initialization has its own simulator-free tests.
        "validated_reset": lambda env, app, semantics, batch, path: env.reset(seed=batch.seed)[0],
        "SuccessCriteriaTracker": SuccessCriteriaTracker,
        "simulation_app": SimpleNamespace(is_running=lambda: True, is_exiting=lambda: False),
        "build_openpi_example": lambda *args, **kwargs: {},
        "default_action_for_env": lambda *args, **kwargs: torch.zeros(8),
        "expand_policy_actions": lambda actions, *args, **kwargs: collections.deque([torch.tensor(actions[0])]),
        "classify_step_outcome": classify_step_outcome,
        "mark_unfinished_rollouts": mark_unfinished_rollouts,
    }
    exec(compile(isolated, str(path), "exec"), namespace)
    return namespace["_run_rollout_batch"]


def run_fake_rollout(tmp_path, *, deplete=False, infer=None):
    env = FakeEnv(deplete=deplete)
    run = FakeEvalRun()
    log = EnergyLog(tmp_path, model={"evaluation_protocol": "energy_budget"})
    diagnostics = TaskDiagnosticsLog(tmp_path / "diagnostics.jsonl")
    args = energy_args()
    for key, value in {
        "prompt": "pick the lemon",
        "force_aware": False,
        "flight_aware": True,
        "wholebody": False,
        "wholebody_d": None,
        "ik_w": None,
        "ee_only": True,
        "n_action_steps": 25,
        "action_execution_stride": 6,
        "num_rollouts": 1,
        "progress_every": 100,
        "tracking_stride": 12,
    }.items():
        setattr(args, key, value)
    batch = SimpleNamespace(size=1, start=0, seed=2000, label=lambda: "1")
    client = SimpleNamespace(infer=infer or (lambda example: {"actions": np.zeros((25, 8))}))
    runner = load_rollout_runner()
    return runner, (
        args,
        client,
        env,
        run,
        batch,
        "ee_absolute",
        None,
        log,
        diagnostics,
    )


@pytest.mark.parametrize("deplete", [False, True])
def test_real_runner_continues_past_legacy_limit_and_preserves_terminal_energy(tmp_path, deplete) -> None:
    runner, arguments = run_fake_rollout(tmp_path, deplete=deplete)
    runner(*arguments)
    _, _, env, run, _, _, _, log, diagnostics = arguments
    log.close()
    diagnostics.close()
    record = run.rollout_records[0]
    assert env.steps == 5 > env.max_episode_length
    assert record["executed_steps"] == 5
    assert record["success"] == (not deplete)
    assert record["termination_reason"] == ("battery_depleted" if deplete else "success")
    assert record["battery"]["remaining_wh"] == (0 if deplete else 95)
    assert record["battery"]["energy_score"] == (0 if deplete else 0.95)
    assert record["terminal_task_diagnostics"]["time_s"] == 5
    assert len(diagnostics.path.read_text().splitlines()) == 5


def test_policy_exception_preserves_partial_energy_and_marks_incomplete(
    tmp_path,
) -> None:
    calls = 0

    def infer(example):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise ConnectionError("policy disconnected")
        return {"actions": np.zeros((25, 8))}

    runner, arguments = run_fake_rollout(tmp_path, infer=infer)
    with pytest.raises(ConnectionError, match="disconnected"):
        runner(*arguments)
    _, _, _, run, _, _, _, log, diagnostics = arguments
    log.close()
    diagnostics.close()
    record = run.rollout_records[0]
    assert record["completed"] is False
    assert record["termination_reason"] == "evaluation_error"
    assert record["battery"]["remaining_wh"] == 98
    assert record["battery"]["energy_score"] == 0
    assert record["terminal_task_diagnostics"] is None
    summary = json.loads((tmp_path / "energy_summary.json").read_text())
    assert summary["incomplete_trials"] == 1
    assert summary["completed_trials"] == 0


def test_tracking_stride_does_not_skip_terminal_judging_or_energy_samples(tmp_path) -> None:
    runner, arguments = run_fake_rollout(tmp_path)
    args, _, _, run, _, _, _, log, diagnostics = arguments
    args.tracking_stride = 2
    run.tracking_enabled = True
    tracking_steps = []

    def record_timestep(**kwargs):
        tracking_steps.append(kwargs["timestep"])
        return {"timestep": kwargs["timestep"]}

    run.record_timestep = record_timestep
    runner(*arguments)
    log.close()
    diagnostics.close()
    assert tracking_steps == [1, 2, 4]
    assert run.rollout_records[0]["success"] is True
    assert run.rollout_records[0]["battery"]["elapsed_s"] == 5
    assert len(diagnostics.path.read_text().splitlines()) == 5


def test_nonfinite_policy_action_is_zero_score_without_falsifying_battery(
    tmp_path,
) -> None:
    runner, arguments = run_fake_rollout(tmp_path, infer=lambda example: {"actions": np.full((25, 8), np.nan)})
    runner(*arguments)
    _, _, env, run, _, _, _, log, diagnostics = arguments
    log.close()
    diagnostics.close()
    record = run.rollout_records[0]
    assert env.steps == 0
    assert record["completed"] is True
    assert record["termination_reason"] == "nonfinite_action"
    assert record["battery"]["remaining_wh"] == 100
    assert record["battery"]["energy_score"] == 0


def test_summary_uses_all_completed_trials_for_energy_score() -> None:
    records = [
        {
            "success": True,
            "completed": True,
            "battery": {
                "energy_score": 0.8,
                "remaining_energy_fraction": 0.8,
                "first_success_time_s": 20.0,
            },
        },
        {"success": False, "completed": True, "battery": {"energy_score": 0.0}},
        {"success": False, "completed": False, "battery": {"energy_score": 0.0}},
    ]
    summary = summarize_eval_rollouts(records)
    assert summary["num_rollouts"] == 3
    assert summary["num_completed_rollouts"] == 2
    assert summary["num_incomplete_rollouts"] == 1
    assert summary["success_rate"] == 0.5
    assert summary["mean_energy_score"] == 0.4
    assert summary["mean_first_success_time_s"] == 20.0
    assert summary["mean_energy_score"] == summary["success_rate"] * summary["mean_success_remaining_energy_fraction"]


def test_completed_rollout_releases_tracking_cache(tmp_path) -> None:
    run = EvalRun(
        output_dir=tmp_path,
        policy="test",
        task="LemonHarvesting",
        tracking_enabled=False,
    )
    run.start_rollout(0)
    run._tracking_records[0] = [{"data": "already written to disk"}]
    run.finish_rollout(0, success=True, executed_steps=1, subtask_completion=1.0)
    assert 0 not in run._tracking_records
