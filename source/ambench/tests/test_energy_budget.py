# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU-only regressions for episode termination and energy-budget scoring."""

from __future__ import annotations

import ast
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from ambench.energy_logging import ENERGY_METRICS, EnergyLog
from ambench.robots.battery import BatteryCfg, BatteryMonitor


def _base_method(name: str):
    """Execute the real BaseEnv method with Torch but without importing Isaac.

    This harness exercises branch, tensor, and snapshot behavior. Full Isaac
    lifecycle validation remains a separate simulator smoke test.
    """
    source = Path(__file__).parents[1] / "ambench/tasks/base/base_env.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    base = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BaseEnv")
    method = next(node for node in base.body if isinstance(node, ast.FunctionDef) and node.name == name)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, method], type_ignores=[]))
    namespace = {"torch": torch, "replace": replace}
    exec(compile(module, str(source), "exec"), namespace)
    return namespace[name]


def _snapshot(*, initial_wh: float, remaining_wh: float, elapsed_s: float) -> dict[str, list[float | bool]]:
    used_wh = initial_wh - remaining_wh
    snapshot = {key: [0.0] for key in ENERGY_METRICS}
    snapshot.update(
        energy_used_j=[used_wh * 3600.0],
        energy_used_wh=[used_wh],
        remaining_wh=[remaining_wh],
        soc=[remaining_wh / 100.0],
        elapsed_s=[elapsed_s],
        depleted=[remaining_wh <= 0.0],
    )
    return snapshot


class EnergyBudgetTerminationTest(unittest.TestCase):
    def test_energy_depletion_never_counts_as_success_and_time_limit_is_disabled(self) -> None:
        raw_success = torch.tensor([False, True, True, False])
        battery = BatteryMonitor(
            BatteryCfg(enabled=True, capacity_wh=0.5, include_arm_work=False),
            num_envs=4,
            device="cpu",
            rotor_radius_m=0.152,
        )
        battery.update(torch.tensor([[100.0], [0.0], [100.0], [0.0]]), 1.0)
        env = SimpleNamespace(
            cfg=SimpleNamespace(evaluation_protocol="energy_budget"),
            battery=battery,
            extras={},
            _get_success=lambda: (raw_success, {"delivered": raw_success}),
            episode_length_buf=torch.full((4,), 10000),
            max_episode_length=30,
        )
        terminated, truncated = _base_method("_get_dones")(env)
        self.assertEqual(terminated.tolist(), [True, True, True, False])
        self.assertEqual(truncated.tolist(), [False] * 4)
        self.assertEqual(env.extras["task_success"].tolist(), [False, True, False, False])
        self.assertEqual(env.extras["battery_depleted"].tolist(), [True, False, True, False])
        self.assertEqual(env.extras["success_criteria"]["delivered"].tolist(), [False, True, True, False])
        # Changing live buffers after auto-reset cannot rewrite recorded causes.
        terminal_energy = env.extras["battery"]["energy_used_j"].clone()
        raw_success.zero_()
        battery.reset([0, 1, 2])
        self.assertEqual(env.extras["task_success"].tolist(), [False, True, False, False])
        self.assertEqual(env.extras["battery_depleted"].tolist(), [True, False, True, False])
        torch.testing.assert_close(env.extras["battery"]["energy_used_j"], terminal_energy)
        self.assertEqual(battery.snapshot()["energy_used_j"][:3].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(env.extras["battery"]["elapsed_s"].tolist(), [1.0] * 4)
        self.assertEqual(battery.snapshot()["elapsed_s"].tolist(), [0.0, 0.0, 0.0, 1.0])

    def test_legacy_protocol_preserves_time_limit_and_success_semantics(self) -> None:
        env = SimpleNamespace(
            cfg=SimpleNamespace(evaluation_protocol="legacy"),
            battery=None,
            extras={"success_criteria": {"stale": torch.tensor([True, True])}},
            _get_success=lambda: (torch.tensor([True, False]), {}),
            episode_length_buf=torch.tensor([2, 29]),
            max_episode_length=30,
        )
        terminated, truncated = _base_method("_get_dones")(env)
        self.assertEqual(terminated.tolist(), [True, False])
        self.assertEqual(truncated.tolist(), [False, True])
        self.assertEqual(env.extras["task_success"].tolist(), [True, False])
        self.assertNotIn("success_criteria", env.extras)

    def test_invalid_energy_configuration_fails_before_simulator_creation(self) -> None:
        initialize = _base_method("__init__")
        for field, value in (
            ("enabled", False),
            ("initial_soc", 0.0),
            ("idle_power_w", 0.0),
            ("initial_soc", float("nan")),
            ("idle_power_w", float("inf")),
            ("capacity_wh", float("nan")),
        ):
            battery = BatteryCfg(enabled=True)
            setattr(battery, field, value)
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                initialize(SimpleNamespace(), SimpleNamespace(evaluation_protocol="energy_budget", battery=battery))


class EnergyBudgetScoringTest(unittest.TestCase):
    def test_score_normalizes_initial_energy_and_failed_trial_keeps_actual_charge(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = EnergyLog(directory, model={"evaluation_protocol": "energy_budget"})
            log.start(0, 0, _snapshot(initial_wh=50.0, remaining_wh=50.0, elapsed_s=0.0))
            log.sample(0, _snapshot(initial_wh=50.0, remaining_wh=40.0, elapsed_s=10.0))
            successful = log.finish(0, success=True, termination_reason="success")
            log.start(1, 0, _snapshot(initial_wh=50.0, remaining_wh=50.0, elapsed_s=0.0))
            log.sample(1, _snapshot(initial_wh=50.0, remaining_wh=45.0, elapsed_s=5.0))
            failed = log.finish(1, success=False, termination_reason="non_finite_action")
            log.close()
            summary = json.loads((Path(directory) / "energy_summary.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(successful["remaining_energy_fraction"], 0.8)
            self.assertAlmostEqual(successful["soc"], 0.4)
            self.assertAlmostEqual(successful["energy_score"], 0.8)
            self.assertAlmostEqual(failed["soc"], 0.45)
            self.assertEqual(failed["energy_score"], 0.0)
            self.assertEqual(summary["success_rate"], 0.5)
            self.assertAlmostEqual(summary["mean_energy_score"], 0.4)
            self.assertAlmostEqual(summary["mean_success_remaining_energy_fraction"], 0.8)
            self.assertEqual(summary["mean_first_success_time_s"], 10.0)

    def test_exhausted_and_interrupted_trials_have_distinct_summary_accounting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = EnergyLog(directory, model={"evaluation_protocol": "energy_budget"})
            log.start(0, 0, _snapshot(initial_wh=1.0, remaining_wh=1.0, elapsed_s=0.0))
            log.sample(0, _snapshot(initial_wh=1.0, remaining_wh=0.0, elapsed_s=3.0))
            depleted = log.finish(0, success=False, termination_reason="battery_depleted")
            log.start(1, 0, _snapshot(initial_wh=1.0, remaining_wh=1.0, elapsed_s=0.0))
            log.sample(1, _snapshot(initial_wh=1.0, remaining_wh=0.5, elapsed_s=1.0))
            log.close()
            summary = json.loads((Path(directory) / "energy_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(depleted["energy_score"], 0.0)
            self.assertEqual(summary["completed_trials"], 1)
            self.assertEqual(summary["incomplete_trials"], 1)
            self.assertEqual(summary["depleted_completed_trials"], 1)
            self.assertEqual(summary["mean_energy_score"], 0.0)
            self.assertIsNone(summary["mean_success_remaining_energy_fraction"])
            self.assertIsNone(summary["mean_first_success_time_s"])
            self.assertEqual(summary["total_energy_completed_j"], 3600.0)


if __name__ == "__main__":
    unittest.main()
