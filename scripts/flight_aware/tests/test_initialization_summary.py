# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Check preflight evidence without starting Isaac Lab or a policy server."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[1] / "summarize_energy_eval.py"
_SPEC = importlib.util.spec_from_file_location("summarize_energy_eval", _SOURCE)
_SUMMARY = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SUMMARY)


def _attempt(number: int, *, accepted: bool = True, seed: int = 2025) -> dict:
    return {
        "rollout_idx": 0,
        "seed": seed,
        "attempt": number,
        "passed": accepted,
        "accepted": accepted,
        "reason": "ok" if accepted else "early_drop",
        "duration_s": 0.5 if accepted else 0.108,
    }


class InitializationSummaryTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.protocol = {
            "name": "energy_budget",
            "grasp_history_requirement": True,
            "initialization_check": {"duration_s": 0.5, "max_attempts": 3, "max_displacement_m": 0.05},
        }
        energy = {"completed_trials": 1, "successful_trials": 0, "mean_energy_score": 0.0}
        (self.root / "energy_summary.json").write_text(json.dumps(energy), encoding="utf-8")
        (self.root / "launcher_exit_code.txt").write_text("0\n", encoding="utf-8")

    def check_summary(self, expected: bool, *attempts: dict) -> None:
        payload = {
            "status": "completed",
            "metadata": {
                "Num envs": 1,
                "Seed": 2025,
                "Requested rollouts": 1,
                "Evaluation protocol": self.protocol,
            },
            "rollouts": [
                {
                    "rollout_idx": 0,
                    "completed": True,
                    "success": False,
                    "termination_reason": "battery_depleted",
                    "battery": {"depleted": True, "energy_score": 0.0, "remaining_energy_fraction": 0.0},
                }
            ],
        }
        (self.root / "eval_summary.json").write_text(json.dumps(payload), encoding="utf-8")
        if attempts:
            content = "".join(json.dumps(record) + "\n" for record in attempts)
            (self.root / "initialization.jsonl").write_text(content, encoding="utf-8")
        report, valid = _SUMMARY.summarize(self.root)
        self.assertEqual(valid, expected, report)
        self.assertIn("0/1", report)  # Preflight attempts never enter the denominator.

    def test_legacy_without_preflight(self) -> None:
        del self.protocol["initialization_check"]
        self.check_summary(True)

    def test_first_attempt_accepted(self) -> None:
        self.check_summary(True, _attempt(1))

    def test_retry_same_seed(self) -> None:
        self.check_summary(True, _attempt(1, accepted=False), _attempt(2))

    def test_missing_file(self) -> None:
        self.check_summary(False)

    def test_changed_seed_on_retry(self) -> None:
        self.check_summary(False, _attempt(1, accepted=False), _attempt(2, seed=2029))

    def test_duplicate_acceptance(self) -> None:
        self.check_summary(False, _attempt(1), _attempt(2))

    def test_no_accepted_attempt(self) -> None:
        self.check_summary(False, _attempt(1, accepted=False))

    def test_short_hold_cannot_pass(self) -> None:
        self.check_summary(False, {**_attempt(1), "duration_s": 0.108})


if __name__ == "__main__":
    unittest.main()
