# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU tests with deterministic sensor streams. No Isaac Lab or policy required."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

_SOURCE = Path(__file__).resolve().parents[3] / "source/ambench_learn/ambench_learn/eval/lemon_initialization.py"
_SPEC = importlib.util.spec_from_file_location("lemon_initialization", _SOURCE)
init = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(init)


class Scene:
    dt = 1 / 120
    num_envs = 1

    def __init__(self, *cases: str):
        self.cases = cases
        self.seeds = []
        self.starts = 0
        self.robot = SimpleNamespace(data=SimpleNamespace(body_link_state_w=np.zeros((1, 2, 13))))
        self.base_link_idx, self.ee_link_idx = 0, 1
        self.lemon_object = SimpleNamespace(data=SimpleNamespace(root_pos_w=np.array([[0.0, 0.0, 1.3]])))
        self.container = SimpleNamespace(data=SimpleNamespace(root_pos_w=np.array([[0.0, 0.0, 0.9]])))
        self.lime_objects = []
        self.battery = SimpleNamespace(snapshot=lambda: {"elapsed_s": self.k * self.dt})

    def reset(self, *, seed):
        self.k = 0
        self.case = self.cases[len(self.seeds)]
        self.seeds.append(seed)
        if self.case == "changed":
            self.container.data.root_pos_w[0, 0] += 0.1
        return {}, {}

    def step(self, action):
        assert action == "hold"
        self.k += 1
        t = self.k * self.dt
        drop = 0.5 * 9.81 * t**2 if self.case in ("fall", "touched_fall") else 0.0
        x = 0.07 if self.case == "sideways" and self.k == 9 else 0
        force = 0.06 if self.case in ("contact", "touched_fall") and self.k == 7 else 0
        if self.case == "sensor":
            force = float("nan")
        terminal = self.case == "terminal" and self.k == 12
        diag = {
            "lemon_pos_w": np.array([[x, 0, 1.3 - drop]]),
            "lemon_in_bin": np.array([self.case == "bin"]),
            "pose_valid": np.array([self.case != "invalid"]),
            "gripper_contact_force_n": np.array([[0, force]]),
        }
        if self.case == "missing":
            del diag["pose_valid"]
        info = {"task_diagnostics": diag, "battery": {"energy_used_wh": np.array([t * 0.4])}}
        return {"policy": self.k}, None, np.array([terminal]), np.array([False]), info

    def begin_validated_rollout(self):
        self.starts += 1
        self.k = 0


class InitializationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.app = SimpleNamespace(is_running=lambda: True, is_exiting=lambda: False)
        self.batch = SimpleNamespace(seed=2025, start=25, size=1)
        hold = patch.object(init, "make_hold_action", return_value="hold")
        self.hold = hold.start()
        self.addCleanup(hold.stop)

    def validate(self, scene):
        return init.validated_reset(scene, self.app, "ee_absolute", self.batch, self.root)

    def log(self):
        return [json.loads(line) for line in (self.root / "initialization.jsonl").read_text().splitlines()]

    def test_free_fall_then_success(self):
        scene = Scene("fall", "ok")
        obs = self.validate(scene)
        self.assertEqual(scene.seeds, [2025, 2025])
        self.assertEqual((scene.starts, self.hold.call_count), (1, 2))
        self.assertEqual(obs, {"policy": 60, "battery": {"elapsed_s": 0}})
        bad, good = self.log()
        self.assertFalse(bad["accepted"])
        self.assertAlmostEqual(bad["first_drop_s"], 13 / 120)
        self.assertIsNone(bad["first_contact_s"])
        self.assertTrue(bad["drop_before_contact"])
        self.assertTrue(good["accepted"])
        self.assertEqual(good["rollout_idx"], 25)
        self.assertAlmostEqual(good["hold_energy_wh"], 0.2)
        self.assertEqual(len((self.root / good["trace"]).read_text().splitlines()), 60)

    def test_persistent_invalid_initialization(self):
        scene = Scene("fall", "fall", "fall")
        with self.assertRaisesRegex(RuntimeError, "invalid_initialization"):
            self.validate(scene)
        self.assertEqual(scene.seeds, [2025] * 3)
        self.assertEqual(scene.starts, 0)
        self.assertFalse(any(r["accepted"] for r in self.log()))

    def test_changed_layout_stops_retries(self):
        scene = Scene("fall", "changed")
        with self.assertRaisesRegex(RuntimeError, "layout_changed"):
            self.validate(scene)
        self.assertEqual(scene.starts, 0)

    def test_one_second_probe_and_transients(self):
        for case, reason in [
            ("contact", "finger_contact"),
            ("terminal", "interrupted_hold"),
            ("bin", "in_bin"),
            ("sideways", "displacement"),
            ("sensor", "invalid_measurement"),
            ("invalid", "invalid_measurement"),
            ("ok", "stable"),
        ]:
            with self.subTest(case=case):
                trace = self.root / f"{case}.jsonl"
                _, (row,) = init.observe_reset(Scene(case), self.app, "ee_absolute", 2029, 1, 1.0, trace)
                self.assertEqual(row["passed"], case == "ok")
                self.assertEqual(row["reason"], reason)
                self.assertEqual(row["duration_s"], 0.1 if case == "terminal" else 1.0)
                self.assertNotIn("NaN", trace.read_text())

    def test_broken_diagnostics_fail_closed(self):
        scene = Scene("missing")
        with self.assertRaises(KeyError):
            self.validate(scene)
        self.assertEqual(scene.starts, 0)
        self.assertEqual(len(scene.seeds), 1)

    def test_drop_after_contact_is_not_a_precontact_drop(self):
        _, (row,) = init.observe_reset(
            Scene("touched_fall"), self.app, "ee_absolute", 2025, 1, 1.0, self.root / "trace.jsonl"
        )
        self.assertFalse(row["passed"])
        self.assertLess(row["first_contact_s"], row["first_drop_s"])
        self.assertFalse(row["drop_before_contact"])


if __name__ == "__main__":
    unittest.main()
