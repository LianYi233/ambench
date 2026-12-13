# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for causal closure, active probe and bounded feedback decisions."""

import json
import unittest
from itertools import product

from branch_xz_features import CLOSE_STEPS, TAIL_STEPS
from cbag2d_policy import GRID, LEVELS, SEEDS, build_model
from cbag2d_policy import decide as single_action
from cbag3_policy import (
    METHODS,
    OBSERVABLES,
    PROBE_PHASES,
    decide,
    observe,
    probe_features,
)


def sensor(phase: str = "close", force: float = 0.8, x: float = 1.0) -> dict:
    """Synthetic opposing lateral contacts. Other channels are deliberately unrelated."""
    return {
        "phase": phase,
        "net_contact_0": 0.0,
        "net_contact_1": force,
        "net_contact_2": 0.0,
        "net_contact_3": 0.0,
        "net_contact_4": -force,
        "net_contact_5": 0.0,
        "gripper_width_m": 0.039,
        "base_pos_error_m": 0.0,
        "base_angle_error_deg": 0.0,
        "ee_pos_0": x,
        **{f"base_{kind}_vel_{k}": 0.0 for kind in ("lin", "ang") for k in range(3)},
    }


def probe_rows(force: float, travel_mm: float = 3.0) -> list[dict]:
    return [
        sensor(phase, force=force, x=1.0 - (travel_mm / 1000 if phase == "probe_hold" else 0))
        for phase in PROBE_PHASES
        for _ in range(TAIL_STEPS)
    ]


class TestPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Synthetic v1 response with one ambiguous contact at x=-40, z=0.
        records = {
            (level, seed, x, z): (
                (0.8, 1.0, 39.0) if (x, z) == (-40, 0) else (2.0, 1.0, 45.0),
                x >= -30 and abs(z) <= 15,
                0.70,
            )
            for level, seed, (x, z) in product(LEVELS, SEEDS, GRID)
        }
        cls.model = build_model(records, SEEDS)
        cls.obs = observe([sensor() for _ in range(CLOSE_STEPS)])

    def test_measurements_ignore_ground_truth(self) -> None:
        rows = [dict(sensor(), fruit_pos_0=99, valid_grasp=0, seed=123, force_L_N=42) for _ in range(CLOSE_STEPS)]
        self.assertEqual(observe(rows), self.obs)
        self.assertEqual(set(self.obs), set(OBSERVABLES))
        for row in rows[-TAIL_STEPS:]:
            row.update(net_contact_0=0.20, net_contact_3=0.125, net_contact_2=0.1, net_contact_5=-0.8)
        reading = observe(rows)
        self.assertAlmostEqual(reading["fx_N"], 0.325)
        self.assertAlmostEqual(reading["fz_N"], -0.7)
        with self.assertRaises(RuntimeError):
            observe(rows[:-1])
        rows[-1]["phase"] = "pull"
        with self.assertRaises(RuntimeError):
            observe(rows)

    def test_active_information_and_blind_control(self) -> None:
        start = [{"obs": self.obs}]
        self.assertEqual(decide(self.model, "loop", "near", start)["kind"], "retry")
        for method in ("probe", "team_probe", "blind_probe"):
            self.assertEqual(decide(self.model, method, "near", start)["kind"], "probe")
        for force, state, kind in ((0.8, "stable", "pull"), (0.2, "slip", "retry"), (0.45, "uncertain", "retry")):
            response = probe_features(probe_rows(force), self.obs)
            self.assertEqual(response["state"], state)
            self.assertAlmostEqual(response["travel_mm"], 3)
            history = [{"obs": self.obs, "probe": response}]
            active = decide(self.model, "probe", "near", history)
            self.assertEqual(active["kind"], kind)
            self.assertEqual(active, decide(self.model, "team_probe", "near", history))
            self.assertEqual(
                decide(self.model, "loop", "near", start), decide(self.model, "blind_probe", "near", history)
            )

    def test_incomplete_probe_or_silent_motion(self) -> None:
        self.assertEqual(probe_features(probe_rows(0.8, 0.0), self.obs)["state"], "uncertain")
        rows = probe_rows(0.8)
        for row in rows:
            if row["phase"] == "probe_hold":
                row["gripper_width_m"] -= 0.003
        self.assertEqual(probe_features(rows, self.obs)["state"], "slip")
        with self.assertRaises(ValueError):
            probe_features(rows[:-1], self.obs)
        with self.assertRaises(ValueError):
            probe_features(list(reversed(rows)), self.obs)

    def test_regrasp_direction_and_direct_hold(self) -> None:
        for fx, fz, expected in ((0.4, -0.4, (-10, 15)), (-0.4, 0.4, (10, -15))):
            history = [{"obs": dict(self.obs, fx_N=fx, fz_N=fz)}]
            action = decide(self.model, "loop", "near", history)
            self.assertEqual(action, decide(self.model, "team_loop", "near", history))
            self.assertEqual((action["dx_mm"], action["dz_mm"]), expected)
        strong = dict(self.obs, net_min_force_median_N=2.0, width_tail_median_m=0.045, fz_N=1.3)
        self.assertEqual(decide(self.model, "probe", "far", [{"obs": strong}])["kind"], "pull")

    def test_history_and_limits(self) -> None:
        first = {"obs": self.obs, "probe": {"state": "slip"}}
        first["action"] = decide(self.model, "probe", "near", [first])
        self.assertEqual(first["action"]["dx_mm"], 10)
        second = {"obs": dict(self.obs, fx_N=0.35)}
        update = decide(self.model, "probe", "near", [first, second])
        self.assertEqual(update["kind"], "retry")
        self.assertNotEqual((update["dx_mm"], update["dz_mm"]), (-10, 0))
        second["action"] = update
        last = {"obs": dict(self.obs, net_min_force_median_N=0.0)}
        self.assertEqual(decide(self.model, "probe", "near", [first, second, last])["kind"], "stop")
        with self.assertRaises(ValueError):
            decide(self.model, "probe", "near", [first, second, last, last])
        with self.assertRaises(ValueError):
            decide(self.model, "probe", "near", [first, dict(last, probe={"state": "stable"})])

    def test_baselines(self) -> None:
        history = [{"obs": dict(self.obs, fz_N=0.5)}]
        for method in METHODS:
            action = decide(self.model, method, "near", history)
            json.dumps(action, allow_nan=False)
            if method in ("always_forward", "force_forward"):
                self.assertEqual((action["dx_mm"], action["dz_mm"]), (10, 0))
            if method == "sign_rule":
                self.assertEqual((action["dx_mm"], action["dz_mm"]), (0, -15))
            if method == "cbag_2d":
                old = single_action(self.model, method, "near", self.obs)
                self.assertEqual(action["kind"] == "retry", old["retry"])
                self.assertEqual((action["dx_mm"], action["dz_mm"]), (old["dx_mm"], old["dz_mm"]))
            if method in ("always_forward", "force_forward", "sign_rule", "cbag_2d"):
                history2 = [dict(history[0], action=action), {"obs": self.obs}]
                self.assertEqual(decide(self.model, method, "near", history2)["kind"], "pull")


if __name__ == "__main__":
    unittest.main()
