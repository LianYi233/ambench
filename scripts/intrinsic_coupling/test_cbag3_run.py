# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU integration of real arm trajectories, online decisions and synthetic telemetry."""

import json
import unittest
from collections import Counter
from itertools import product

import numpy as np
from branch_xz_plan import COLLISION_GUARD, SETTLE_GUARD, make_case
from cbag2d_policy import GRID, LEVELS, SEEDS, build_model
from cbag3_motion import BASE_ADVANCE_M, PROBE_DURATION_S, RETRY_DURATION_S, long_case
from cbag3_plan import design
from cbag3_run import execute, measurements, pick
from plan import DT, ArmFK
from test_cbag3_policy import sensor


class ExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fk = ArmFK()
        cls.near = make_case(cls.fk, "near", 8001, -40, 0)
        records = {
            (level, seed, x, z): (
                (0.8, 1.0, 39.0) if (x, z) == (-40, 0) else (2.0, 1.0, 45.0),
                x >= -30 and abs(z) <= 15,
                0.70,
            )
            for level, seed, (x, z) in product(LEVELS, SEEDS, GRID)
        }
        cls.plan = {
            "stage": "pilot",
            "model": build_model(records, SEEDS),
            "settle_guard": SETTLE_GUARD,
            "collision_guard": COLLISION_GUARD,
        }

    def trial(self, method="probe", case=None, *, slip=False, empty=False, valid=True, collision=None):
        case = dict(case or self.near, method=method)
        target = case["fruit_root_m"][0]
        ticks = []

        def step(tick, phase, q, grip, attempt, dz, base):
            # The sensor traces use synthetic contacts and commanded world
            # kinematics to check probe travel and re-approach after base motion.
            wrist = self.fk.fk(q)[0] + base
            force = 2.0 if attempt else 0.8
            if slip and phase == "probe_hold":
                force = 0.15
            if empty or grip > 0:
                force = 0.0
            moved = 0.04 if phase == "retain" else 0.0
            error = 0.08 * (base[0] - case["base"][0])
            return {
                **sensor(phase, force, wrist[0]),
                "world_goal": wrist,
                "t_s": tick * DT,
                "attempt": attempt,
                "gripper_width_m": 0.045 if attempt else 0.039,
                "base_ref_0": base[0],
                "base_pos_0": base[0] - error,
                "base_pos_error_m": abs(error),
                "force_L_N": force,
                "force_R_N": force,
                "valid_grasp": int(force > 0),
                "fruit_pos_0": target - moved,
                "fruit_root_displacement_m": moved,
                "anchor_separation_m": moved,
                "branch_robot_force_sum_N": 11.0 if collision == phase else 0.0,
                "branch_max_position_drift_m": 0,
                "contact_robot_Peduncle_N": 0,
                "contact_robot_BranchMain_N": 0,
                "contact_robot_BranchLateral_N": 0,
                "motor_max_fraction": None,
                "motor_upper_sat_fraction": None,
                **{f"fruit_relative_center_{i}": 0 for i in range(3)},
                **{f"fruit_relative_quat_{i}": int(i == 3) for i in range(4)},
            }

        limits = np.column_stack([self.fk.lo, self.fk.hi])
        rows, outcome = execute(case, self.plan, valid, limits, 30.0, step, lambda n, r, stop: ticks.append(n))
        self.assertEqual(ticks, list(range(1, len(rows) + 1)))
        result = measurements(rows, outcome, target)
        json.dumps(result, allow_nan=False)
        return rows, result

    def test_probe_changes_action_in_same_episode(self):
        for slip, actions in ((False, ["probe", "pull"]), (True, ["probe", "retry", "pull"])):
            with self.subTest(slip=slip):
                rows, result = self.trial(slip=slip)
                events = result["events"]
                self.assertEqual([e["decision"]["kind"] for e in events], actions)
                self.assertIsNone(events[0]["probe"])
                self.assertEqual(events[1]["probe"]["state"], "slip" if slip else "stable")
                self.assertEqual(result["probe_count"], 1)
                self.assertTrue(result["probe_complete"])
                self.assertFalse(result["probe_separation_over_20mm"])
                self.assertEqual(result["n_reclosures"], int(slip))
                self.assertTrue(result["retained_grasp"])
                duration = 7.7 + PROBE_DURATION_S + int(slip) * RETRY_DURATION_S
                self.assertEqual(len(rows), round(duration / DT))
                self.assertEqual(events[1]["step"] - events[0]["step"], round(PROBE_DURATION_S / DT))

    def test_abstain_after_two_empty_retries(self):
        rows, result = self.trial(empty=True)
        self.assertEqual(result["status"], "ABSTAIN")
        self.assertEqual(result["n_reclosures"], 2)
        self.assertEqual(result["probe_count"], 0)
        self.assertEqual([e["decision"]["kind"] for e in result["events"]], ["retry", "retry", "stop"])
        self.assertFalse(any(r["phase"] == "pull" for r in rows))
        self.assertIsNone(result["physical_retention_label"])
        self.assertFalse(result["retained_grasp"])

    def test_partial_trials(self):
        rows, result = self.trial(valid=False)
        self.assertEqual((len(rows), result["status"]), (1, "INVALID_INIT"))
        self.assertIsNone(result["retained_grasp"])
        self.assertFalse(result["events"])
        for phase in ("probe_hold", "retry_approach"):
            rows, result = self.trial(slip=True, collision=phase)
            self.assertEqual(rows[-1]["phase"], phase)
            self.assertEqual(result["status"], "COLLISION_ABORT")
            self.assertEqual(result["probe_complete"], phase == "retry_approach")
            self.assertEqual(result["probe_count"], 1)
            self.assertEqual(result["n_reclosures"], 0)
            self.assertFalse(result["retained_grasp"])

    def test_same_forward_action_at_reach_limit(self):
        case = long_case(8003, -45, 0)
        _, arm = self.trial("always_forward", case)
        rows, team = self.trial("team_forward", case)
        self.assertEqual(arm["events"][0]["decision"], team["events"][0]["decision"])
        self.assertEqual(arm["status"], "UNREACHABLE")
        self.assertEqual(arm["n_reclosures"], 0)
        self.assertEqual(team["status"], "VALID")
        self.assertEqual(team["n_reclosures"], 1)
        self.assertAlmostEqual(team["commanded_base_dx_mm"], 1000 * BASE_ADVANCE_M)
        self.assertAlmostEqual(team["measured_base_dx_mm"], 920 * BASE_ADVANCE_M)
        self.assertAlmostEqual(team["reapproach_max_error_mm"], 80 * BASE_ADVANCE_M)
        base = [r["base_ref_0"] for r in rows if r["phase"] == "retry_base"]
        self.assertTrue(np.all(np.diff(base) > 0))
        self.assertAlmostEqual(base[len(base) // 2 - 1], case["base"][0] + BASE_ADVANCE_M / 2)
        goals = [rows[e["step"] - 1]["world_goal"] for e in team["events"]]
        np.testing.assert_allclose(goals[1] - goals[0], [0.010, 0, 0], atol=1e-3)

    def test_same_world_goal_with_different_allocations(self):
        case = long_case(8001, -45, -15)
        arm, stationary = self.trial("always_forward", case)
        team, moving = self.trial("team_forward", case)
        self.assertEqual(len(arm), len(team))
        self.assertEqual(stationary["commanded_base_dx_mm"], 0)
        self.assertAlmostEqual(moving["commanded_base_dx_mm"], 1000 * BASE_ADVANCE_M)
        for i in (stationary["events"][-1]["step"] - 1, -1):
            np.testing.assert_allclose(arm[i]["world_goal"], team[i]["world_goal"], atol=1e-3)

    def test_always_move_control_uses_same_decisions(self):
        _, selective = self.trial("team_probe", slip=True)
        _, forced = self.trial("always_move_probe", slip=True)
        self.assertEqual([e["decision"] for e in selective["events"]], [e["decision"] for e in forced["events"]])
        self.assertEqual(selective["commanded_base_dx_mm"], 0)
        self.assertAlmostEqual(forced["commanded_base_dx_mm"], 1000 * BASE_ADVANCE_M)
        self.assertEqual(selective["elapsed_s"], forced["elapsed_s"])

    def test_trial_counts_and_smoke_isolation(self):
        for stage, n, methods in (("smoke", 6, 2), ("reach", 42, 7), ("pilot", 288, 12)):
            trials = design(stage)
            self.assertEqual(len(trials), n)
            self.assertEqual(len({t["id"] for t in trials}), n)
            self.assertEqual(set(Counter(t["pair"] for t in trials).values()), {methods})
            self.assertEqual(len({(t["pair"], t["method"]) for t in trials}), n)
        for name, kind in (("test_tug", "probe"), ("test_cycle", "retry")):
            case = {"method": name}
            hist = [{"probe": None}]
            self.assertEqual(pick({"stage": "smoke"}, case, hist)["kind"], kind)
            with self.assertRaises(RuntimeError):
                pick(self.plan, case, hist)


if __name__ == "__main__":
    unittest.main()
