"""CPU checks of the runtime decision boundary with synthetic sensor rows."""

import json
import unittest

import numpy as np

from cbag2d_run import execute, summarize
from plan import DT, segment


class RuntimeTest(unittest.TestCase):
    def run_trial(
        self, *, retry: bool = True, abort: str = "", valid: bool = True, timeout: int = 30,
        stage: str = "eval", final_strict: bool = True,
    ) -> tuple[list[dict], dict]:
        zeros = np.zeros(4)
        prefix = [("settle", 2), ("prepare", 1), ("approach", 1.5)]
        repeat = [("retry_open", 0.4), ("retry_retreat", 0.8), ("retry_shift", 0.6), ("retry_approach", 1.5)]
        end = [("align", 0.1), ("close", 0.6), ("pull", 1.5), ("retain", 1)]
        case = {
            "id": "test", "level": "near", "method": "cbag_2d",
            "segments": [segment(name, zeros, duration, 1) for name, duration in prefix + end],
        }
        plan = {
            "stage": stage,
            "model": {},
            "settle_guard": {
                "fruit_displacement_m": 0.005, "anchor_separation_m": 0.005, "branch_robot_contact_N": 0.1,
            },
            "collision_guard": {"instant_force_N": 10, "sustained_force_N": 5, "sustained_steps": 6},
        }
        ticks = []

        def step(tick, phase, q, grip, attempt, dz):
            force = 1.5 if attempt else 0.3
            return {
                "t_s": tick * DT, "phase": phase, "attempt": attempt,
                "valid_grasp": int(not attempt or final_strict),
                "force_L_N": 0.0 if phase == "settle" else 1.0, "force_R_N": 1.0 if phase != "settle" else 0.0,
                "net_contact_0": force, "net_contact_1": 0, "net_contact_2": 0,
                "net_contact_3": -force, "net_contact_4": 0, "net_contact_5": 0,
                "gripper_width_m": 0.04, "base_pos_error_m": 0,
                "base_angle_error_deg": 0.5 if phase == "pull" else 1.9,
                "motor_max_fraction": 0.9 if phase == "pull" else 1.0,
                "motor_upper_sat_fraction": 0 if phase == "pull" else 1,
                "grip_center_fruit_x_mm": -40 + 10 * attempt, "grip_center_fruit_z_mm": dz,
                "fruit_pos_0": 0.85, "fruit_root_displacement_m": 0,
                "branch_robot_force_sum_N": 10.0 if phase == abort else 0.0,
                "anchor_separation_m": 0.15 if phase == "retain" else 0,
                "branch_max_position_drift_m": 0, "contact_robot_Peduncle_N": 0,
                "contact_robot_BranchMain_N": 0, "contact_robot_BranchLateral_N": 0,
                **{
                    f"{key}_{i}": 0
                    for key in ("base_lin_vel", "base_ang_vel", "fruit_relative_center")
                    for i in range(3)
                },
                **{f"fruit_relative_quat_{i}": int(i == 3) for i in range(4)},
            }

        def decide(model, method, level, features):
            self.assertEqual(len(ticks), 624)
            self.assertNotIn("valid_grasp", features)
            self.assertNotIn("grip_center_fruit_z_mm", features)
            self.assertEqual(features["net_min_force_median_N"], 0.3)
            return {"retry": retry, "dx_mm": 10 if retry else 0, "dz_mm": -15 if retry else 0}

        def path(dx, dz):
            self.assertEqual((dx, dz), (10, -15))
            return [segment(n, zeros, d, 1) for n, d in repeat + end]

        rows, outcome = execute(
            case, plan, valid, np.array([[-1, 1]] * 4), timeout, step,
            lambda tick, row, stop: ticks.append(tick), decide, path,
        )
        self.assertEqual(ticks, list(range(1, len(rows) + 1)))
        summary = summarize(rows, outcome, 1.0)
        json.dumps(summary, allow_nan=False)
        return rows, summary

    def test_one_retry(self):
        rows, result = self.run_trial()
        self.assertEqual(len(rows), 1404)
        self.assertEqual(rows[624]["phase"], "retry_open")
        self.assertEqual(rows[624]["retry_dx_mm"], 10)
        self.assertEqual(rows[624]["retry_dz_mm"], -15)
        self.assertEqual(result["first_close_center_fruit_x_mm"], -40)
        self.assertEqual(result["last_close_center_fruit_x_mm"], -30)
        self.assertEqual(result["observable_closure_features"]["net_min_force_median_N"], 0.3)
        self.assertEqual(result["final_closure_features"]["net_min_force_median_N"], 1.5)
        self.assertEqual(result["pull_motor_upper_sat_steps"], 0)
        self.assertEqual(result["pull_motor_peak_fraction"], 0.9)
        self.assertEqual(result["pull_base_angle_peak_deg"], 0.5)
        self.assertTrue(result["retained_grasp"])
        self.assertFalse(self.run_trial(final_strict=False)[1]["retained_grasp"])

    def test_direct(self):
        for settings in ({"retry": False}, {"stage": "boundary"}):
            rows, result = self.run_trial(**settings)
            self.assertEqual(len(rows), 924)
            self.assertFalse(result["retry_executed"])
            self.assertTrue(result["retained_grasp"])

    def test_guards(self):
        rows, result = self.run_trial(valid=False)
        self.assertEqual(len(rows), 1)
        self.assertIsNone(result["retained_grasp"])
        self.assertIsNone(result["decision"])
        _, result = self.run_trial(abort="approach")
        self.assertIsNone(result["decision"])
        self.assertTrue(result["collision_abort"])
        _, result = self.run_trial(abort="retry_shift")
        self.assertTrue(result["closure_complete"])
        self.assertIsNone(result["final_closure_features"])
        self.assertIsNone(result["last_close_center_fruit_x_mm"])
        self.assertIsNone(result["physical_retention_label"])
        self.assertFalse(result["retained_grasp"])
        with self.assertRaisesRegex(RuntimeError, "timeout"):
            self.run_trial(timeout=10)


if __name__ == "__main__":
    unittest.main()
