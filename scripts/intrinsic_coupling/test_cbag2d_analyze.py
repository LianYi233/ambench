"""Offline tests for matched CBAG evaluation and trajectory replay."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from branch_xz_features import CLOSE_STEPS, force_features
from cbag2d_analyze import aggregate, audit_trace, paired, report
from cbag2d_policy import PROTOCOL


def trial(seed: int, method: str, success: bool, status: str = "VALID") -> dict:
    return {
        "id": f"{method}-{seed}",
        "level": "near",
        "seed": seed,
        "method": method,
        "depth_error_mm": -20,
        "height_from_bbox_center_mm": 15,
        "status": status,
        "retained_grasp": success if status != "INVALID_INIT" else None,
        "physical_retention_label": success if status == "VALID" else None,
        "video_tag": "true" if success else "false",
        "video_files": {"scene_camera": "video.mp4"},
        "elapsed_s": 7.7,
        "decision": {"retry": False, "dx_mm": 0, "dz_mm": 0},
        "retry_executed": False,
        "branch_contact_step_count": 0,
        "pull_motor_peak_fraction": 0.8,
        "pull_motor_upper_sat_steps": 0,
        "pull_base_angle_peak_deg": 0.7,
        "observable_closure_features": None,
        "final_closure_features": None,
    }


class AnalysisTests(unittest.TestCase):
    def test_paired_and_censoring(self) -> None:
        rows = [
            trial(1, "open_loop", False),
            trial(2, "open_loop", True),
            trial(3, "open_loop", True),
            trial(4, "open_loop", False, "INVALID_INIT"),
            trial(4, "cbag_2d", True),
            trial(3, "cbag_2d", False, "COLLISION_ABORT"),
            trial(2, "cbag_2d", False),
            trial(1, "cbag_2d", True),
        ]
        self.assertEqual(aggregate(rows)["completion_rate"], 6 / 7)
        self.assertEqual(aggregate(rows)["protocol_success_rate"], 4 / 7)
        self.assertEqual(aggregate(rows)["retained_rate_completed"], 4 / 6)
        self.assertIsNone(aggregate(rows[3:4])["protocol_success_rate"])
        result = paired(rows)
        self.assertEqual(result["protocol"]["n_matched"], 3)
        comparison = result["protocol"]["comparisons"]["cbag_2d"]
        self.assertEqual((comparison["gains"], comparison["losses"]), (1, 2))
        self.assertEqual(comparison["delta_success_rate"], -1 / 3)
        self.assertEqual(result["completed"]["comparisons"]["cbag_2d"]["delta_success_rate"], 0)
        with self.assertRaisesRegex(RuntimeError, "Unpaired"):
            paired(rows[:-1])
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            paired(rows + rows[:1])

    def test_replay_two_attempts(self) -> None:
        step = {
            "phase": "close", "attempt": "0", "valid_grasp": "0", "gripper_width_m": ".035",
            "base_pos_error_m": ".001", "base_angle_error_deg": ".2",
            **{f"net_contact_{i}": str(f) for i, f in enumerate((0, 0.5, 0, 0, -0.5, 0))},
            **{f"base_lin_vel_{i}": "0" for i in range(3)},
            **{f"base_ang_vel_{i}": "0" for i in range(3)},
        }
        first = [step] * CLOSE_STEPS
        last = [dict(step, attempt="1", net_contact_1="2", net_contact_4="-2")] * CLOSE_STEPS
        held = {
            "attempt": "1", "phase": "retain", "fruit_pos_0": "1.85", "anchor_separation_m": ".07",
            "valid_grasp": "1", "force_L_N": "1", "force_R_N": "1",
        }
        row = trial(1, "fixed_forward", True)
        row.update(
            fruit_root_m=[1.92, 0.0, 1.30],
            observable_closure_features=force_features(first),
            final_closure_features=force_features(last),
            retry_executed=True,
            decision={"retry": True, "dx_mm": 10, "dz_mm": 0},
        )
        plan = {"stage": "eval", "model": {"protocol": PROTOCOL}}
        trace = first + last + [held] * 36
        audit_trace(plan, row, trace)
        trace[-36] = dict(held, force_L_N="0")
        with self.assertRaisesRegex(RuntimeError, "Retention mismatch"):
            audit_trace(plan, row, trace)
        row["decision"]["dx_mm"] = 0
        with self.assertRaisesRegex(RuntimeError, "Action mismatch"):
            audit_trace(plan, row, trace)

    def test_boundary_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "plan.json"
            path.write_text("{}")
            rows = [trial(i, "open_loop", bool(i)) for i in (0, 1)]
            report(path, {"protocol": "test", "stage": "boundary", "cases": rows}, rows)
            summary = json.loads((path.parent / "summary.json").read_text())
            self.assertEqual(summary["by_xz"][0]["protocol_success_rate"], 0.5)
            self.assertNotIn("paired_vs_open_loop", summary)
            for name, count in (("trial_summary", 2), ("video_index", 2), ("xz_cells", 1)):
                with (path.parent / f"{name}.csv").open(newline="") as file:
                    self.assertEqual(len(list(csv.DictReader(file))), count)


if __name__ == "__main__":
    unittest.main()
