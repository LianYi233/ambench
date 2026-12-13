# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for paired accounting and replay of saved CPU trajectories."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from branch_xz_plan import COLLISION_GUARD, SETTLE_GUARD
from cbag2d_analyze import write_csv
from cbag3_analyze import aggregate, analyze, audit, compare, verify
from cbag3_plan import PROTOCOL, design, get_case, initial
from cbag3_run import execute, measurements
from plan import DT, ArmFK, digest, write_json
from test_cbag3_policy import sensor


def result(pair, method, retained, status="VALID", **extras):
    return {
        "method": method,
        "pair": pair,
        "path_key": pair,
        "status": status,
        "physical_retention_label": retained,
        "prefix_sha256": "same",
        "probe_count": 0,
        "probe_separation_over_20mm": False,
        "n_reclosures": 0,
        "commanded_base_dx_mm": 0,
        "motor_upper_sat_steps": 0,
        "branch_contact_step_count": 0,
        "elapsed_s": 8.0,
        **extras,
    }


def save_trial(root, plan, sha, case, loaded_force):
    """Record real joint references, a synthetic steady grip and a successful pull."""
    fk = ArmFK()
    limits = np.column_stack([fk.lo, fk.hi])
    target = case["fruit_root_m"][0]
    frames = 1

    def step(tick, phase, q, grip, attempt, dz, base):
        force = 0.8 if grip < 0 else 0.0
        if phase == "probe_hold":
            force = loaded_force
        pulled = 0.04 if phase == "retain" else 0.0
        return {
            **sensor(phase, force, (fk.fk(q)[0] + base)[0]),
            "t_s": tick * DT,
            "attempt": attempt,
            "gripper_cmd": grip,
            **{f"q_ref_{i}": v for i, v in enumerate(q)},
            **{f"base_ref_{i}": v for i, v in enumerate(base)},
            "base_pos_0": base[0],
            "force_L_N": force,
            "force_R_N": force,
            "fruit_pos_0": target - pulled,
            "valid_grasp": int(pulled > 0),
            "fruit_root_displacement_m": pulled,
            "anchor_separation_m": pulled,
            "motor_max_fraction": None,
            "motor_upper_sat_fraction": None,
            "branch_robot_force_sum_N": 0,
            "branch_max_position_drift_m": 0,
            "contact_robot_Peduncle_N": 0,
            "contact_robot_BranchMain_N": 0,
            "contact_robot_BranchLateral_N": 0,
            **{f"fruit_relative_center_{i}": 0 for i in range(3)},
            **{f"fruit_relative_quat_{i}": int(i == 3) for i in range(4)},
        }

    def record(tick, row, stopped):
        nonlocal frames
        frames += int(tick % 4 == 0 or stopped)

    trace, outcome = execute(case, plan, True, limits, 30, step, record)
    folder = root / "trials" / case["id"]
    write_json(folder / "geometry.json", {"layout": case["layout"]})
    path = folder / "trajectory.csv"
    write_csv(path, trace)
    summary = {
        **{k: v for k, v in case.items() if k not in ("segments", "q0")},
        **measurements(trace, outcome, target),
        "soft_limits": limits.tolist(),
        "sim_fixed_base": False,
        "valid_reset": True,
        "protocol": plan["protocol"],
        "stage": plan["stage"],
        "plan_sha256": sha,
        "frames_per_camera": frames,
        "video_files": {"scene": f"videos/{case['id']}_scene.mp4"},
        "trace_sha256": digest(path),
        "geometry_sha256": digest(folder / "geometry.json"),
    }
    write_json(folder / "summary.json", summary)
    return path, trace


class AnalysisTests(unittest.TestCase):
    def test_attempt_denominator_and_safety_counts(self):
        rows = [
            result(0, "probe", True, probe_count=1, probe_separation_over_20mm=True),
            result(1, "probe", False, motor_upper_sat_steps=2),
            result(2, "probe", None, "ABSTAIN", n_reclosures=2),
            result(3, "probe", None, "UNREACHABLE"),
            result(4, "probe", None, "COLLISION_ABORT", branch_contact_step_count=4, commanded_base_dx_mm=50),
            result(5, "probe", None, "INVALID_INIT", elapsed_s=0.1),
        ]
        stats = aggregate(rows)
        self.assertEqual((stats["planned"], stats["initialized"], stats["retained"]), (6, 5, 1))
        self.assertEqual(stats["retained_per_initialized"], 1 / 5)
        self.assertEqual(stats["mean_time_s"], 8)
        for key in (
            "probed",
            "probe_early_separation",
            "reclosed_twice",
            "base_commanded",
            "touched_branch",
            "saturated",
        ):
            self.assertEqual(stats[key], 1, key)
        self.assertIsNone(aggregate(rows[-1:])["retained_per_initialized"])
        self.assertIsNone(aggregate([])["mean_time_s"])

    def test_paired_counts_and_prefix_exclusions(self):
        rows = [
            result(1, "probe", True),
            result(1, "loop", None, "UNREACHABLE"),
            result(2, "probe", None, "ABSTAIN"),
            result(2, "loop", True),
            result(3, "probe", True),
            result(3, "loop", True),
            result(4, "probe", False),
            result(4, "loop", None, "COLLISION_ABORT"),
            result(5, "probe", True),
            result(5, "loop", None, "INVALID_INIT"),
            result(6, "probe", True),
            result(6, "loop", False, prefix_sha256="different"),
            result(7, "probe", True),
            result(7, "loop", False),
        ]
        (pair,) = compare(rows[::-1])
        self.assertEqual((pair["method"], pair["control"]), ("probe", "loop"))
        self.assertEqual((pair["paired"], pair["invalid_init"], pair["unmatched_prefix"]), (5, 1, 1))
        self.assertEqual((pair["wins"], pair["losses"], pair["both"], pair["neither"], pair["net"]), (2, 1, 1, 1, 1))
        with self.assertRaisesRegex(RuntimeError, "Repeated method"):
            compare(rows + rows[:1])
        (incomplete,) = compare(
            [result(9, "probe", False, prefix_sha256=""), result(9, "loop", False, prefix_sha256="")]
        )
        self.assertEqual((incomplete["paired"], incomplete["unmatched_prefix"]), (0, 1))
        # Presetting the initial depth intentionally changes this control's trajectory.
        (biased,) = compare(
            [result(8, "direct", False), result(8, "preset_forward", True, path_key="biased", prefix_sha256="other")]
        )
        self.assertEqual((biased["paired"], biased["wins"]), (1, 1))

    def test_saved_motion_replay_and_reports(self):
        trials = [
            t
            for t in design("pilot")
            if t["regime"] == "near"
            and t["seed"] == 8001
            and t["x_mm"] == -45
            and t["method"] in ("probe", "team_probe")
        ]
        self.assertEqual(len(trials), 2)
        plan = {
            "protocol": PROTOCOL,
            "stage": "pilot",
            "trials": trials,
            "model": {},
            "paths": {trials[0]["path_key"]: initial(trials[0])},
            "camera_names": ["scene"],
            "settle_guard": SETTLE_GUARD,
            "collision_guard": COLLISION_GUARD,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "plan.json"
            write_json(path, plan)
            sha = digest(path)
            # The two trials match until the first decision, then diverge under load.
            hashes = set()
            for t, loaded_force in zip(trials, (0.8, 0.7), strict=True):
                case = get_case(plan, t["id"])
                trajectory, trace = save_trial(root, plan, sha, case, loaded_force)
                hashes.add(digest(trajectory))
            self.assertEqual(len(hashes), 2)
            with redirect_stdout(io.StringIO()):
                analyze(path, plan, sha, videos=False)
            report = json.loads((root / "summary.json").read_text())
            self.assertEqual(report["pairs"][0]["both"], 1)
            self.assertEqual(report["by_method"]["probe"]["probed"], 1)
            for name, count in (("trial_summary", 2), ("decisions", 4), ("paired_summary", 1)):
                with (root / f"{name}.csv").open(newline="") as file:
                    records = list(csv.DictReader(file))
                self.assertEqual(len(records), count)
                if name == "trial_summary":
                    self.assertEqual(records[0]["prefix_sha256"], records[1]["prefix_sha256"])
                    self.assertEqual(len(records[0]["prefix_sha256"]), 64)
                if name == "decisions":
                    self.assertEqual([r["kind"] for r in records], ["probe", "pull"] * 2)

            cid = case["id"]
            summary = verify(root, plan, sha, cid, videos=False)
            with self.assertRaisesRegex(RuntimeError, "Missing video"):
                verify(root, plan, sha, cid, videos=True)
            with self.assertRaisesRegex(RuntimeError, "replay mismatch"):
                audit(case, plan, dict(summary, physical_retention_label=False), trajectory)
            with self.assertRaisesRegex(RuntimeError, "replay mismatch"):
                audit(case, plan, dict(summary, events=summary["events"][:1]), trajectory)
            with self.assertRaisesRegex(RuntimeError, "replay mismatch"):
                audit(case, plan, dict(summary, probe_separation_over_20mm=True), trajectory)
            for field, value, reason in (("q_ref_0", 99, "Motion mismatch"), ("retry_dx_mm", 10, "Wrong offset")):
                write_csv(trajectory, [{**trace[0], field: value}, *trace[1:]])
                with self.assertRaisesRegex(RuntimeError, reason):
                    audit(case, plan, summary, trajectory)
            write_csv(trajectory, trace[:-1])
            with self.assertRaisesRegex(RuntimeError, "Truncated trajectory"):
                audit(case, plan, summary, trajectory)
            with self.assertRaisesRegex(RuntimeError, "Corrupted trajectory"):
                verify(root, plan, sha, cid, videos=False)


if __name__ == "__main__":
    unittest.main()
