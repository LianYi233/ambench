"""CPU-only planning, provenance and resume tests for the one-regrasp pilot."""

import csv
import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np
from branch_xz_plan import make_case, video_paths
from cbag2d_plan import (
    ACTIONS,
    RETRY_DURATION_S,
    SEEDS,
    case_id,
    check_plan,
    checksum,
    conditions,
    identity,
    retry_segments,
    verify_case,
)
from cbag2d_policy import FEATURES, GRID, LEVELS, METHODS, SEEDS as TRAIN_SEEDS, build_model
from plan import DT, ArmFK, digest, write_json


class PlanningTests(unittest.TestCase):
    def test_pairing_and_seeds(self) -> None:
        seeds = [*TRAIN_SEEDS, *SEEDS["smoke"], *SEEDS["boundary"], *SEEDS["eval"]]
        self.assertEqual(len(seeds), len(set(seeds)))
        for stage, expected in (("smoke", 12), ("boundary", 112), ("eval", 360)):
            methods = METHODS if stage != "boundary" else ["open_loop"]
            ids = {case_id(stage, group, method) for group, method in product(conditions(stage), methods)}
            self.assertEqual(len(ids), expected)
        self.assertEqual(set(ACTIONS), set(product((-10, 0, 10), (-15, 0, 15))))

    def test_relative_command_and_timing(self) -> None:
        fk = ArmFK()
        case = make_case(fk, *conditions("smoke")[1])
        target = np.array(case["nominal_target_ee_world_m"]) - case["base"]
        for dx, dz in ((0, 0), (10, -15), (-10, 15)):
            segments = retry_segments(fk, case, dx, dz)
            self.assertAlmostEqual(sum(s["duration_s"] for s in segments[:-2]), RETRY_DURATION_S)
            reached = fk.fk(np.asarray(segments[-3]["knots"][-1]))[0]
            np.testing.assert_allclose(1000 * (reached - target), [dx, 0, dz], atol=0.1)
        with self.assertRaisesRegex(RuntimeError, "lattice"):
            retry_segments(fk, case, 11, 0)

    def test_manifest_and_resume(self) -> None:
        records = {
            (level, seed, x, z): ((1.4, 0.8, 35.0), True, 0.8)
            for level, seed, (x, z) in product(LEVELS, TRAIN_SEEDS, GRID)
        }
        model = build_model(records, TRAIN_SEEDS)
        fk = ArmFK()
        cases = []
        for group in conditions("smoke"):
            case = make_case(fk, *group)
            for method in METHODS:
                cases.append({**case, "id": case_id("smoke", group, method), "method": method})
        plan = {**identity("smoke", model), "model": model, "cases": cases, "cases_sha256": checksum(cases)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "plan.json"
            write_json(path, plan)
            check_plan(path)
            case = cases[0]
            cid = case["id"]
            directory = root / "trials" / cid
            directory.mkdir(parents=True)
            files = video_paths(cid, "VALID", False)
            for relative in files.values():
                f = root / relative
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(b"fixture")
            write_json(directory / "geometry.json", {})
            summary = {
                **case, "protocol": plan["protocol"], "plan_sha256": digest(path), "status": "VALID",
                "collision_abort": False, "retained_grasp": False, "physical_retention_label": False,
                "pull_complete": True, "closure_complete": True, "final_closure_complete": True,
                "observable_closure_features": dict(zip(FEATURES, (1.4, 0.8, 0.035))),
                "decision": {"dx_mm": 0, "dz_mm": 0, "retry": False}, "retry_executed": False,
                "video_tag": "false", "video_files": files, "elapsed_s": 7.7, "frames_per_camera": 232,
            }
            write_json(directory / "summary.json", summary)
            trajectory = directory / "trajectory.csv"
            with trajectory.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(("t_s", "attempt", "retry_dx_mm", "retry_dz_mm"))
                writer.writerows((i * DT, 0, 0, 0) for i in range(1, 925))
            self.assertFalse(verify_case(path, cid)["retained_grasp"])
            trajectory.write_text(trajectory.read_text().replace("7.7,0,0,0", "7.7,0,10,0"))
            with self.assertRaisesRegex(RuntimeError, "shift mismatch"):
                verify_case(path, cid)
            cases[0]["q0"][0] += 0.1
            write_json(path, plan)
            with self.assertRaisesRegex(RuntimeError, "Modified cases"):
                check_plan(path)


if __name__ == "__main__":
    unittest.main()
