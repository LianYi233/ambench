# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise the command-line runner with a temporary CPU-only probe."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_DRIVER = Path(__file__).resolve().parents[1] / "check_lemon_seeds.py"
_FAKE_PROBE = """
import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--seeds", nargs="+", type=int)
parser.add_argument("--output", type=Path)
parser.add_argument("--device")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--enable_cameras", action="store_true")
args = parser.parse_args()
assert args.headless and args.enable_cameras and args.device == "cuda:0"
assert args.output.is_absolute() and not args.output.exists()
assert os.environ["AMBENCH_GRIPPER_CONTACTS"] == "1"
assert os.environ["AMBENCH_LEMON_CONTACT_MODEL"] == "compliant"
assert os.environ["JAX_PLATFORMS"] == "cpu"
print("mock worker starting")
with args.output.open("x") as stream:
    for i, seed in enumerate(args.seeds):
        row = dict(seed=seed, passed=seed == 2025, reason="pass" if seed == 2025 else "drop",
                   initial_xyz_m=[0.0, 0.0, 1.0], max_drop_m=0.0 if seed == 2025 else 0.31,
                   first_drop_s=None if seed == 2025 else 0.108)
        if seed == 2024:
            row.update(initial_xyz_m=None, first_drop_s=None, max_drop_m=None, reason="invalid")
        if seed == 111:
            row["seed"] = 2024
        stream.write(json.dumps(row) + "\\n")
        if seed == 222:
            print("worker failed")
            raise SystemExit(7)
"""


class SeedMatrixTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        scripts = self.root / "scripts/flight_aware"
        scripts.mkdir(parents=True)
        self.driver = scripts / _DRIVER.name
        shutil.copyfile(_DRIVER, self.driver)
        (scripts / "probe_lemon_initialization.py").write_text(_FAKE_PROBE, encoding="utf-8")

    def invoke(self, *options: str, expected_code: int = 0) -> dict:
        env = os.environ.copy()
        env.pop("CUDA_VISIBLE_DEVICES", None)
        process = subprocess.run(
            [sys.executable, str(self.driver), *options], env=env, text=True, capture_output=True, check=False
        )
        self.assertEqual(process.returncode, expected_code, process.stderr + process.stdout)
        folder = Path(process.stdout.splitlines()[0].removeprefix("RESULT_DIR="))
        for log in folder.glob("*.log"):
            self.assertIn("mock worker starting", log.read_text(encoding="utf-8"))
        return json.loads((folder / "summary.json").read_text(encoding="utf-8"))

    def test_default_matrix_and_reference_positions(self) -> None:
        meta = {"metadata": {"Num envs": 1, "Seed": 2000}}
        (self.root / "eval_summary.json").write_text(json.dumps(meta), encoding="utf-8")
        lines = []
        for idx, z in ((25, 1.003), (29, 1.006)):
            row = dict(rollout_idx=idx, timestep=1, pose_valid=True, lemon_pos_w=[0, 0, z])
            lines.append(json.dumps(row))
            lines.append(json.dumps(dict(row, timestep=2, lemon_pos_w=[0, 0, 9])))
        (self.root / "task_diagnostics.jsonl").write_text("\n".join(lines), encoding="utf-8")
        report = self.invoke("--reference-results", str(self.root))
        self.assertEqual(report["cuda_visible_devices"], "0")
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["requested"], 20)
        self.assertEqual(len(report["workers"]), 11)
        self.assertEqual(report["workers"][-1]["seeds"], [2025, 2029] * 5)
        counts = {(row["start"], row["seed"]): row for row in report["counts"]}
        self.assertEqual(counts["fresh", 2025]["matched"], 5)
        self.assertEqual(counts["fresh", 2029]["mismatched"], 5)
        self.assertEqual(counts["fresh", 2029]["matched_drops"], 0)
        self.assertEqual(counts["reset", 2025]["passed"], 4)
        self.assertEqual(counts["reset", 2029]["drops"], 5)

    def test_invalid_observation_is_preserved(self) -> None:
        report = self.invoke("--seeds", "2024", "--mode", "fresh", "--repeats", "1")
        self.assertEqual(report["counts"][0]["failed"], 1)
        self.assertEqual(report["counts"][0]["unverified"], 1)
        self.assertEqual(report["counts"][0]["drops"], 0)
        self.assertEqual(report["workers"][0]["observations"][0]["reason"], "invalid")

    def test_partial_exit_and_unexpected_seed_stop_early(self) -> None:
        report = self.invoke("--seeds", "222", "2029", "--mode", "sequence", "--repeats", "1", expected_code=1)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["workers"][0]["exit_code"], 7)
        self.assertEqual(len(report["workers"][0]["observations"]), 1)
        report = self.invoke("--seeds", "111", "2029", expected_code=1)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(len(report["workers"]), 1)
        self.assertEqual(report["counts"], [])
