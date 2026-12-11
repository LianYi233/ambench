"""CPU-only checks for contact policy calibration and held-out scoring."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from cbag2d_policy import ACTIONS, FEATURES, GRID, LEVELS, METHODS, SEEDS, build_model, decide, fit, offline_summary


class PolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        # A single distinctive position, one horizontal success, and one
        # equally good diagonal alternative with more motor headroom.
        self.records = {}
        for level in LEVELS:
            for seed in SEEDS:
                for x, z in GRID:
                    obs = (1.5, 0.9, 39.0) if (x, z) == (-40, 0) else (0.0, 0.0, 8.0)
                    label = x == -30 and z in (0, 15)
                    peak = 1.0 if label and z == 0 else 0.7
                    self.records[level, seed, x, z] = obs, label, peak
        self.model = json.loads(json.dumps(build_model(self.records, SEEDS)))
        self.features = dict(zip(FEATURES, (1.5, 0.9, 0.039)))

    def test_decisions_and_no_privileged_features(self) -> None:
        results = {}
        for method in METHODS:
            action = decide(self.model, method, "near", self.features)
            extra = dict(self.features, seed=7777, fruit_pos_0=100.0, retained_label=True, force_L_N=42)
            self.assertEqual(action, decide(self.model, method, "near", extra))
            results[method] = action["dx_mm"], action["dz_mm"]
            self.assertIn(results[method], ACTIONS)
        self.assertEqual(results["cbag_1d"], (0, 0))
        self.assertEqual(results["cbag_2d"], (10, 0))
        self.assertEqual(results["cbag_flight"], (10, 15))

    def test_ambiguous_and_bad_observations(self) -> None:
        empty = dict(zip(FEATURES, (0.0, 0.0, 0.008)))
        action = decide(self.model, "cbag_2d", "near", empty)
        self.assertAlmostEqual(action["posterior_effective_cells"], 48)
        self.assertTrue(decide(self.model, "force_gate", "near", empty)["retry"])
        self.assertEqual(decide(self.model, "fixed_forward", "near", empty)["dx_mm"], 10)
        self.assertFalse(decide(self.model, "open_loop", "near", empty)["retry"])
        with self.assertRaises(ValueError):
            decide(self.model, "cbag_2d", "near", dict(empty, net_min_force_median_N=float("nan")))

    def test_fold_exclusion_and_unseen_actions(self) -> None:
        folds = offline_summary(self.records)["held_out"]
        for seed, fold in folds.items():
            self.assertNotIn(int(seed), fold["train_seeds"])
            self.assertEqual(fold["methods"]["fixed_forward"]["unsupported"], 14)
            for counts in fold["methods"].values():
                self.assertEqual(counts["supported"] + counts["unsupported"], 98)
        # Change holdout labels. The held-out decisions must remain unchanged.
        for key, (obs, label, peak) in self.records.items():
            if key[1] == 7700:
                self.records[key] = obs, not label, 0.99
        after = offline_summary(self.records)["held_out"]["7700"]["methods"]
        for method, before in folds["7700"]["methods"].items():
            for field in ("retry", "unsupported"):
                self.assertEqual(before[field], after[method][field])
            self.assertEqual(before["lookup_retained"] + after[method]["lookup_retained"], before["supported"])

    def test_csv_identity_and_completeness(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow([
                    "trial_id", "level", "seed", "X设定_mm", "Z设定_mm", "结果",
                    "闭合末弱侧净力中位数_N", "闭合末平衡度中位数", "闭合末夹爪开度中位数_mm", "回拉电机峰值_pct",
                ])
                for (level, seed, x, z), (obs, label, peak) in self.records.items():
                    cid = f"branchxz-{level}-x{x:+d}mm-z{z:+d}mm-s{seed}"
                    writer.writerow([cid, level, seed, x, z, "留存" if label else "掉果", *obs, 100 * peak])
            self.assertEqual(self.model, fit(path))
            lines = path.read_text().splitlines()
            for invalid in (lines[:-1], lines + lines[1:2], [s.replace("7700", "8888") for s in lines]):
                path.write_text("\n".join(invalid))
                with self.assertRaises(ValueError):
                    fit(path)


if __name__ == "__main__":
    unittest.main()
