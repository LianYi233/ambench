# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for the supplemental direct pulls and their reporting."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path

import cbag2d_plan as planner
from cbag2d_grid.grid_complete import NEW, OLD, SEEDS, X, Z, diagnostic, select_missing
from cbag2d_grid.inspect_grid import write_inspector
from cbag2d_grid.plot_grid import observations, read, summary, write


def fixture(directory: Path, cells: tuple, status: str = "VALID") -> Path:
    """Write a temporary paired summary and force table, without any simulator inputs."""
    directory.mkdir()
    rows, probes = [], []
    for level, seed, (x, z) in product(planner.LEVELS, SEEDS, cells):
        cid = planner.case_id("boundary", (level, seed, x, z), "open_loop")
        held = status == "VALID" and level == "near"
        rows.append(
            dict(
                id=cid,
                level=level,
                seed=seed,
                method="open_loop",
                depth_error_mm=x,
                height_from_bbox_center_mm=z,
                status=status,
                retry_executed=False,
                elapsed_s=7.7,
                decision_dx_mm=0,
                decision_dz_mm=0,
                retained_grasp=held,
                physical_retention_label=held if status == "VALID" else None,
                final_fruit_pullback_mm=25,
                final_anchor_separation_m=0.04 if held or seed == 7806 else 0.01,
            )
        )
        probes.append(dict(id=cid, double_fz_N=0.5, fall_m=0.15 if not held else 0))
    write(directory / "force_direction.csv", probes)
    table = directory / "trial_summary.csv"
    write(table, rows)
    return table


class GridTests(unittest.TestCase):
    def test_complement_preserves_the_plan(self) -> None:
        self.assertEqual(set(OLD), set(planner.BOUNDARY))
        initial = set(planner.conditions("boundary"))
        with select_missing():
            added = set(planner.conditions("boundary"))
            self.assertEqual(len(added), 84)
            self.assertFalse(added & initial)
            self.assertEqual(initial | added, set(product(planner.LEVELS, SEEDS, X, Z)))
        self.assertEqual(len(planner.conditions("boundary")), 112)

    def test_uses_the_last_eighteen_samples_from_first_close(self) -> None:
        trace = [dict(phase="close", attempt=0, net_contact_2=i, net_contact_5=-1) for i in range(72)]
        trace.append(dict(phase="retain", fruit_pos_2=1.0))
        trial = dict(status="VALID", id="synthetic", fruit_root_m=[0, 0, 1.15])
        result = diagnostic(trial, trace)
        self.assertEqual(result["double_fz_N"], 61.5)
        self.assertAlmostEqual(result["fall_m"], 0.15)
        self.assertIsNone(diagnostic(dict(status="INVALID_INIT", id="synthetic"), [])["double_fz_N"])

    def test_reject_duplicate_mixed_or_incomplete_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            table = fixture(Path(tmp) / "fill", NEW)
            rows = read(table)
            for first in (
                rows[1],
                dict(rows[0], seed="7701"),
                dict(rows[0], retry_executed="True"),
                dict(rows[0], method="cbag_2d"),
                dict(rows[0], physical_retention_label="False"),
            ):
                write(table, [first, *rows[1:]])
                with self.assertRaises(ValueError):
                    observations(table, NEW, "fill")
            write(table, rows[:-1])
            with self.assertRaises(ValueError):
                observations(table, NEW, "fill")

    def test_only_completed_pulls_count_toward_measured_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            out = Path(tmp)
            base = observations(fixture(out / "baseline", OLD), OLD, "boundary")
            summary(out, base, [])
            table = read(out / "boundary_positions.csv")
            self.assertEqual(sum(row["本轮状态"] == "待测" for row in table), 21)
            self.assertEqual(sum(row["夹稳比例"] == "" for row in table), 21)
            write_inspector(out, base, [], [])
            self.assertIn(base[0]["id"], (out / "explore.html").read_text(encoding="utf-8"))
            for status in ("COLLISION_ABORT", "INVALID_INIT", "VALID"):
                extra = observations(fixture(out / status, NEW, status), NEW, "fill")
                summary(out, base + extra, [])
                stats = json.loads((out / "coverage.json").read_text())
                self.assertEqual(stats["positions_attempted"], 49)
                self.assertEqual(stats["trials_recorded"], 196)
                self.assertEqual(stats["all_positions_measured"], status == "VALID")
                self.assertEqual(stats["trials_valid"], 196 if status == "VALID" else 112)
                self.assertEqual(stats["success_rate_completed"], 0.5)
                self.assertEqual(
                    stats["protocol_rate_excluding_invalid_init"], 56 / 196 if status == "COLLISION_ABORT" else 0.5
                )
                if status == "VALID":
                    self.assertEqual(stats["n_by_outcome"], {"夹稳": 98, "留枝": 49, "掉果": 49})


if __name__ == "__main__":
    unittest.main()
