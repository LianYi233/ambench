# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for first-decision replay, pairing, and isolation of historical labels."""

import csv
import io
import tempfile
import unittest
from itertools import product
from pathlib import Path

from cbag2d_plan import case_id
from cbag2d_policy import GRID, LEVELS, SEEDS, build_model
from cbag3_policy import observe
from cbag3_replay import (
    FIRST_STEPS,
    SENSORS,
    action_counts,
    closure,
    paired_scene,
    proposals,
)
from plan import DT, write_json

GROUP = ("near", 7904, -20, 0)


def example_trace(retained: bool) -> bytes:
    """Two episodes can have the same first grip but different outcomes after pulling."""
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow((
        "phase",
        "attempt",
        "t_s",
        *SENSORS,
        "fruit_pos_0",
        "valid_grasp",
        "force_L_N",
        "force_R_N",
        "anchor_separation_m",
    ))
    sensors = dict.fromkeys(SENSORS, 0.0)
    sensors.update(net_contact_1=1.2, net_contact_4=-1.2, gripper_width_m=0.042)
    for tick in range(1, 925):
        post = tick > FIRST_STEPS
        success = post and retained
        phase = "close" if not post else ("pull" if tick <= 804 else "retain")
        writer.writerow(
            (phase, 0, tick * DT, *sensors.values(), 0.96 if success else 1, int(success), 1, 1, 0.04 if success else 0)
        )
    return stream.getvalue().encode()


class ReplayTests(unittest.TestCase):
    def setUp(self) -> None:
        records = {
            (level, seed, x, z): ((1.2, 1.0, 42.0), True, 0.7) for level, seed, (x, z) in product(LEVELS, SEEDS, GRID)
        }
        self.model = build_model(records, SEEDS)

    def test_closure_excludes_outcome_data(self) -> None:
        lines = example_trace(True).splitlines(keepends=True)
        with self.assertRaisesRegex(RuntimeError, "prefix"):
            closure(lines)
        rows = closure(lines[: FIRST_STEPS + 1])
        self.assertEqual(len(rows), 72)
        self.assertEqual(set(rows[0]), {"phase", "attempt", *SENSORS})
        self.assertNotIn("valid_grasp", rows[0])
        self.assertNotIn("fruit_pos_0", rows[0])

    def test_compare_identical_prefixes_only(self) -> None:
        plan = dict(model=self.model, methods=("open_loop", "force_gate"), protocol="example")
        cases = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for method in plan["methods"]:
                cid = case_id("eval", GROUP, method)
                cases[cid] = dict(
                    id=cid,
                    method=method,
                    level="near",
                    seed=7904,
                    depth_error_mm=-20,
                    height_from_bbox_center_mm=0,
                    fruit_root_m=[1.0, 0.0, 1.0],
                    base=[0.0, 0.0, 1.0],
                )
                folder = root / "trials" / cid
                folder.mkdir(parents=True)
                retained = method == "open_loop"
                raw = example_trace(retained)
                path = folder / "trajectory.csv"
                path.write_bytes(raw)
                obs = observe(closure(raw.splitlines(keepends=True)[: FIRST_STEPS + 1]))
                write_json(
                    folder / "summary.json",
                    dict(
                        **cases[cid],
                        status="VALID",
                        protocol="example",
                        stage="eval",
                        plan_sha256="test",
                        decision=dict(retry=False, dx_mm=0, dz_mm=0),
                        retry_executed=False,
                        pull_complete=True,
                        retained_grasp=retained,
                        physical_retention_label=retained,
                        observable_closure_features=obs
                    ),
                )
            observation, _, archived = paired_scene(root, plan, "test", cases, GROUP)
            self.assertEqual(archived, {"open_loop": True, "force_gate": False})
            actions = proposals(self.model, "near", observation)
            self.assertEqual(actions["probe"], actions["team_probe"])
            self.assertEqual(actions["direct"]["kind"], "pull")
            with self.assertRaisesRegex(RuntimeError, "Wrong plan"):
                paired_scene(root, plan, "bad", cases, GROUP)
            path.write_bytes(raw.replace(b"close", b"other", 1))
            with self.assertRaisesRegex(RuntimeError, "Unpaired first contact"):
                paired_scene(root, plan, "test", cases, GROUP)

    def test_probe_counts_describe_prior_labels(self) -> None:
        rows = [
            dict(kind=kind, method="probe", v1_direct_retained=label)
            for kind, label in (("probe", True), ("probe", False), ("pull", True))
        ]
        counts = action_counts(rows, "probe")
        self.assertEqual(counts["n_scenes"], 3)
        self.assertEqual(counts["probe"], 2)
        self.assertEqual(counts["probe_on_archived_direct_success"], 1)
        self.assertEqual(counts["probe_on_archived_direct_failure"], 1)


if __name__ == "__main__":
    unittest.main()
