# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of probe geometry, matched retry timing, and reach-limited allocation."""

import unittest
from unittest.mock import patch

import numpy as np
from branch_xz_plan import make_case
from cbag3_motion import (
    BASE_ADVANCE_M,
    PROBE_DURATION_S,
    PROBE_M,
    RETRY_DURATION_S,
    Motion,
    Unreachable,
    iter_commands,
    long_case,
)
from plan import DISTANCES, DT, PULL_M, ArmFK, samples


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.near = make_case(ArmFK(), "near", 8001, 0, 0)
        cls.extended = long_case(8001, -45, -15)
        cls.limited = long_case(8003, -45, 0)

    def test_initial_and_pull_preserve_reference(self) -> None:
        motion = Motion(self.near)
        old = list(samples(self.near["segments"]))
        new = list(iter_commands(motion.initial + motion.finish()))
        self.assertEqual(len(new), round(7.7 / DT))
        for (phase, q, grip), (label, joints, command, base) in zip(old, new, strict=True):
            self.assertEqual((phase, grip), (label, command))
            np.testing.assert_array_equal(q, joints)
            np.testing.assert_array_equal(base, self.near["base"])

    def test_probe_preserves_closure_and_grip(self) -> None:
        motion = Motion(self.near)
        close = np.asarray(motion.initial[-1]["knots"][-1])
        start = motion.fk.fk(close)[0]
        before = motion.finish()
        parts = motion.probe()
        self.assertEqual([s["phase"] for s in parts], ["probe_load", "probe_hold", "probe_return", "probe_settle"])
        self.assertTrue(all(round(s["duration_s"] / DT) >= 18 for s in parts))
        data = list(iter_commands(parts))
        self.assertEqual(len(data), round(PROBE_DURATION_S / DT))
        self.assertTrue(all(cmd == -1 and np.array_equal(base, motion.base) for _, _, cmd, base in data))
        np.testing.assert_allclose(motion.fk.fk(parts[1]["knots"][0])[0], start - [PROBE_M, 0, 0], atol=1e-6)
        np.testing.assert_array_equal(data[-1][1], close)
        self.assertEqual(before, motion.finish())

    def test_equivalent_world_goal_after_repositioning(self) -> None:
        arm, team = Motion(self.extended), Motion(self.extended)
        arm_parts, arm_info = arm.retry(10, 0, False)
        team_parts, team_info = team.retry(10, 0, True)
        self.assertEqual(arm_info["base_dx_mm"], 0)
        self.assertEqual(team_info["reason"], "extension_margin")
        self.assertGreater(team_info["allocated_reserve_rad"], team_info["stationary_reserve_rad"])
        np.testing.assert_allclose(team.base - arm.base, [BASE_ADVANCE_M, 0, 0], atol=1e-12)
        np.testing.assert_array_equal(arm.target, team.target)
        for plan, parts in ((arm, arm_parts), (team, team_parts)):
            self.assertEqual(len(list(iter_commands(parts))), round(RETRY_DURATION_S / DT))
            wrist = plan.fk.fk(parts[-1]["knots"][-1])[0] + plan.base
            np.testing.assert_allclose(wrist, arm.target, atol=1e-3)
            end = plan.fk.fk(plan.finish()[-1]["knots"][-1])[0] + plan.base
            np.testing.assert_allclose(end, arm.target - [PULL_M, 0, 0], atol=1e-3)
        held = []
        for phase, q, grip, ref in iter_commands(team_parts):
            if phase == "retry_base":
                self.assertEqual(grip, 1)
                held.append(team.fk.fk(q)[0] + ref)
        self.assertTrue(held)
        self.assertLess(np.linalg.norm(np.array(held) - held[0], axis=1).max(), 0.001)

    def test_reach_failure_does_not_advance_state(self) -> None:
        motion = Motion(self.limited)
        first, base, finish = motion.target.copy(), motion.base.copy(), motion.finish()
        with self.assertRaises(Unreachable):
            motion.retry(10, 0, False)
        np.testing.assert_array_equal(motion.base, base)
        np.testing.assert_array_equal(motion.target, first)
        self.assertEqual(motion.finish(), finish)
        parts, info = motion.retry(10, 0, True)
        self.assertEqual(info["reason"], "arm_ik_failed")
        self.assertEqual(info["base_dx_mm"], 50)
        probe = motion.probe()
        extra, _ = motion.retry(10, 0, True)
        np.testing.assert_allclose(motion.target, first + [0.02, 0, 0])
        data = list(iter_commands(motion.initial + parts + probe + extra + motion.finish()))
        self.assertEqual(len(data), round((7.7 + PROBE_DURATION_S + 2 * RETRY_DURATION_S) / DT))

    def test_no_privileged_inputs_or_unnecessary_flight(self) -> None:
        motion = Motion({key: self.near[key] for key in ("segments", "base")})
        start = motion.target.copy()
        _, info = motion.retry(-10, 15, True)
        self.assertEqual(info["base_dx_mm"], 0)
        np.testing.assert_allclose(motion.target, start + [-0.01, 0, 0.015])
        np.testing.assert_array_equal(motion.base, self.near["base"])

    def test_long_case_restores_distance_table_on_failure(self) -> None:
        original = DISTANCES.copy()
        with patch("cbag3_motion.make_case", side_effect=RuntimeError("IK failed")):
            with self.assertRaisesRegex(RuntimeError, "IK failed"):
                long_case(8003, -45, 15)
        self.assertEqual(original, DISTANCES)
        self.assertNotIn("cbag3_long", DISTANCES)


if __name__ == "__main__":
    unittest.main()
