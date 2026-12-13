# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the fixed time horizon, sensor isolation and dual holdouts for the prefix diagnostic."""

import unittest

import numpy as np
from cbag2d_plan import conditions
from cbag3_policy import OBSERVABLES
from cbag3_prefix import CHANGES, PROFILE_MM, TICKS, folds, predict, prefix_features
from cbag3_replay import FIRST_STEPS
from test_cbag3_replay import example_trace


def synthetic_prefix(success: bool) -> list[bytes]:
    lines = example_trace(success).splitlines()
    prefix = [lines[0] + b",ee_ref_pos_0,ee_pos_0"]
    for tick, line in enumerate(lines[1 : FIRST_STEPS + TICKS + 1], 1):
        offset = tick - FIRST_STEPS
        reference = 1 - PROFILE_MM[offset - 1] / 1000 if offset > 0 else 1
        prefix.append(line + f",{reference},{reference if success else 1}".encode())
    return prefix


class PrefixTests(unittest.TestCase):
    def test_fixed_horizon_and_sensor_isolation(self):
        self.assertEqual(TICKS, 24)
        success, travel = prefix_features(synthetic_prefix(True))
        failure, stationary = prefix_features(synthetic_prefix(False))
        self.assertEqual(set(success), set(OBSERVABLES + CHANGES))
        self.assertEqual(success, failure)
        self.assertNotEqual(travel, stationary)
        trace = synthetic_prefix(True)
        with self.assertRaisesRegex(RuntimeError, "prefix"):
            prefix_features(trace + [trace[-1]])
        with self.assertRaisesRegex(RuntimeError, "reference"):
            prefix_features(trace[:-1] + [trace[-1].rsplit(b",", 2)[0] + b",1,1"])

    def test_disjoint_layout_and_position(self):
        rows = [dict(seed=s, x_mm=x, z_mm=z) for _, s, x, z in conditions("eval")]
        seen = np.zeros(len(rows))
        for train, test in folds(rows):
            self.assertEqual((train.sum(), test.sum()), (36, 2))
            for i in np.flatnonzero(test):
                for j in np.flatnonzero(train):
                    self.assertNotEqual(rows[i]["seed"], rows[j]["seed"])
                    self.assertNotEqual((rows[i]["x_mm"], rows[i]["z_mm"]), (rows[j]["x_mm"], rows[j]["z_mm"]))
            seen += test
        self.assertTrue(np.all(seen == 1))

    def test_other_test_samples_cannot_affect_fit(self):
        x = np.array([[-1, 1], [1, 1]])
        y = np.array([0, 1])
        other = np.array([[1, 1], [-10000, 4]])
        self.assertAlmostEqual(predict(x, y, x)[1], predict(x, y, other)[0])


if __name__ == "__main__":
    unittest.main()
