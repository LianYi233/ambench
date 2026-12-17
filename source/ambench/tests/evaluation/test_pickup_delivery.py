# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Regression for a fruit falling into the bin without any gripper intervention."""

import importlib.util
import unittest
from pathlib import Path

import torch

_SOURCE = Path(__file__).resolve().parents[2] / "ambench" / "evaluation" / "lemon_delivery.py"
_SPEC = importlib.util.spec_from_file_location("lemon_delivery", _SOURCE)
_delivery = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_delivery)


class PickupDeliveryTest(unittest.TestCase):
    def test_prior_grasp_required(self):
        # Falling, single-finger, no co-motion, real pickup, already in bin, invalid force.
        valid = torch.ones(6, dtype=torch.bool)
        evidence = _delivery.update_pickup_evidence(
            ~valid,
            torch.tensor([False, True, False, True, True, True]),
            valid,
            torch.tensor([False, False, False, False, True, False]),
            torch.tensor([[0, 0], [2, 0], [2, 2], [2, 2], [2, 2], [float("inf"), 2]]),
            0.05,
        )
        self.assertEqual(evidence.tolist(), [False, False, False, True, False, False])
        forces = torch.zeros(6, 2)
        evidence = _delivery.update_pickup_evidence(evidence, ~valid, valid, valid, forces, 0.05)
        steps = torch.zeros(6, dtype=torch.long)
        for frame in range(40):
            if frame == 2:
                forces[3, 0] = 1.0
            else:
                forces[3, 0] = 0.0
            steps, inside, released, success = _delivery.update_lemon_delivery(
                torch.full((6, 3), 0.1),
                torch.full((6, 3), 0.2),
                forces,
                steps,
                torch.zeros(3),
                torch.ones(3),
                valid,
                required_steps=37,
                pickup_verified=evidence,
                release_force_threshold_n=0.05,
            )
            self.assertTrue(inside[0] and released[0])
            self.assertEqual(success.tolist(), [False, False, False, frame == 39, False, False])
