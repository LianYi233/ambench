# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Offline interpolation controls for one frozen WholeBody policy trajectory."""

from __future__ import annotations

import numpy as np

HZ = 120
STRIDE = 6
CHUNK = 25
VARIANTS = ("B0", "B1", "B2", "B3")


def make_plans(linear: np.ndarray) -> dict[str, np.ndarray]:
    """Build four matched 120 Hz command streams from the recorded linear execution.

    Columns are base xyz in metres, unit wxyz, four arm joints in radians and
    gripper command. The first six samples include the initial transition from
    the environment's hold. All variants preserve it, every 20 Hz endpoint and
    the full orientation and gripper streams.

    PCHIP looks ahead to subsequent recorded targets, even across policy chunk
    boundaries. These plans are for offline replay only.
    """
    from scipy.interpolate import PchipInterpolator

    if linear.ndim != 2 or linear.shape[1] != 12 or len(linear) % STRIDE or len(linear) < 2 * STRIDE:
        raise ValueError("Expected at least two complete 6-step intervals of 12D commands.")
    if not np.issubdtype(linear.dtype, np.floating) or not np.isfinite(linear).all():
        raise ValueError("WholeBody commands must be finite floating-point values.")
    if not np.allclose(np.linalg.norm(linear[:, 3:7], axis=1), 1.0, rtol=0, atol=1e-4):
        raise ValueError("Expected unit wxyz command quaternions.")

    plans = {name: linear.copy() for name in VARIANTS}
    knots = np.arange(STRIDE - 1, len(linear), STRIDE)
    # Write only interior samples to retain the exact float32 endpoint values.
    interior = (knots[:-1, None] + np.arange(1, STRIDE)).ravel()
    for name, channels in (("B1", slice(0, 3)), ("B2", slice(7, 11))):
        smooth = PchipInterpolator(knots, linear[knots, channels], axis=0)(interior)
        plans[name][interior, channels] = smooth
        plans["B3"][interior, channels] = smooth
    return plans
