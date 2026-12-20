# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Online base-position interpolation for one WholeBody policy call."""

from __future__ import annotations

import numpy as np
from wb_b_plans import CHUNK, STRIDE

VARIANTS = ("C0", "C1", "C2", "C3")
BLEND_WEIGHTS = (0.75, 0.5, 0.25)


def make_block(
    variant: str,
    predictions: np.ndarray,
    linear: np.ndarray,
    previous: np.ndarray | None,
) -> np.ndarray:
    """Return 150 commands at 120 Hz using only current and previous predictions.

    Both predictions are absolute 50-target policy outputs in the same frame.
    Pass None on the first call after reset. Later calls follow 25 executed
    targets. All variants keep the original quaternion, joints and gripper.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown online variant: {variant}")
    for name, values, count in (
        ("predictions", predictions, 50),
        ("linear", linear, CHUNK * STRIDE),
        ("previous", previous, 50),
    ):
        if name == "previous" and values is None:
            continue
        if (
            not isinstance(values, np.ndarray)
            or values.shape != (count, 12)
            or values.dtype != np.float32
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Expected finite float32 {name} with shape ({count}, 12)")
    if not np.array_equal(linear[STRIDE - 1 :: STRIDE, :3], predictions[:CHUNK, :3]):
        raise ValueError("Linear base endpoints disagree with predictions")

    result = linear.copy()
    if variant == "C0":
        return result

    from scipy.interpolate import CubicHermiteSpline, PchipInterpolator

    xyz = predictions[:, :3].copy()
    if previous is not None:
        if variant == "C3":
            # Old targets 26–28 overlap new targets 1–3. Target 4 is fully new.
            n = len(BLEND_WEIGHTS)
            old = np.asarray(BLEND_WEIGHTS, dtype=np.float32)[:, None]
            xyz[:n] = old * previous[CHUNK : CHUNK + n, :3] + (1 - old) * xyz[:n]
        # All variants executed targets 24 and 25 unchanged. Use them to
        # estimate the incoming slope at step zero without replaying either.
        xyz = np.vstack((previous[CHUNK - 2 : CHUNK, :3], xyz))

    history = 2 if previous is not None else 0
    steps = (np.arange(len(xyz)) + 1 - history) * STRIDE
    curve = PchipInterpolator(steps, xyz, axis=0)
    if variant == "C2":
        slopes = curve.derivative()(steps)
        if previous is not None:
            slopes[history - 1] = 0
        slopes[history + CHUNK - 1] = 0
        curve = CubicHermiteSpline(steps, xyz, slopes, axis=0)

    # Preserve the executor's first transition from the initial hold only.
    start = STRIDE if previous is None else 0
    result[start:, :3] = curve(np.arange(start + 1, len(result) + 1))
    return result
