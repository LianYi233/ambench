# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for one policy block at a time, including the replan boundary."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wb_c_plans import BLEND_WEIGHTS, VARIANTS, make_block


def _predictions(offset: int) -> np.ndarray:
    t = np.arange(1, 51, dtype=np.float32) + offset
    actions = np.sin(t[:, None] * np.arange(1, 13, dtype=np.float32) * 0.05)
    actions[:, 0] = t
    actions[:, 3:7] = (1, 0, 0, 0)
    return actions


def _linear(current: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    goals = np.vstack((anchor, current[:25]))
    frac = np.arange(1, 7, dtype=np.float32)[None, :, None] / 6
    path = goals[:-1, None] * (1 - frac) + goals[1:, None] * frac
    return path.reshape(150, 12)


def test_start_and_channel_isolation():
    assert VARIANTS == ("C0", "C1", "C2", "C3")
    current = _predictions(0)
    linear = _linear(current, _predictions(-25)[24])
    current.flags.writeable = linear.flags.writeable = False
    plans = {v: make_block(v, current, linear, None) for v in VARIANTS}
    assert plans["C0"].tobytes() == linear.tobytes()
    assert not np.array_equal(plans["C1"], linear)
    np.testing.assert_array_equal(plans["C3"], plans["C1"])
    for path in plans.values():
        assert path.shape == (150, 12) and path.dtype == np.float32
        assert not np.shares_memory(path, linear)
        np.testing.assert_array_equal(path[:6], linear[:6])
        np.testing.assert_array_equal(path[5::6], linear[5::6])
        np.testing.assert_array_equal(path[:, 3:], linear[:, 3:])


def test_zero_slope_on_both_sides_of_switch():
    previous, current = _predictions(-25), _predictions(0)
    first = _linear(previous, _predictions(-50)[24])
    second = _linear(current, previous[24])
    # Uniform x knots -1, 0, 1. With zero tangent at 0, the adjacent Hermite
    # midpoints shift toward the common knot on both sides of the seam.
    for variant, expected in (("C1", 0.5), ("C2", 0.375)):
        left = make_block(variant, previous, first, None)
        right = make_block(variant, current, second, previous)
        assert left[-4, 0] == -expected
        assert right[2, 0] == expected
        np.testing.assert_array_equal(right[5::6], second[5::6])
        np.testing.assert_array_equal(right[:, 3:], second[:, 3:])
    previous[23, 0] = 1
    # The previous knot is now an extremum. C1 estimates a zero incoming slope.
    assert make_block("C1", current, second, previous)[2, 0] == 0.375


def test_c3_blends_only_three_overlapping_position_goals():
    previous, current = _predictions(-25), _predictions(0)
    previous[25:28, :3] += (4, 8, -4)
    previous[25:28, 7:] += 5
    linear = _linear(current, previous[24])
    previous.flags.writeable = current.flags.writeable = linear.flags.writeable = False
    blended = make_block("C3", current, linear, previous)
    assert BLEND_WEIGHTS == (0.75, 0.5, 0.25)
    expected = current.copy()
    for i, weight in enumerate(BLEND_WEIGHTS):
        expected[i, :3] = previous[25 + i, :3] * weight + current[i, :3] * (1 - weight)
    np.testing.assert_array_equal(blended[5::6, :3], expected[:25, :3])
    np.testing.assert_array_equal(blended[:, 3:], linear[:, 3:])
    interpolated = make_block("C1", expected, _linear(expected, previous[24]), previous)
    np.testing.assert_array_equal(blended[:, :3], interpolated[:, :3])
    assert not np.array_equal(blended[:6, :3], linear[:6, :3])


@pytest.mark.parametrize("variant", VARIANTS)
def test_predictions_outside_local_support_have_no_effect(variant):
    previous, current = _predictions(-25), _predictions(0)
    linear = _linear(current, previous[24])
    baseline = make_block(variant, current, linear, previous)
    current[26:, :3] += 100  # The current call's target 26 can affect the slope at 25.
    previous[:23, :3] -= 100
    previous[28:, :3] -= 100
    np.testing.assert_array_equal(make_block(variant, current, linear, previous), baseline)
    current[25, 0] = 0
    changed = make_block(variant, current, linear, previous)
    if variant in ("C1", "C3"):
        np.testing.assert_array_equal(changed[:-6], baseline[:-6])
        assert changed[-4, 0] != baseline[-4, 0]
    else:
        np.testing.assert_array_equal(changed, baseline)


@pytest.mark.parametrize("index", (0, 1, 2))
def test_rejects_invalid_predictions_or_execution(index):
    previous, current = _predictions(-25), _predictions(0)
    args = [current, _linear(current, previous[24]), previous]
    original = args[index]
    corrupt = original.copy()
    corrupt[-1, 11] = np.nan
    for bad in (original[:-1], original[:, :-1], original.astype(np.float64), corrupt):
        args[index] = bad
        with pytest.raises(ValueError):
            make_block("C1", *args)


def test_rejects_unknown_variant_and_misaligned_linear_commands():
    current = _predictions(0)
    linear = _linear(current, _predictions(-25)[24])
    with pytest.raises(ValueError, match="variant"):
        make_block("B1", current, linear, None)
    linear[5, 0] += 1
    with pytest.raises(ValueError, match="endpoints"):
        make_block("C0", current, linear, None)
