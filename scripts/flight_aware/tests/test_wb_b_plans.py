# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for matched interpolation of recorded WholeBody policy outputs."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wb_b_plans import CHUNK, HZ, STRIDE, VARIANTS, make_plans


def _linear(n: int) -> np.ndarray:
    t = np.arange(n + 1, dtype=float)
    targets = np.sin(t[:, None] * np.linspace(0.1, 0.7, 12))
    fraction = np.arange(1, STRIDE + 1)[None, :, None] / STRIDE
    actions = (targets[:-1, None] + fraction * np.diff(targets, axis=0)[:, None]).reshape(-1, 12)
    angles = np.linspace(0, 0.7, len(actions))
    actions[:, 3:7] = np.c_[np.cos(angles), np.zeros((len(actions), 2)), np.sin(angles)]
    return actions.astype(np.float32)


def test_isolated_channels_and_endpoints():
    linear = _linear(HZ * 3 // STRIDE)
    linear.flags.writeable = False
    plans = make_plans(linear)
    assert tuple(plans) == VARIANTS == ("B0", "B1", "B2", "B3")
    assert plans["B0"].tobytes() == linear.tobytes()
    for path in plans.values():
        assert path.dtype == linear.dtype
        assert path.shape == linear.shape
        assert not np.shares_memory(linear, path)
        np.testing.assert_array_equal(path[:STRIDE], linear[:STRIDE])
        np.testing.assert_array_equal(path[STRIDE - 1 :: STRIDE], linear[STRIDE - 1 :: STRIDE])
        np.testing.assert_array_equal(path[:, 3:7], linear[:, 3:7])
        np.testing.assert_array_equal(path[:, 11], linear[:, 11])
    for changed, unchanged, channels in (("B1", "B2", slice(0, 3)), ("B2", "B1", slice(7, 11))):
        np.testing.assert_array_equal(plans[unchanged][:, channels], linear[:, channels])
        np.testing.assert_array_equal(plans[changed][:, channels], plans["B3"][:, channels])
        assert not np.array_equal(plans[changed][:, channels], linear[:, channels])
    idx = [0, 1, 2, 7, 8, 9, 10]
    for a in range(STRIDE - 1, len(linear) - STRIDE, STRIDE):
        lo, hi = linear[[a, a + STRIDE]]
        section = plans["B3"][a + 1 : a + STRIDE, idx]
        assert (section >= np.minimum(lo, hi)[idx]).all()
        assert (section <= np.maximum(lo, hi)[idx]).all()


def test_chunk_boundary_uses_next_recorded_knot_for_slope():
    linear = _linear(CHUNK + 1)
    # An extremum at the last target of chunk one has zero PCHIP slope.
    k = CHUNK * STRIDE - 1
    linear[k - 2 * STRIDE :: STRIDE, 0] = [-1, 0, 1, 0]
    smooth = make_plans(linear)["B1"]
    assert smooth[k - STRIDE // 2, 0] == pytest.approx(0.625)
    # The two-knot case is linear. It also covers incomplete final policy chunks.
    short = _linear(2)
    np.testing.assert_allclose(make_plans(short)["B3"], short, atol=1e-7)


@pytest.mark.parametrize("bad", [np.empty(12), np.empty((18, 8)), _linear(1), _linear(3)[:-1], _linear(3).astype(int)])
def test_rejects_malformed_inputs(bad):
    with pytest.raises(ValueError):
        make_plans(bad)


@pytest.mark.parametrize("column, value", [(0, np.inf), (7, np.nan), (11, np.nan), (3, 0.0)])
def test_invalid_interior_sample_raises(column, value):
    linear = _linear(3)
    linear[7, column] = value
    with pytest.raises(ValueError):
        make_plans(linear)
