# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom

from ambench.evaluation.object_geometry import rigid_body_geometry_bounds


def test_loaded_bounds_resolve_centimeter_scale_offset_and_rotation():
    stage = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, "/Body")
    position = np.array([10.0, 20.0, 30.0])
    angle = math.pi / 4.0
    quaternion = np.array([math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0)])
    body.AddTranslateOp().Set(Gf.Vec3d(*position))
    body.AddOrientOp().Set(Gf.Quatf(float(quaternion[0]), Gf.Vec3f(*quaternion[1:])))
    body.AddScaleOp().Set(Gf.Vec3f(0.01, 0.01, 0.01))
    cube = UsdGeom.Cube.Define(stage, "/Body/Cube")
    cube.CreateSizeAttr(2.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(10.0, 0.0, 17.0))
    original_quaternion = quaternion.copy()

    minimum, maximum = rigid_body_geometry_bounds(stage, "/Body", position, quaternion)

    # A world-aligned AABB would inflate the x/y extents at this 45-degree pose.
    np.testing.assert_allclose(minimum, [0.09, -0.01, 0.16], atol=1.0e-7)
    np.testing.assert_allclose(maximum, [0.11, 0.01, 0.18], atol=1.0e-7)
    np.testing.assert_array_equal(quaternion, original_quaternion)


def test_missing_loaded_geometry_fails_without_using_nominal_asset_size():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/Body")
    with pytest.raises(ValueError, match="no loaded boundable shapes"):
        rigid_body_geometry_bounds(stage, "/Body", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])


def test_invalid_physical_quaternion_rejected():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Cube.Define(stage, "/Body")
    with pytest.raises(ValueError, match="invalid physical pose"):
        rigid_body_geometry_bounds(stage, "/Body", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0])
