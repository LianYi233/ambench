# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Read loaded USD bounds in a physical rigid-body frame, in meters."""

from collections.abc import Sequence
from itertools import product

import numpy as np
from pxr import Gf, Usd, UsdGeom


def rigid_body_geometry_bounds(
    stage: Usd.Stage,
    body_path: str,
    position_w: Sequence[float],
    quaternion_w: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve a loaded body's bounding box without a world-AABB rotation expansion.

    The supplied physical pose uses meters and a wxyz quaternion. Loaded mesh
    vertices, or local extents for primitive shapes, are transformed directly
    into this frame. This retains asset unit conversion and scale without first
    expanding a box along world axes. A missing payload is an error, not
    permission to substitute nominal dimensions.
    """
    body = stage.GetPrimAtPath(body_path)
    if not body.IsValid():
        raise ValueError(f"Delivery geometry: rigid body does not exist: {body_path}")
    if not any(prim.IsA(UsdGeom.Boundable) for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies())):
        raise ValueError(f"Delivery geometry has no loaded boundable shapes under {body_path}; check USD payloads.")
    position = np.asarray(position_w, dtype=np.float64)
    quaternion = np.asarray(quaternion_w, dtype=np.float64).copy()
    if position.shape != (3,) or quaternion.shape != (4,):
        raise ValueError("Delivery geometry requires a 3D position and a wxyz quaternion.")
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(position).all() or not np.isfinite(quaternion).all() or not np.isfinite(norm) or norm < 1.0e-8:
        raise ValueError(f"Delivery geometry received an invalid physical pose for {body_path}.")
    quaternion /= norm
    inverse_rotation = Gf.Rotation(Gf.Quatd(float(quaternion[0]), Gf.Vec3d(*quaternion[1:]))).GetInverse()
    rotation_inverse = np.asarray(Gf.Matrix3d(inverse_rotation))
    transforms = UsdGeom.XformCache(Usd.TimeCode.Default())
    points_body = []
    for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Boundable):
            continue
        if prim.IsA(UsdGeom.Mesh):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
        else:
            extent = UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(prim), Usd.TimeCode.Default())
            if extent is None or len(extent) != 2:
                raise ValueError(f"Delivery geometry cannot resolve local extent for {prim.GetPath()}.")
            points = np.asarray([np.where(selectors, extent[1], extent[0]) for selectors in product((0, 1), repeat=3)])
        if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError(f"Delivery geometry contains invalid vertices under {prim.GetPath()}.")
        # USD matrices act on row vectors; the last row contains translation.
        to_world = np.asarray(transforms.GetLocalToWorldTransform(prim))
        points_world = points @ to_world[:3, :3] + to_world[3, :3]
        points_body.append((points_world - position) @ rotation_inverse)
    if not points_body:
        raise ValueError(f"Delivery geometry is empty under {body_path}; check USD payloads.")
    points_body = np.concatenate(points_body, axis=0)
    minimum, maximum = points_body.min(axis=0), points_body.max(axis=0)
    if not np.isfinite(points_body).all() or np.any(maximum - minimum <= 1.0e-6):
        raise ValueError(f"Delivery geometry has invalid or degenerate bounds under {body_path}.")
    return minimum, maximum
