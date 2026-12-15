# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Offline base/relative-end-effector motion diagnostics using measured poses.

These diagnostics describe motion overlap, not a learned coordination mechanism.
The relative end-effector pose can be computed without arm joint recordings, but
it cannot reveal joint self-motion that leaves that relative pose unchanged.
Both input positions must use the same origin and world axes; quaternions are
scalar-first (w, x, y, z) world orientations. No simulator is required.
"""

from __future__ import annotations

import math

import numpy as np

MODE_NAMES = {0: "quiet", 1: "base_only", 2: "relative_ee_only", 3: "both"}


def _quaternion_product(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    w1, xyz1 = first[..., :1], first[..., 1:]
    w2, xyz2 = second[..., :1], second[..., 1:]
    return np.concatenate(
        (w1 * w2 - np.sum(xyz1 * xyz2, axis=-1, keepdims=True), w1 * xyz2 + w2 * xyz1 + np.cross(xyz1, xyz2)),
        axis=-1,
    )


def _quaternion_conjugate(quaternion: np.ndarray) -> np.ndarray:
    return quaternion * np.array([1.0, -1.0, -1.0, -1.0])


def _continuous_unit_quaternions(quaternion: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(quaternion, axis=-1)
    if np.any(norm < 1e-12):
        raise ValueError("Zero quaternion is not a measured orientation.")
    result = quaternion / norm[:, None]
    # Equivalent input q/-q should also have identical returned coordinates.
    first_component = np.flatnonzero(np.abs(result[0]) > 1e-12)[0]
    if result[0, first_component] < 0:
        result[0] *= -1
    for index in range(1, len(result)):
        if np.dot(result[index - 1], result[index]) < 0:
            result[index] *= -1
    return result


def _rotation_matrices(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternion.T
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(-1, 3, 3)


def _angular_increments(quaternion: np.ndarray) -> np.ndarray:
    difference = _quaternion_product(quaternion[1:], _quaternion_conjugate(quaternion[:-1]))
    # Shortest observed rotation; sign flips cannot create a 2*pi spike.
    return 2.0 * np.arctan2(np.linalg.norm(difference[:, 1:], axis=-1), np.abs(difference[:, 0]))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _window_median(values: np.ndarray, time_s: np.ndarray, valid: np.ndarray, window_s: float) -> np.ndarray:
    """Time-weighted median of interval speeds, separately within each valid run.

    A centered arithmetic mean would turn two adjacent sequential movements
    into apparent overlap. A median preserves a sharp transition in that case.
    Irregular sampling is weighted by actual overlap with the time window.
    """
    result = values.copy()
    result[~valid] = np.nan
    if window_s == 0:
        return result
    columns = np.arange(values.shape[1])
    for start, stop in _runs(valid):
        interval_start = time_s[start:stop]
        interval_end = time_s[start + 1 : stop + 1]
        for index in range(start, stop):
            center = (time_s[index] + time_s[index + 1]) / 2.0
            left, right = center - window_s / 2.0, center + window_s / 2.0
            lo = np.searchsorted(interval_end, left, side="right")
            hi = np.searchsorted(interval_start, right, side="left")
            weights = np.minimum(interval_end[lo:hi], right) - np.maximum(interval_start[lo:hi], left)
            samples = values[start + lo : start + hi]
            order = np.argsort(samples, axis=0)
            cumulative = np.cumsum(weights[order], axis=0)
            median_index = np.argmax(cumulative >= weights.sum() / 2.0, axis=0)
            result[index] = samples[order[median_index, columns], columns]
    return result


def _persistent_activity(mask: np.ndarray, time_s: np.ndarray, minimum_s: float) -> np.ndarray:
    result = mask.copy()
    for start, stop in _runs(mask):
        if time_s[stop] - time_s[start] + 1e-12 < minimum_s:
            result[start:stop] = False
    return result


def analyze_motion(
    time_s: np.ndarray,
    ee_pos: np.ndarray,
    ee_quat_wxyz: np.ndarray,
    base_pos: np.ndarray,
    base_quat_wxyz: np.ndarray,
    *,
    linear_threshold_m_s: float = 0.01,
    angular_threshold_deg_s: float = 2.0,
    window_s: float = 0.1,
    min_run_s: float = 0.2,
    max_gap_s: float | None = None,
) -> dict:
    """Describe measured base motion and measured EE motion relative to the base.

    Returned speed/activity/mode arrays have N-1 entries, one per observed
    interval. Modes are 0=quiet, 1=base_only, 2=relative_ee_only, 3=both, -1=gap.
    Linear OR angular motion can activate each component. Short activity runs
    are removed before modes are assigned. Thresholds are analysis parameters,
    not universal physical boundaries; report their sensitivity with results.

    Gaps longer than ``max_gap_s`` are excluded. By default this is five times
    the median sampling interval. Smoothing and persistence never cross gaps.
    Other nonuniform intervals retain their actual duration as weights.

    The optional displacement arrays implement an exact endpoint convention:
    first carry the previous relative EE pose with the new base pose, then
    change the relative EE pose at that base pose. Their vector sum is the
    measured EE displacement. Norms are path diagnostics, not additive shares
    of net task progress, causal responsibility, effort, or energy.
    """
    time_s = np.asarray(time_s, dtype=np.float64)
    if time_s.ndim != 1 or len(time_s) < 2 or not np.isfinite(time_s).all():
        raise ValueError("time_s must contain at least two finite timestamps.")
    dt_s = np.diff(time_s)
    if np.any(dt_s <= 0):
        raise ValueError("Timestamps must be strictly increasing within one episode.")
    arrays = []
    for name, data, width in (
        ("ee_pos", ee_pos, 3),
        ("ee_quat_wxyz", ee_quat_wxyz, 4),
        ("base_pos", base_pos, 3),
        ("base_quat_wxyz", base_quat_wxyz, 4),
    ):
        array = np.asarray(data, dtype=np.float64)
        if array.shape != (len(time_s), width) or not np.isfinite(array).all():
            raise ValueError(f"{name} requires finite shape ({len(time_s)}, {width}).")
        arrays.append(array)
    ee_pos, ee_quat, base_pos, base_quat = arrays
    for name, value in (
        ("linear_threshold_m_s", linear_threshold_m_s),
        ("angular_threshold_deg_s", angular_threshold_deg_s),
        ("window_s", window_s),
        ("min_run_s", min_run_s),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    resolved_gap = 5.0 * float(np.median(dt_s)) if max_gap_s is None else float(max_gap_s)
    if not math.isfinite(resolved_gap) or resolved_gap <= 0:
        raise ValueError("max_gap_s must be finite and positive.")
    valid = dt_s <= resolved_gap

    base_quat = _continuous_unit_quaternions(base_quat)
    ee_quat = _continuous_unit_quaternions(ee_quat)
    base_rotation = _rotation_matrices(base_quat)
    relative_pos = np.einsum("nji,nj->ni", base_rotation, ee_pos - base_pos)
    relative_quat = _continuous_unit_quaternions(_quaternion_product(_quaternion_conjugate(base_quat), ee_quat))
    base_delta = np.diff(base_pos, axis=0)
    relative_delta = np.diff(relative_pos, axis=0)
    base_angle = _angular_increments(base_quat)
    relative_angle = _angular_increments(relative_quat)
    raw_speeds = np.column_stack((
        np.linalg.norm(base_delta, axis=-1) / dt_s,
        np.rad2deg(base_angle) / dt_s,
        np.linalg.norm(relative_delta, axis=-1) / dt_s,
        np.rad2deg(relative_angle) / dt_s,
    ))
    speeds = _window_median(raw_speeds, time_s, valid, window_s)
    base_active = valid & ((speeds[:, 0] > linear_threshold_m_s) | (speeds[:, 1] > angular_threshold_deg_s))
    relative_active = valid & ((speeds[:, 2] > linear_threshold_m_s) | (speeds[:, 3] > angular_threshold_deg_s))
    base_active = _persistent_activity(base_active, time_s, min_run_s)
    relative_active = _persistent_activity(relative_active, time_s, min_run_s)
    mode = base_active.astype(np.int8) + 2 * relative_active.astype(np.int8)
    mode[~valid] = -1

    carried_delta = base_delta + np.einsum("nij,nj->ni", np.diff(base_rotation, axis=0), relative_pos[:-1])
    arm_delta = np.einsum("nij,nj->ni", base_rotation[1:], relative_delta)
    mode_duration = {name: float(dt_s[mode == code].sum()) for code, name in MODE_NAMES.items()}
    active_union_s = float(dt_s[base_active | relative_active].sum())
    base_indices, relative_indices = np.flatnonzero(base_active), np.flatnonzero(relative_active)
    base_start = float(time_s[base_indices[0]]) if base_indices.size else None
    relative_start = float(time_s[relative_indices[0]]) if relative_indices.size else None
    summary = {
        "observed_duration_s": float(dt_s[valid].sum()),
        "gap_duration_s": float(dt_s[~valid].sum()),
        "gap_intervals": int((~valid).sum()),
        "max_gap_s": resolved_gap,
        "mode_duration_s": mode_duration,
        "active_union_s": active_union_s,
        "overlap_active_fraction": mode_duration["both"] / active_union_s if active_union_s > 0 else None,
        "first_base_motion_s": base_start,
        "first_relative_motion_s": relative_start,
        "onset_delta_s": relative_start - base_start if relative_start is not None and base_start is not None else None,
        "base_translation_path_m": float(np.linalg.norm(base_delta[valid], axis=-1).sum()),
        "base_rotation_path_rad": float(base_angle[valid].sum()),
        "relative_translation_path_m": float(np.linalg.norm(relative_delta[valid], axis=-1).sum()),
        "relative_rotation_path_rad": float(relative_angle[valid].sum()),
        "base_carried_ee_path_m": float(np.linalg.norm(carried_delta[valid], axis=-1).sum()),
        "ee_translation_path_m": float(np.linalg.norm(np.diff(ee_pos, axis=0)[valid], axis=-1).sum()),
    }
    carried_delta[~valid] = np.nan
    arm_delta[~valid] = np.nan
    return {
        "interval_start_s": time_s[:-1].copy(),
        "interval_end_s": time_s[1:].copy(),
        "interval_mid_s": (time_s[:-1] + time_s[1:]) / 2.0,
        "dt_s": dt_s,
        "valid_interval": valid,
        "base_linear_speed_m_s": speeds[:, 0],
        "base_angular_speed_deg_s": speeds[:, 1],
        "relative_linear_speed_m_s": speeds[:, 2],
        "relative_angular_speed_deg_s": speeds[:, 3],
        "base_active": base_active,
        "relative_active": relative_active,
        "mode": mode,
        "relative_ee_pos": relative_pos,
        "relative_ee_quat": relative_quat,
        "base_carried_ee_delta_w": carried_delta,
        "relative_ee_delta_w": arm_delta,
        "summary": summary,
    }
