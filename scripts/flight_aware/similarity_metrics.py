# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Physical distances between recorded demonstrations, without training a policy.

Spatial comparisons use equal numbers of samples in three gripper-command
phases. Real event times and recorded velocities are retained separately, so
aligning phases does not make timing or speed variation disappear. These are
distances in stated units, not calibrated probabilities of being duplicates.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

PHASE_NAMES = ("before_close_command", "closed_command_period", "after_reopen_command")
EVENT_NAMES = ("close_command_sign", "reopen_command_sign", "last_observation")
VECTOR_WIDTHS = {
    "ee_pos": 3,
    "ee_quat": 4,
    "base_pos": 3,
    "base_quat": 4,
    "base_lin_vel": 3,
    "base_ang_vel": 3,
    "action": 8,
}


def prepare_episodes(episodes: dict[int, dict[str, np.ndarray]], points_per_phase: int = 40) -> dict:
    """Align single-close/reopen episodes while preserving physical coordinates.

    Args:
        episodes: Synchronized measured world-axis poses, world-axis base
            velocities, gripper widths, and recorded absolute-EE actions.
            Quaternion ordering is wxyz. The caller must first verify frame
            continuity and the dataset coordinate metadata.
        points_per_phase: Midpoint samples in each of the three command phases.
            Every phase consequently has equal weight in reported RMS metrics.

    Returns:
        Episode ids, aligned arrays, real command-event times, initial poses,
        event poses, and a denser one-second window after the close-command
        crossing. No per-episode rotation or amplitude normalization is used.
        Body-relative quantities are computed before interpolation to avoid
        inventing arm motion when a rotating base rigidly carries the EE.

    Raises:
        ValueError: The inputs are malformed or do not contain exactly one
            ordered close/reopen sequence with observations on both sides.

    A command crossing is not measured contact, detachment, or task success.
    ``relative_action_rotvec`` describes the recorded target quaternion in the
    measured EE frame. A fixed command/link orientation convention, if present,
    is retained; this is not a claim about the policy training representation.
    """
    if (
        isinstance(points_per_phase, bool)
        or not isinstance(points_per_phase, (int, np.integer))
        or points_per_phase < 2
    ):
        raise ValueError("points_per_phase must be an integer of at least two.")
    if not episodes:
        raise ValueError("At least one recorded episode is required.")
    if any(isinstance(key, bool) or not isinstance(key, (int, np.integer)) or key < 0 for key in episodes):
        raise ValueError("Episode ids must be nonnegative integers.")

    ids = sorted(int(key) for key in episodes)
    aligned, close_windows = [], []
    anchors, initial, event_poses = [], [], []
    frame_counts = []
    local_phase = (np.arange(points_per_phase, dtype=np.float64) + 0.5) / points_per_phase
    phase_id = np.repeat(np.arange(3), points_per_phase)
    phase_u = np.tile(local_phase, 3)

    for episode in ids:
        source = episodes[episode]
        time_s = np.asarray(source["time_s"], dtype=np.float64)
        if time_s.ndim != 1 or len(time_s) < 4 or not np.isfinite(time_s).all() or np.any(np.diff(time_s) <= 0):
            raise ValueError(f"Episode {episode}: time_s requires at least four finite, strictly increasing values.")
        arrays = {}
        for name, width in VECTOR_WIDTHS.items():
            array = np.asarray(source[name], dtype=np.float64)
            if array.shape != (len(time_s), width) or not np.isfinite(array).all():
                raise ValueError(f"Episode {episode}: malformed {name}; expected finite ({len(time_s)}, {width}).")
            arrays[name] = array.copy()
        for name in ("gripper_width", "gripper_command"):
            array = np.asarray(source[name], dtype=np.float64)
            if array.shape == (len(time_s), 1):
                array = array[:, 0]
            if array.shape != (len(time_s),) or not np.isfinite(array).all():
                raise ValueError(f"Episode {episode}: malformed scalar field {name}.")
            arrays[name] = array.copy()
        if not np.allclose(arrays["gripper_command"], arrays["action"][:, -1], rtol=0, atol=1e-6):
            raise ValueError(f"Episode {episode}: gripper_command disagrees with the recorded action.")
        if "contact_force_n" in source:
            force = np.asarray(source["contact_force_n"], dtype=np.float64)
            if force.shape != (len(time_s), 2) or not np.isfinite(force).all():
                raise ValueError(f"Episode {episode}: contact_force_n requires finite ({len(time_s)}, 2).")
            arrays["contact_force_n"] = force.copy()

        command = arrays["gripper_command"]
        closed = np.flatnonzero(command < 0)
        if not len(closed):
            raise ValueError(f"Episode {episode}: no close-command crossing.")
        close = int(closed[0])
        reopened = np.flatnonzero((np.arange(len(time_s)) > close) & (command > 0))
        if not len(reopened):
            raise ValueError(f"Episode {episode}: no reopen-command crossing.")
        reopen = int(reopened[0])
        if close == 0 or reopen == len(time_s) - 1 or not np.any(command[:close] > 0):
            raise ValueError(f"Episode {episode}: command phases must have positive duration on both sides.")
        if np.any(command[reopen:] < 0):
            raise ValueError(f"Episode {episode}: multiple close/reopen cycles require a different alignment protocol.")
        episode_anchors = time_s[[0, close, reopen, -1]]
        duration = np.diff(episode_anchors)
        if np.any(duration <= 0):
            raise ValueError(f"Episode {episode}: command-phase anchors are not strictly ordered.")
        sample_times = np.concatenate([episode_anchors[phase] + duration[phase] * local_phase for phase in range(3)])

        arrays["ee_quat"] = _unit_quaternions(arrays["ee_quat"])
        arrays["base_quat"] = _unit_quaternions(arrays["base_quat"])
        arrays["action"][:, 3:7] = _unit_quaternions(arrays["action"][:, 3:7])
        ee_rotation = Rotation.from_quat(arrays["ee_quat"][:, [1, 2, 3, 0]])
        base_rotation = Rotation.from_quat(arrays["base_quat"][:, [1, 2, 3, 0]])
        action_rotation = Rotation.from_quat(arrays["action"][:, [4, 5, 6, 3]])
        arrays["relative_ee_pos"] = base_rotation.inv().apply(arrays["ee_pos"] - arrays["base_pos"])
        arrays["relative_ee_quat"] = _unit_quaternions((base_rotation.inv() * ee_rotation).as_quat()[:, [3, 0, 1, 2]])
        arrays["relative_action_xyz"] = ee_rotation.inv().apply(arrays["action"][:, :3] - arrays["ee_pos"])
        arrays["relative_action_quat"] = _unit_quaternions(
            (ee_rotation.inv() * action_rotation).as_quat()[:, [3, 0, 1, 2]]
        )
        arrays["action_gripper"] = arrays["action"][:, -1].copy()

        sampled = _resample(arrays, time_s, sample_times)
        sampled["phase_id"] = phase_id.copy()
        sampled["phase_u"] = phase_u.copy()
        aligned.append(sampled)

        # The dense window protects short contact-adjacent differences from
        # being diluted by a long command-hold phase. It does not locate contact.
        window_end = min(episode_anchors[1] + 1.0, episode_anchors[2])
        window_times = np.linspace(episode_anchors[1], window_end, 60)
        close_windows.append(_resample(arrays, time_s, window_times))
        anchors.append(episode_anchors)
        initial.append(
            {
                key: arrays[key][0].copy()
                for key in ("ee_pos", "ee_quat", "base_pos", "base_quat", "relative_ee_pos", "relative_ee_quat")
            }
        )
        event_poses.append({key: arrays[key][[close, reopen]].copy() for key in initial[-1]})
        frame_counts.append(len(time_s))

    anchors_array = np.stack(anchors)
    result = {
        "ids": ids,
        "points_per_phase": int(points_per_phase),
        "phase_names": list(PHASE_NAMES),
        "event_names": list(EVENT_NAMES),
        "alignment": "Equal midpoint samples per command phase; equal phase weight; no dynamic time warping.",
        "aligned": aligned,
        "close_windows": close_windows,
        "anchors_s": anchors_array,
        "event_times_s": anchors_array[:, 1:] - anchors_array[:, :1],
        "phase_durations_s": np.diff(anchors_array, axis=1),
        "source_frame_counts": np.asarray(frame_counts, dtype=np.int64),
        "close_window_duration_s": np.array([x["time_s"][-1] - x["time_s"][0] for x in close_windows]),
    }
    for output, field in (("ee", "ee"), ("base", "base"), ("relative", "relative_ee")):
        for component in ("pos", "quat"):
            key = field + "_" + component
            result["initial_" + output + "_" + component] = np.stack([value[key] for value in initial])
            result["event_" + output + "_" + component] = np.stack([value[key] for value in event_poses])
    return result


def pairwise_metrics(prepared: dict) -> dict[str, np.ndarray]:
    """Return symmetric physical-distance matrices in the order of ``ids``.

    Translation/velocity RMS is the root mean square of the Euclidean vector
    separation, not RMS per coordinate. Angular distances are shortest SO(3)
    angles. ``phase_p95`` means the maximum of the three within-phase 95th
    percentiles, preserving a differing short phase rather than pooling it.
    ``shape`` removes initial translation only; it preserves scale and axes.
    Event and close-window maxima additionally retain critical local changes.
    These summaries do not prove equality between unsampled source frames.
    """
    records = prepared["aligned"]
    n = len(prepared["ids"])
    samples = 3 * prepared["points_per_phase"]
    if not n or len(records) != n or any(len(record["time_s"]) != samples for record in records):
        raise ValueError("Prepared records do not match ids and phase sample counts.")
    result = {}
    vector_fields = {
        "ee_position_m": np.stack([value["ee_pos"] for value in records]),
        "base_position_m": np.stack([value["base_pos"] for value in records]),
        "relative_position_m": np.stack([value["relative_ee_pos"] for value in records]),
        "base_velocity_m_s": np.stack([value["base_lin_vel"] for value in records]),
        "base_angular_velocity_deg_s": np.rad2deg(np.stack([value["base_ang_vel"] for value in records])),
        "gripper_width_m": np.stack([value["gripper_width"][:, None] for value in records]),
        "action_position_m": np.stack([value["action"][:, :3] for value in records]),
        "action_gripper": np.stack([value["action_gripper"][:, None] for value in records]),
        "relative_action_position_m": np.stack([value["relative_action_xyz"] for value in records]),
    }
    for name in ("ee", "base", "relative"):
        vector_fields[name + "_shape_m"] = (
            vector_fields[name + "_position_m"] - prepared["initial_" + name + "_pos"][:, None, :]
        )
    if all("contact_force_n" in value for value in records):
        vector_fields["contact_force_n"] = np.stack([value["contact_force_n"] for value in records])

    percentile_names = {
        "ee_position_m": "ee_position_phase_p95_m",
        "base_position_m": "base_position_phase_p95_m",
        "relative_position_m": "relative_position_phase_p95_m",
        "base_velocity_m_s": "base_velocity_phase_p95_m_s",
        "base_angular_velocity_deg_s": "base_angular_velocity_phase_p95_deg_s",
        "action_position_m": "action_position_phase_p95_m",
    }
    for name, values in vector_fields.items():
        matrix = np.zeros((n, n))
        percentiles = np.zeros_like(matrix)
        for index in range(n - 1):
            separation = np.linalg.norm(values[index + 1 :] - values[index], axis=-1)
            rms = np.sqrt(np.mean(separation**2, axis=-1))
            matrix[index, index + 1 :] = matrix[index + 1 :, index] = rms
            if name in percentile_names:
                blocks = separation.reshape(-1, 3, prepared["points_per_phase"])
                p95 = np.quantile(blocks, 0.95, axis=-1).max(axis=-1)
                percentiles[index, index + 1 :] = percentiles[index + 1 :, index] = p95
        result[name] = matrix
        if name in percentile_names:
            result[percentile_names[name]] = percentiles

    quaternion_fields = {
        "ee_orientation_deg": np.stack([value["ee_quat"] for value in records]),
        "base_orientation_deg": np.stack([value["base_quat"] for value in records]),
        "relative_orientation_deg": np.stack([value["relative_ee_quat"] for value in records]),
        "action_orientation_deg": np.stack([value["action"][:, 3:7] for value in records]),
        "relative_action_orientation_deg": np.stack([value["relative_action_quat"] for value in records]),
    }
    for name, values in quaternion_fields.items():
        matrix = np.zeros((n, n))
        percentiles = np.zeros_like(matrix)
        for index in range(n - 1):
            separation = _angle_degrees(values[index], values[index + 1 :])
            rms = np.sqrt(np.mean(separation**2, axis=-1))
            p95 = np.quantile(separation.reshape(-1, 3, prepared["points_per_phase"]), 0.95, axis=-1).max(axis=-1)
            matrix[index, index + 1 :] = matrix[index + 1 :, index] = rms
            percentiles[index, index + 1 :] = percentiles[index + 1 :, index] = p95
        result[name] = matrix
        result[name.removesuffix("_deg") + "_phase_p95_deg"] = percentiles

    event_difference = np.abs(prepared["event_times_s"][:, None, :] - prepared["event_times_s"][None, :, :])
    result["timing_s"] = np.sqrt(np.mean(event_difference**2, axis=-1))
    result["timing_max_s"] = event_difference.max(axis=-1)

    for name, field in (("ee", "ee"), ("base", "base"), ("relative", "relative_ee")):
        event_positions = prepared["event_" + name + "_pos"]
        event_delta = event_positions[:, None, :, :] - event_positions[None, :, :, :]
        result[name + "_event_position_max_m"] = np.linalg.norm(event_delta, axis=-1).max(axis=-1)
        event_quaternions = prepared["event_" + name + "_quat"]
        result[name + "_event_orientation_max_deg"] = _angle_degrees(
            event_quaternions[:, None, :, :], event_quaternions[None, :, :, :]
        ).max(axis=-1)
        window_positions = np.stack([value[field + "_pos"] for value in prepared["close_windows"]])
        window_quaternions = np.stack([value[field + "_quat"] for value in prepared["close_windows"]])
        position_max, angle_max = np.zeros((n, n)), np.zeros((n, n))
        for index in range(n - 1):
            distance = np.linalg.norm(window_positions[index + 1 :] - window_positions[index], axis=-1).max(axis=-1)
            angle = _angle_degrees(window_quaternions[index], window_quaternions[index + 1 :]).max(axis=-1)
            position_max[index, index + 1 :] = position_max[index + 1 :, index] = distance
            angle_max[index, index + 1 :] = angle_max[index + 1 :, index] = angle
        result[name + "_close_window_max_m"] = position_max
        result[name + "_close_window_orientation_max_deg"] = angle_max
    return result


def _unit_quaternions(quaternions: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(quaternions, axis=-1)
    if np.any(norms < 1e-12):
        raise ValueError("A zero quaternion cannot represent a recorded orientation.")
    result = quaternions / norms[:, None]
    first_component = np.flatnonzero(np.abs(result[0]) > 1e-12)[0]
    if result[0, first_component] < 0:
        result[0] *= -1
    for index in range(1, len(result)):
        if np.dot(result[index], result[index - 1]) < 0:
            result[index] *= -1
    return result


def _resample(arrays: dict[str, np.ndarray], source_time: np.ndarray, sample_time: np.ndarray) -> dict[str, np.ndarray]:
    result = {"time_s": sample_time.copy()}
    for name, values in arrays.items():
        if name.endswith("quat"):
            rotations = Rotation.from_quat(values[:, [1, 2, 3, 0]])
            result[name] = _unit_quaternions(Slerp(source_time, rotations)(sample_time).as_quat()[:, [3, 0, 1, 2]])
        elif name == "action":
            rotations = Rotation.from_quat(values[:, [4, 5, 6, 3]])
            quaternion = _unit_quaternions(Slerp(source_time, rotations)(sample_time).as_quat()[:, [3, 0, 1, 2]])
            position = np.column_stack([np.interp(sample_time, source_time, values[:, column]) for column in range(3)])
            grip = np.interp(sample_time, source_time, values[:, -1])
            result[name] = np.column_stack((position, quaternion, grip))
        elif values.ndim == 1:
            result[name] = np.interp(sample_time, source_time, values)
        else:
            result[name] = np.column_stack(
                [np.interp(sample_time, source_time, values[:, column]) for column in range(values.shape[1])]
            )
    result["relative_action_rotvec"] = Rotation.from_quat(result["relative_action_quat"][:, [1, 2, 3, 0]]).as_rotvec()
    return result


def _angle_degrees(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    # atan2 is accurate near zero and pi. q/-q have the same shortest angle.
    vector = (
        first[..., :1] * second[..., 1:] - second[..., :1] * first[..., 1:] - np.cross(first[..., 1:], second[..., 1:])
    )
    scalar = np.sum(first * second, axis=-1)
    return np.rad2deg(2.0 * np.arctan2(np.linalg.norm(vector, axis=-1), np.abs(scalar)))
