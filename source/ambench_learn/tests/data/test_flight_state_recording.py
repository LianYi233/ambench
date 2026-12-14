# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from ambench.flight_state import FLIGHT_STATE_DIMS, FLIGHT_STATE_FRAME
from ambench.recording import lerobot_writer
from ambench.recording.dataset_common import build_lerobot_features


def make_writer(root: Path) -> lerobot_writer.LeRobotSessionWriter:
    return lerobot_writer.LeRobotSessionWriter(
        root=root,
        repo_id="ambench/flight_recording_test",
        robot_type="am_bench",
        fps=20,
        state_keys=("ee_pos", "ee_quat", "gripper_width"),
        task_prompt="pick the lemon",
        use_videos=False,
        env_cfg={},
    )


def measured_observation() -> dict[str, np.ndarray]:
    return {
        "ee_pos": np.array([0.4, 0.0, 1.1], dtype=np.float32),
        "ee_quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "gripper_width": np.array([0.25], dtype=np.float32),
        "base_pos": np.array([0.1, 0.2, 0.9], dtype=np.float32),
        "base_quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "base_lin_vel": np.array([0.3, -0.02, 0.01], dtype=np.float32),
        "base_ang_vel": np.array([-0.01, 0.04, 0.0], dtype=np.float32),
    }


def test_recording_preserves_eight_dimensional_state_and_separate_measured_flight_fields(tmp_path: Path) -> None:
    writer = make_writer(tmp_path / "dataset")
    obs = measured_observation()
    action = np.array([0.5, 0.0, 1.1, 1.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
    frame = writer.build_frame(obs, action)
    np.testing.assert_array_equal(frame["observation.state"], np.concatenate([obs[key] for key in writer.state_keys]))
    assert frame["observation.state"].shape == (8,)
    np.testing.assert_array_equal(frame["action"], action)
    features = build_lerobot_features(frame, use_videos=False)
    for key, width in FLIGHT_STATE_DIMS.items():
        np.testing.assert_array_equal(frame["observation." + key], obs[key])
        assert features["observation." + key]["shape"] == (width,)
    assert features["observation.base_quat"]["names"] == ["base_quat_w", "base_quat_x", "base_quat_y", "base_quat_z"]


def test_partial_telemetry_does_not_get_zero_filled_or_declared_complete(tmp_path: Path) -> None:
    writer = make_writer(tmp_path / "dataset")
    obs = measured_observation()
    del obs["base_lin_vel"]
    frame = writer.build_frame(obs, np.ones(8, dtype=np.float32))
    assert not any("observation." + key in frame for key in FLIGHT_STATE_DIMS)


def test_invalid_present_flight_measurement_stops_recording(tmp_path: Path) -> None:
    writer = make_writer(tmp_path / "dataset")
    obs = measured_observation()
    obs["base_ang_vel"][0] = np.nan
    with pytest.raises(ValueError, match="base_ang_vel"):
        writer.build_frame(obs, np.ones(8, dtype=np.float32))


def test_saved_lerobot_dataset_retains_flight_telemetry_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ActionMode lives in the Isaac environment package; its unrelated enum
    # resolution is the only replacement in this CPU recording integration test.
    monkeypatch.setattr(lerobot_writer, "resolve_action_semantics_from_env_cfg", lambda cfg: "ee_absolute")
    root = tmp_path / "dataset"
    writer = make_writer(root)
    obs = measured_observation()
    images = {"ee_camera": np.zeros((8, 8, 3), dtype=np.uint8)}
    frames = [
        writer.build_frame(obs, np.array([0.5, 0.0, 1.1, 1.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32), images)
        for _ in range(2)
    ]
    writer.save_episode(frames)
    writer.close()
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    assert info["features"]["observation.state"]["shape"] == [8]
    assert info["ambench"]["state_keys"] == list(writer.state_keys)
    assert info["ambench"]["flight_state_frame"] == FLIGHT_STATE_FRAME
    assert info["ambench"]["flight_state_fields"] == list(FLIGHT_STATE_DIMS)
    table = pq.read_table(next((root / "data").rglob("*.parquet")))
    assert table.num_rows == 2
    for row in table.to_pylist():
        assert len(row["observation.state"]) == len(row["action"]) == 8
        for key in FLIGHT_STATE_DIMS:
            np.testing.assert_allclose(row["observation." + key], obs[key])
