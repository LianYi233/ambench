# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest
from lerobot.datasets.utils import write_info

from ambench.flight_state import FLIGHT_STATE_DIMS, FLIGHT_STATE_FRAME
from ambench_learn.data.action_resampling import BASE_JOINT_ABSOLUTE, EE_ABSOLUTE

REPO_ROOT = Path(__file__).resolve().parents[4]
MODULE_PATH = REPO_ROOT / "scripts" / "data" / "export_lerobot_to_openpi.py"
SPEC = importlib.util.spec_from_file_location("export_lerobot_to_openpi", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
EXPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORT)


class FakeDataset:
    meta = SimpleNamespace(tasks=None)


def test_openpi_frame_exports_ee_absolute_schema() -> None:
    frame = EXPORT.openpi_frame(
        {
            "observation.state": np.array([1, 2, 3, 1, 0, 0, 0, 0.25], dtype=np.float32),
            "action": np.array([2, 3, 4, 1, 0, 0, 0, -1], dtype=np.float32),
            "observation.images.ee_camera": np.ones((3, 4, 5), dtype=np.float32),
            "task": "press the button",
        },
        dataset=FakeDataset(),
        info={"ambench": {"state_keys": ["ee_pos", "ee_quat", "gripper_width"]}},
        action_semantics=EE_ABSOLUTE,
        ee_image_key="observation.images.ee_camera",
        base_image_key="observation.images.base_camera",
        include_base_image=False,
        task_prompt="",
        task_prompt_map={},
        require_task_prompt_map=False,
    )

    assert set(frame) == {"ee_pos", "ee_quat", "gripper_width", "ee_image", "actions", "task"}
    assert frame["ee_image"].shape == (4, 5, 3)
    assert frame["ee_image"].dtype == np.uint8
    assert frame["actions"].shape == (8,)


def test_openpi_frame_exports_base_joint_absolute_schema() -> None:
    frame = EXPORT.openpi_frame(
        {
            "observation.state": np.arange(12, dtype=np.float32),
            "action": np.arange(12, dtype=np.float32),
            "observation.images.ee_camera": np.zeros((4, 5, 3), dtype=np.uint8),
            "task": "press the button",
        },
        dataset=FakeDataset(),
        info={"ambench": {"state_keys": ["base_pos", "base_quat", "arm_joint_pos", "gripper_width"]}},
        action_semantics=BASE_JOINT_ABSOLUTE,
        ee_image_key="observation.images.ee_camera",
        base_image_key="observation.images.base_camera",
        include_base_image=False,
        task_prompt="",
        task_prompt_map={},
        require_task_prompt_map=False,
    )

    assert set(frame) == {"base_pos", "base_quat", "arm_joint_pos", "gripper_width", "ee_image", "actions", "task"}
    assert frame["actions"].shape == (12,)


def test_openpi_frame_rejects_legacy_delta_action_semantics() -> None:
    with pytest.raises(ValueError, match="ee_absolute and base_joint_absolute"):
        EXPORT.openpi_frame(
            {
                "observation.state": np.zeros(8, dtype=np.float32),
                "action": np.zeros(7, dtype=np.float32),
                "observation.images.ee_camera": np.zeros((4, 5, 3), dtype=np.uint8),
            },
            dataset=FakeDataset(),
            info={"ambench": {"state_keys": ["ee_pos", "ee_quat", "gripper_width"]}},
            action_semantics="ee_delta",
            ee_image_key="observation.images.ee_camera",
            base_image_key="observation.images.base_camera",
            include_base_image=False,
            task_prompt="press the button",
            task_prompt_map={},
            require_task_prompt_map=False,
        )


@pytest.mark.parametrize("include_flight_state", [False, True])
def test_exporter_writes_a_loadable_resampled_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, include_flight_state: bool
) -> None:
    source_root = tmp_path / "source"
    output_root = tmp_path / "output"
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (8,),
            "names": [f"state_{index}" for index in range(8)],
        },
        "action": {
            "dtype": "float32",
            "shape": (8,),
            "names": [f"action_{index}" for index in range(8)],
        },
        "observation.images.ee_camera": {
            "dtype": "image",
            "shape": (8, 8, 3),
            "names": ["height", "width", "channels"],
        },
    }
    flight = {
        "base_pos": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        "base_quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "base_lin_vel": np.array([0.1, 0.2, 0.3], dtype=np.float32),
        "base_ang_vel": np.array([0.01, 0.02, 0.03], dtype=np.float32),
    }
    if include_flight_state:
        features.update({
            "observation."
            + key: {"dtype": "float32", "shape": (width,), "names": [f"{key}_{index}" for index in range(width)]}
            for key, width in FLIGHT_STATE_DIMS.items()
        })
    source = EXPORT.LeRobotDataset.create(
        repo_id="ambench/test_ee_absolute",
        root=source_root,
        robot_type="am_bench",
        fps=120,
        features=features,
        use_videos=False,
        image_writer_threads=1,
        image_writer_processes=0,
    )
    source.meta.info.setdefault("ambench", {})["action_semantics"] = EE_ABSOLUTE
    source.meta.info["ambench"]["state_keys"] = ["ee_pos", "ee_quat", "gripper_width"]
    if include_flight_state:
        source.meta.info["ambench"]["flight_state_frame"] = FLIGHT_STATE_FRAME
    write_info(source.meta.info, source_root)
    for _ in range(6):
        source.add_frame({
            "observation.state": np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32),
            "action": np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32),
            "observation.images.ee_camera": np.zeros((8, 8, 3), dtype=np.uint8),
            "task": "press the button",
            **({"observation." + key: value for key, value in flight.items()} if include_flight_state else {}),
        })
    source.save_episode()
    source.finalize()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(MODULE_PATH),
            "--dataset_roots",
            str(source_root),
            "--repo_id",
            "am_bench/test_ee_absolute",
            "--output_root",
            str(output_root),
            "--target_hz",
            "20",
            "--omit_base_image",
            "--task_prompt",
            "press the button",
            *(["--include_flight_state"] if include_flight_state else []),
        ],
    )
    EXPORT.main()

    info = json.loads((output_root / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["codebase_version"] == "v2.1"
    assert info["total_frames"] == 1
    assert info["total_episodes"] == 1
    assert info["data_path"] == "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    assert info["features"]["ee_image"]["shape"] == [3, 8, 8]
    assert (output_root / "meta" / "tasks.jsonl").is_file()
    assert (output_root / "meta" / "episodes.jsonl").is_file()
    assert (output_root / "meta" / "episodes_stats.jsonl").is_file()

    table = pq.read_table(output_root / "data" / "chunk-000" / "episode_000000.parquet")
    assert table.num_rows == 1
    row = table.slice(0, 1).to_pylist()[0]
    assert len(row["actions"]) == 8
    assert row["frame_index"] == 0
    assert row["episode_index"] == 0
    assert row["task_index"] == 0
    assert row["ee_image"]["bytes"].startswith(b"\x89PNG")
    parquet_metadata = json.loads(table.schema.metadata[b"huggingface"])
    assert parquet_metadata["info"]["features"]["actions"]["_type"] == "Sequence"

    report = info["ambench"]["openpi_export"]
    assert report["target_hz"] == 20
    assert report["source_action_semantics"] == EE_ABSOLUTE
    assert report["lerobot_version"] == "v2.1"
    assert report["include_flight_state"] is include_flight_state
    if include_flight_state:
        assert report["flight_state_fields"] == list(FLIGHT_STATE_DIMS)
        assert report["flight_state_frame"] == FLIGHT_STATE_FRAME
        for key, value in flight.items():
            np.testing.assert_allclose(row[key], value)
            assert info["features"][key]["shape"] == [FLIGHT_STATE_DIMS[key]]
    else:
        assert not any(key in row for key in FLIGHT_STATE_DIMS)


@pytest.mark.parametrize("storage", ["standalone", "state", "both"])
def test_flight_export_preserves_measured_values_and_eight_dimensional_actions(storage: str) -> None:
    flight = {
        "base_pos": np.array([0.8, -0.4, 1.2], dtype=np.float32),
        "base_quat": np.array([-0.8, 0.1, 0.2, 0.3], dtype=np.float32),
        "base_lin_vel": np.array([0.11, -0.02, 0.03], dtype=np.float32),
        "base_ang_vel": np.array([0.02, -0.04, 0.01], dtype=np.float32),
    }
    state_keys = ["ee_pos", "ee_quat", "gripper_width"]
    state = np.array([1, 2, 3, 1, 0, 0, 0, 0.25], dtype=np.float32)
    if storage in ("state", "both"):
        state = np.concatenate([state, *flight.values()])
        state_keys += list(FLIGHT_STATE_DIMS)
    action = np.array([2, 3, 4, 1, 0, 0, 0, -1], dtype=np.float32)
    item = {
        "observation.state": state,
        "action": action,
        "observation.images.ee_camera": np.ones((3, 4, 5), dtype=np.float32),
    }
    if storage in ("standalone", "both"):
        item.update({"observation." + key: value for key, value in flight.items()})
    kwargs = {
        "dataset": FakeDataset(),
        "info": {"ambench": {"state_keys": state_keys, "flight_state_frame": FLIGHT_STATE_FRAME}},
        "action_semantics": EE_ABSOLUTE,
        "ee_image_key": "observation.images.ee_camera",
        "base_image_key": "observation.images.base_camera",
        "include_base_image": False,
        "task_prompt": "pick the lemon",
        "task_prompt_map": {},
        "require_task_prompt_map": False,
        "include_flight_state": True,
    }
    frame = EXPORT.openpi_frame(item, **kwargs)
    np.testing.assert_array_equal(frame["actions"], action)
    for key, value in flight.items():
        np.testing.assert_array_equal(frame[key], value)
    if storage == "both":
        item["observation.base_lin_vel"] = flight["base_lin_vel"] + 1
        with pytest.raises(ValueError, match="Conflicting base_lin_vel"):
            EXPORT.openpi_frame(item, **kwargs)
    elif storage == "standalone":
        del item["observation.base_ang_vel"]
        with pytest.raises(KeyError, match="Missing measured flight field"):
            EXPORT.openpi_frame(item, **kwargs)
    else:
        item["observation.state"][-1] = np.nan
        with pytest.raises(ValueError, match="finite"):
            EXPORT.openpi_frame(item, **kwargs)


def test_flight_export_preflight_rejects_original_missing_telemetry() -> None:
    info = {"features": {"observation.state": {"shape": [8]}, "action": {"shape": [8]}}}
    with pytest.raises(ValueError, match="Missing recorded flight field"):
        EXPORT.flight_sources(info)
