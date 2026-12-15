# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Numeric Parquet-to-report integration without Isaac or a policy model."""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts/flight_aware"))
import analyze_coordination as analysis


def make_recorded_session(tmp_path: Path) -> Path:
    session = tmp_path / "recorded-session"
    root = session / "lerobot"
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    time_s = np.arange(601) / 120
    rows = []
    for episode in range(4):
        for index, t in enumerate(time_s):
            base = np.array([0.05 * t, 0.0, 1.0])
            quat = np.array([1.0, 0.0, 0.0, 0.0])
            relative = np.array([0.6, 0.0, 0.0])
            ee = base + relative
            if episode == 1:
                base = np.array([0.0, 0.0, 1.0])
                angle = 0.2 * t
                quat = np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
                ee = base + np.array([0.6 * np.cos(angle), 0.6 * np.sin(angle), 0])
            elif episode == 2:
                base[0] = 0.05 * min(t, 2.0)
                relative[0] += 0.05 * max(0, t - 2.5)
                ee = base + relative
            elif episode == 3:
                # Arm compensation keeps the world EE still while the base moves.
                ee = np.array([0.6, 0, 1.0])
            grip = 0.01 if 2 < t < 4 else 0.05
            command = -1.0 if 2 < t < 4 else 1.0
            rows.append(
                {
                    "episode_index": episode,
                    "frame_index": index,
                    "timestamp": t,
                    "observation.state": [*ee, *quat, grip],
                    "observation.base_pos": base.tolist(),
                    "observation.base_quat": quat.tolist(),
                    "action": [*ee, *quat, command],
                    "observation.gripper_contact_force_n": [1.0, 1.0] if 2.5 < t < 4 else [0.0, 0.0],
                }
            )
    info = {
        "fps": 120,
        "total_episodes": 4,
        "total_frames": len(rows),
        "features": {
            key: {"shape": [width]}
            for key, width in {
                "observation.state": 8,
                "observation.base_pos": 3,
                "observation.base_quat": 4,
                "action": 8,
                "observation.gripper_contact_force_n": 2,
            }.items()
        },
        "ambench": {
            "state_keys": ["ee_pos", "ee_quat", "gripper_width"],
            "flight_state_frame": "env_origin_world_wxyz",
            "action_semantics": "ee_absolute",
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/file-000.parquet")
    return session


def test_actual_parquet_reports_rotation_and_compensation_correctly(tmp_path, monkeypatch):
    session = make_recorded_session(tmp_path)
    output = tmp_path / "analysis"
    monkeypatch.setattr(
        sys,
        "argv",
        ["analysis", "--dataset-root", str(session), "--output-dir", str(output), "--plot-episodes", "0", "1"],
    )
    analysis.main()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["episodes_analyzed"] == 4
    rows = {row["episode_index"]: row for row in summary["episodes"]}
    assert rows[0]["base_only_s"] == pytest.approx(5.0)
    assert rows[0]["both_s"] == 0
    assert rows[1]["base_only_s"] == pytest.approx(5.0)
    assert rows[1]["relative_ee_only_s"] == 0
    assert rows[1]["both_s"] == 0
    assert rows[2]["onset_delta_s"] > 2
    assert rows[2]["both_s"] == pytest.approx(0)
    assert rows[3]["both_s"] == pytest.approx(5.0)
    for filename in (
        "coordination_overview.png",
        "episode_000_motion.png",
        "episode_001_motion.png",
        "episode_metrics.csv",
        "phase_metrics.csv",
    ):
        assert (output / filename).stat().st_size > 0


def test_nonworld_frame_is_rejected(tmp_path):
    session = make_recorded_session(tmp_path)
    info_path = session / "lerobot/meta/info.json"
    info = json.loads(info_path.read_text())
    info["ambench"]["flight_state_frame"] = "body_velocity_xyzw"
    info_path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="world-axis"):
        analysis.resolve_dataset(session, False)


def test_latest_skips_incomplete_collection(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "REPO_ROOT", tmp_path)
    parent = tmp_path / "datasets/raw/lemon_flight80/LemonHarvestingFAHexaAbsPID"
    for name, count in (("demo-complete", 80), ("demo-incomplete", 7)):
        path = parent / name / "lerobot/meta"
        path.mkdir(parents=True)
        (path / "info.json").write_text(
            json.dumps(
                {
                    "total_episodes": count,
                    "features": {"observation.base_pos": {}, "observation.base_quat": {}},
                    "ambench": {"flight_state_frame": "env_origin_world_wxyz", "action_semantics": "ee_absolute"},
                }
            )
        )
    root, _, _ = analysis.resolve_dataset(None, True)
    assert root.parent.name == "demo-complete"
