# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Numeric Parquet and optional image reports without Isaac or policy weights."""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts/flight_aware"))
import audit_demo_similarity as audit
from test_coordination_analysis import make_recorded_session


def make_full_session(tmp_path):
    session = make_recorded_session(tmp_path)
    root = session / "lerobot"
    path = root / "data/chunk-000/file-000.parquet"
    rows = pq.read_table(path).to_pylist()
    buffer = io.BytesIO()
    Image.new("RGB", (24, 18), color=(220, 180, 30)).save(buffer, format="PNG")
    for row in rows:
        episode = row["episode_index"]
        t = row["timestamp"]
        row["observation.base_lin_vel"] = [0.0 if episode == 1 or episode == 2 and t > 2.0 else 0.05, 0.0, 0.0]
        row["observation.base_ang_vel"] = [0.0, 0.0, 0.2 if episode == 1 else 0.0]
        row["observation.images.ee_camera"] = {"bytes": buffer.getvalue(), "path": None}
    pq.write_table(pa.Table.from_pylist(rows), path)
    meta_path = root / "meta/info.json"
    info = json.loads(meta_path.read_text())
    for key in ("base_lin_vel", "base_ang_vel"):
        info["features"]["observation." + key] = {"dtype": "float32", "shape": [3]}
    info["features"]["observation.images.ee_camera"] = {"dtype": "image", "shape": [18, 24, 3]}
    meta_path.write_text(json.dumps(info))
    return session


def test_complete_link_does_not_chain_distant_episodes():
    distances = np.array([[0.0, 0.8, 1.6], [0.8, 0.0, 0.8], [1.6, 0.8, 0.0]])
    result = audit.group_summary(distances, [10, 20, 30])
    assert result["near_neighbor_fraction"] == 1.0
    assert result["near_pair_count"] == 2
    assert result["representative_group_count"] == 2
    assert all(group["max_normalized_distance"] <= 1 for group in result["groups"])
    assert all(row["episode"] != row["neighbor"] for row in result["nearest"])


def test_full_parquet_audit_and_images(tmp_path, monkeypatch):
    session = make_full_session(tmp_path)
    output = tmp_path / "audit-output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit",
            "--dataset-root",
            str(session),
            "--output-dir",
            str(output),
            "--points-per-phase",
            "12",
            "--with-images",
        ],
    )
    audit.main()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["episodes_analyzed"] == 4
    assert summary["pair_count"] == 6
    assert summary["predictability_probe"]["status"] == "ok"
    assert summary["image_samples"]["sampled_images"] == 12
    assert summary["image_samples"]["status"] == "complete"
    assert summary["tolerance_sweep"]["middle"]["timing"]["representative_group_count"] == 1
    assert summary["tolerance_sweep"]["middle"]["full"]["representative_group_count"] > 1
    for name in (
        "report_zh.md",
        "pairwise_distances.csv",
        "nearest_neighbors.csv",
        "similarity_matrices.png",
        "similarity_sensitivity.png",
        "coverage_and_timing.png",
        "image_samples/episodes_000_003.jpg",
    ):
        assert (output / name).stat().st_size > 0
    with Image.open(output / "similarity_matrices.png") as image:
        assert image.width > 1000


def test_missing_velocity_is_not_filled_with_zeros(tmp_path):
    session = make_recorded_session(tmp_path)
    root = session / "lerobot"
    info = json.loads((root / "meta/info.json").read_text())
    with pytest.raises(ValueError, match="no zero filling"):
        audit.read_similarity_episodes(root, info)


def test_sensitivity_is_monotone_for_known_position_offsets(tmp_path):
    session = make_full_session(tmp_path)
    root = session / "lerobot"
    info = json.loads((root / "meta/info.json").read_text())
    source = audit.read_similarity_episodes(root, info)[0]
    shifted = {key: value.copy() for key, value in source.items()}
    for key in ("ee_pos", "base_pos"):
        shifted[key][:, 0] += 0.008
    shifted["action"][:, 0] += 0.008
    data = {0: source, 1: shifted}
    prepared = audit.prepare_episodes(data, points_per_phase=12)
    distances = audit.pairwise_metrics(prepared)
    audit.add_relative_velocity(data, prepared, distances)
    strict = audit.normalized_views(distances, audit.TOLERANCES["strict"])
    middle = audit.normalized_views(distances, audit.TOLERANCES["middle"])
    assert strict["full"][0, 1] > 1
    assert middle["full"][0, 1] < 1
    assert strict["shape"][0, 1] == pytest.approx(0, abs=1e-7)
