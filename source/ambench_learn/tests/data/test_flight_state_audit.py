# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ambench.flight_state import FLIGHT_STATE_DIMS, FLIGHT_STATE_FRAME

REPO_ROOT = Path(__file__).resolve().parents[4]
SPEC = importlib.util.spec_from_file_location("audit_flight_state", REPO_ROOT / "scripts/data/audit_flight_state.py")
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def write_dataset(root: Path, storage: str = "separate", *, contacts: bool = False) -> tuple[dict, list[dict]]:
    """Write numeric telemetry to real Parquet; image contents are outside this audit's contract."""
    exported = storage == "exported"
    state_keys = ["ee_pos", "ee_quat", "gripper_width"]
    if storage in ("state", "both"):
        state_keys += list(FLIGHT_STATE_DIMS)
    state_dim = 21 if storage in ("state", "both") else 8
    action_key = "actions" if exported else "action"
    image_key = "ee_image" if exported else "observation.images.ee_camera"
    features = {
        action_key: {"dtype": "float32", "shape": [8]},
        image_key: {"dtype": "image", "shape": [3, 8, 8]},
        **{key: {"dtype": "int64", "shape": [1]} for key in ("episode_index", "frame_index")},
        "timestamp": {"dtype": "float32", "shape": [1]},
    }
    if exported:
        features.update({
            key: {"dtype": "float32", "shape": [width]}
            for key, width in (("ee_pos", 3), ("ee_quat", 4), ("gripper_width", 1))
        })
    else:
        features["observation.state"] = {"dtype": "float32", "shape": [state_dim]}
    prefix = "" if exported else "observation."
    if storage in ("separate", "both", "exported"):
        features.update(
            {prefix + key: {"dtype": "float32", "shape": [width]} for key, width in FLIGHT_STATE_DIMS.items()}
        )
    if contacts:
        features[prefix + "gripper_contact_force_n"] = {"dtype": "float32", "shape": [2]}
    settings = {"action_semantics": "ee_absolute", "state_keys": state_keys, "flight_state_frame": FLIGHT_STATE_FRAME}
    if exported:
        settings = {
            "openpi_export": {"source_action_semantics": "ee_absolute", "flight_state_frame": FLIGHT_STATE_FRAME}
        }
    info = {"features": features, "ambench": settings, "fps": 20, "total_frames": 3, "total_episodes": 1}
    rows = []
    for index in range(3):
        flight = {
            "base_pos": [1.0 + index / 100, 2.0, 3.0],
            "base_quat": [1.0, 0.0, 0.0, 0.0],
            "base_lin_vel": [0.2, 0.0, -0.1],
            "base_ang_vel": [0.0, 0.02, 0.0],
        }
        ee = [0.4, 0.0, 1.1, 1.0, 0.0, 0.0, 0.0, 0.25]
        row = {
            action_key: ee,
            image_key: {"bytes": b"image-placeholder", "path": None},
            "episode_index": 0,
            "frame_index": index,
            "timestamp": index / 20,
        }
        if exported:
            row.update(ee_pos=ee[:3], ee_quat=ee[3:7], gripper_width=ee[7])
        else:
            row["observation.state"] = ee + (
                [value for key in FLIGHT_STATE_DIMS for value in flight[key]] if storage in ("state", "both") else []
            )
        if storage in ("separate", "both", "exported"):
            row.update({prefix + key: value for key, value in flight.items()})
        if contacts:
            row[prefix + "gripper_contact_force_n"] = [1.3, 1.1]
        rows.append(row)
    rewrite_dataset(root, info, rows)
    return info, rows


def rewrite_dataset(root: Path, info: dict, rows: list[dict]) -> None:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/episode_000000.parquet")


def test_original_eight_dimensional_demos_do_not_imply_measured_flight_state(tmp_path: Path) -> None:
    write_dataset(tmp_path, "none")
    report = AUDIT.audit_dataset(tmp_path)
    assert report["status"] == "missing_measured_state"
    assert report["missing_measured_fields"] == list(FLIGHT_STATE_DIMS)
    assert report["ready"] is False


@pytest.mark.parametrize("storage", ["separate", "state", "both", "exported"])
def test_measured_fields_can_be_reused_without_recollection(tmp_path: Path, storage: str) -> None:
    write_dataset(tmp_path, storage)
    report = AUDIT.audit_dataset(tmp_path)
    assert report["ready"] is True, report
    assert report["rows_checked"] == 3
    assert report["episodes_checked"] == 1
    assert report["flight_state_frame"] == FLIGHT_STATE_FRAME
    np.testing.assert_allclose(report["measured_ranges"]["base_pos"]["max"], [1.02, 2, 3])


def test_force_variant_requires_real_contacts(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    missing = AUDIT.audit_dataset(tmp_path, require_contacts=True)
    assert missing["missing_measured_fields"] == ["gripper_contact_force_n"]
    write_dataset(tmp_path, contacts=True)
    assert AUDIT.audit_dataset(tmp_path, require_contacts=True)["ready"] is True


def test_duplicate_state_and_standalone_telemetry_must_agree(tmp_path: Path) -> None:
    info, rows = write_dataset(tmp_path, "both")
    rows[2]["observation.base_pos"][0] += 1
    rewrite_dataset(tmp_path, info, rows)
    report = AUDIT.audit_dataset(tmp_path)
    assert report["status"] == "invalid_or_unverified"
    assert "Conflicting copies of base_pos" in report["error"]
    assert report["rows_checked"] == 2


@pytest.mark.parametrize("fault", ["nan", "zero_quaternion", "time_gap", "wrong_width", "missing_column"])
def test_full_scan_finds_bad_later_measurement(tmp_path: Path, fault: str) -> None:
    info, rows = write_dataset(tmp_path)
    if fault == "nan":
        rows[2]["observation.base_lin_vel"][0] = float("nan")
    elif fault == "zero_quaternion":
        rows[2]["observation.base_quat"] = [0.0] * 4
    elif fault == "time_gap":
        rows[2]["timestamp"] += 0.1
    elif fault == "wrong_width":
        rows[2]["observation.base_ang_vel"] = [0.0] * 2
    else:
        for row in rows:
            del row["observation.base_ang_vel"]
    rewrite_dataset(tmp_path, info, rows)
    report = AUDIT.audit_dataset(tmp_path)
    assert report["status"] == "invalid_or_unverified", report
    assert report["ready"] is False
    assert "error" in report


def test_metadata_alone_never_certifies_dataset(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    report = AUDIT.audit_dataset(tmp_path, metadata_only=True)
    assert report["status"] == "metadata_present_unverified"
    assert report["ready"] is False
    assert report["rows_checked"] == 0


def test_wrong_reference_frame_is_not_silently_accepted(tmp_path: Path) -> None:
    info, rows = write_dataset(tmp_path)
    info["ambench"]["flight_state_frame"] = "body_velocity_xyzw"
    rewrite_dataset(tmp_path, info, rows)
    report = AUDIT.audit_dataset(tmp_path)
    assert report["status"] == "invalid_or_unverified"
    assert "Recorded flight frame" in report["error"]


def test_malformed_present_telemetry_is_distinct_from_missing_telemetry(tmp_path: Path) -> None:
    info, rows = write_dataset(tmp_path)
    info["features"]["observation.base_pos"]["shape"] = [4]
    del info["features"]["observation.base_ang_vel"]
    rewrite_dataset(tmp_path, info, rows)
    report = AUDIT.audit_dataset(tmp_path)
    assert report["status"] == "invalid_or_unverified"
    assert "observation.base_pos must declare shape" in report["error"]
