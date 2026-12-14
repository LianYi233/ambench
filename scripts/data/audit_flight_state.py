# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Check whether measured UAV state in existing demos supports the flight-conditioned EE baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from ambench.flight_state import (
    FLIGHT_STATE_DIMS,
    FLIGHT_STATE_FRAME,
    validate_flight_field,
)

STATE_DIMS = {"ee_pos": 3, "ee_quat": 4, "gripper_width": 1, "arm_joint_pos": 4, **FLIGHT_STATE_DIMS}


def resolve_root(path: Path) -> Path:
    """Accept one canonical dataset or its recorder session directory."""
    path = path.expanduser().resolve()
    if (path / "meta" / "info.json").is_file():
        return path
    if (path / "lerobot" / "meta" / "info.json").is_file():
        return path / "lerobot"
    raise FileNotFoundError(f"No meta/info.json under {path} or its lerobot child.")


def source_layout(info: dict[str, Any]) -> tuple[dict[str, list[tuple[str, int, int]]], dict[str, Any]]:
    """Locate measured fields by names and declared state slices, never by guessed values."""
    features = info["features"]
    metadata = info.get("ambench", info.get("am_isaac", {}))
    exported = "actions" in features and "ee_pos" in features
    settings = metadata.get("openpi_export", {}) if exported else metadata
    semantics = settings.get("source_action_semantics" if exported else "action_semantics", "ee_absolute")
    if semantics != "ee_absolute":
        raise ValueError(f"This baseline requires ee_absolute demonstrations, got {semantics!r}.")
    frame = settings.get("flight_state_frame")
    if frame is not None and frame != FLIGHT_STATE_FRAME:
        raise ValueError(f"Recorded flight frame {frame!r} differs from {FLIGHT_STATE_FRAME!r}.")

    sources: dict[str, list[tuple[str, int, int]]] = {key: [] for key in FLIGHT_STATE_DIMS}
    state_keys = []
    if "observation.state" in features:
        shape = features["observation.state"]["shape"]
        if len(shape) != 1:
            raise ValueError("observation.state must be a vector.")
        state_keys = metadata.get("state_keys")
        if state_keys is None and tuple(shape) == (8,):
            state_keys = ["ee_pos", "ee_quat", "gripper_width"]
        if (
            not isinstance(state_keys, list)
            or not all(isinstance(key, str) for key in state_keys)
            or len(state_keys) != len(set(state_keys))
        ):
            raise ValueError("Missing or duplicated state_keys for the recorded observation.state layout.")
        unknown = set(state_keys) - STATE_DIMS.keys()
        if unknown:
            raise ValueError(f"Unknown state dimensions for {sorted(unknown)}.")
        offset = 0
        for key in state_keys:
            width = STATE_DIMS[key]
            if key in sources:
                sources[key].append(("observation.state", offset, offset + width))
            offset += width
        if offset != shape[0]:
            raise ValueError(f"state_keys describe {offset} values, observation.state declares {shape[0]}.")
        if not {"ee_pos", "ee_quat", "gripper_width"}.issubset(state_keys):
            raise ValueError("The EE baseline requires measured ee_pos, ee_quat and gripper_width state.")
    elif not exported:
        raise ValueError("Missing observation.state in the canonical dataset.")
    else:
        for key, width in (("ee_pos", 3), ("ee_quat", 4), ("gripper_width", 1)):
            if key not in features or tuple(features[key]["shape"]) != (width,):
                raise ValueError(f"Missing or malformed EE state {key!r}.")
    for key, width in FLIGHT_STATE_DIMS.items():
        column = key if exported else "observation." + key
        if column in features:
            if tuple(features[column]["shape"]) != (width,):
                raise ValueError(f"{column} must declare shape ({width},).")
            sources[key].append((column, 0, width))

    action_key = "actions" if exported else "action"
    if action_key not in features or tuple(features[action_key]["shape"]) != (8,):
        raise ValueError("The flight-conditioned EE baseline requires the original 8D action.")
    image_key = "ee_image" if exported else "observation.images.ee_camera"
    if image_key not in features or features[image_key]["dtype"] not in ("image", "video"):
        raise ValueError(f"Missing image/video feature {image_key!r}.")
    contact_key = "gripper_contact_force_n" if exported else "observation.gripper_contact_force_n"
    if contact_key in features and tuple(features[contact_key]["shape"]) != (2,):
        raise ValueError(f"{contact_key} must contain left and right contact forces.")
    return sources, {
        "format": "openpi_export" if exported else "canonical",
        "action_key": action_key,
        "image_key": image_key,
        "image_dtype": features[image_key]["dtype"],
        "contact_key": contact_key if contact_key in features else None,
        "state_keys": state_keys,
        "flight_state_frame": frame or FLIGHT_STATE_FRAME,
        "frame_declared": frame is not None,
    }


def audit_dataset(path: Path, *, metadata_only: bool = False, require_contacts: bool = False) -> dict[str, Any]:
    """Audit every numeric Parquet row when flight fields exist, including episode continuity."""
    report: dict[str, Any] = {"dataset_root": str(path), "ready": False, "rows_checked": 0}
    try:
        root = resolve_root(path)
        info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
        sources, layout = source_layout(info)
        report.update(dataset_root=str(root), sources=sources, **layout)
        missing = [key for key, locations in sources.items() if not locations]
        if require_contacts and not layout["contact_key"]:
            missing.append("gripper_contact_force_n")
        report["missing_measured_fields"] = missing
        report["declared_frames"] = info.get("total_frames")
        report["declared_episodes"] = info.get("total_episodes")
        if missing:
            report.update(
                status="missing_measured_state",
                next_step=(
                    "Locate a synchronized richer raw dataset or record new demonstrations with measured flight"
                    " telemetry."
                ),
            )
            return report
        if metadata_only:
            report.update(
                status="metadata_present_unverified", next_step="Run without --metadata_only to validate the rows."
            )
            return report

        # The missing-state verdict above needs only NumPy. Full auditing adds PyArrow,
        # without decoding videos or importing Isaac, Torch, OpenPI or LeRobot.
        import pyarrow.parquet as pq

        fps = float(info["fps"])
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid dataset FPS.")
        files = sorted((root / "data").rglob("*.parquet"))
        if not files:
            raise ValueError("No data Parquet shards found.")
        columns = {column for locations in sources.values() for column, _, _ in locations}
        columns.update((layout["action_key"], "timestamp", "episode_index", "frame_index"))
        if "observation.state" in info["features"]:
            columns.add("observation.state")
        else:
            columns.update(("ee_pos", "ee_quat", "gripper_width"))
        if layout["contact_key"]:
            columns.add(layout["contact_key"])

        previous: dict[int, tuple[int, float]] = {}
        min_values = {key: np.full(width, np.inf) for key, width in FLIGHT_STATE_DIMS.items()}
        max_values = {key: np.full(width, -np.inf) for key, width in FLIGHT_STATE_DIMS.items()}
        for file in files:
            parquet = pq.ParquetFile(file)
            names = set(parquet.schema_arrow.names)
            required = columns | ({layout["image_key"]} if layout["image_dtype"] == "image" else set())
            if not required.issubset(names):
                raise ValueError(f"{file.name} is missing columns {sorted(required - names)}.")
            for batch in parquet.iter_batches(batch_size=4096, columns=sorted(columns)):
                for row in batch.to_pylist():
                    numeric = {}
                    for key in columns:
                        value = np.asarray(row[key], dtype=np.float64).reshape(-1)
                        if not value.size or not np.isfinite(value).all():
                            raise ValueError(f"Nonfinite or empty {key} in {file.name}, row {report['rows_checked']}.")
                        expected = info["features"].get(key, {}).get("shape")
                        if expected is not None and tuple(expected) != value.shape:
                            raise ValueError(f"Wrong {key} shape {value.shape}, expected {expected}.")
                        numeric[key] = value
                    for key in ("episode_index", "frame_index", "timestamp"):
                        if numeric[key].size != 1:
                            raise ValueError(f"{key} must be scalar.")
                    episode, index = (int(numeric[key][0]) for key in ("episode_index", "frame_index"))
                    if (
                        episode < 0
                        or index < 0
                        or episode != numeric["episode_index"][0]
                        or index != numeric["frame_index"][0]
                    ):
                        raise ValueError("Invalid episode_index or frame_index.")
                    timestamp = float(numeric["timestamp"][0])
                    expected_index = previous.get(episode, (-1, -1.0))[0] + 1
                    if index != expected_index or timestamp <= previous.get(episode, (-1, -1.0))[1]:
                        raise ValueError(f"Noncontiguous frames or nonmonotonic time in episode {episode}.")
                    if abs(timestamp - index / fps) > max(1e-4, 0.02 / fps):
                        raise ValueError(f"Frame/time mismatch in episode {episode}, frame {index}.")
                    previous[episode] = (index, timestamp)
                    for key, locations in sources.items():
                        values = [
                            validate_flight_field(key, numeric[column][start:stop]) for column, start, stop in locations
                        ]
                        if any(not np.allclose(values[0], value, rtol=1e-5, atol=1e-6) for value in values[1:]):
                            raise ValueError(f"Conflicting copies of {key} in episode {episode}, frame {index}.")
                        min_values[key] = np.minimum(min_values[key], values[0])
                        max_values[key] = np.maximum(max_values[key], values[0])
                    if layout["contact_key"] and np.any(numeric[layout["contact_key"]] < 0):
                        raise ValueError("Contact force magnitudes cannot be negative.")
                    report["rows_checked"] += 1
        if not report["rows_checked"]:
            raise ValueError("No rows in data shards.")
        for key, actual in (("total_frames", report["rows_checked"]), ("total_episodes", len(previous))):
            if key in info and info[key] != actual:
                raise ValueError(f"{key} declares {info[key]}, found {actual}.")
        if layout["image_dtype"] == "video" and not any((root / "videos").rglob("*.mp4")):
            raise ValueError("Video features are declared but no local MP4 files were found.")
        report.update(
            status="ready",
            ready=True,
            files_checked=len(files),
            episodes_checked=len(previous),
            measured_ranges={
                key: {"min": min_values[key].tolist(), "max": max_values[key].tolist()} for key in sources
            },
            image_check="Metadata and storage presence only. Export performs actual image/video reads.",
            next_step=(
                "Recompute normalization statistics and train the new configuration using this flight-aware export."
                if layout["format"] == "openpi_export"
                else (
                    "Export with --include_flight_state, recompute normalization statistics and train the new"
                    " configuration."
                )
            ),
        )
    except (OSError, ImportError, KeyError, TypeError, ValueError, OverflowError) as exc:
        report.update(status="invalid_or_unverified", error=str(exc))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_roots", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, help="Optional JSON report path.")
    parser.add_argument(
        "--metadata_only", action="store_true", help="Check declared fields without validating Parquet rows."
    )
    parser.add_argument(
        "--require_contacts", action="store_true", help="Also require measured left/right forces for the 23D variant."
    )
    args = parser.parse_args()
    reports = [
        audit_dataset(path, metadata_only=args.metadata_only, require_contacts=args.require_contacts)
        for path in args.dataset_roots
    ]
    payload = {"ready": all(report["ready"] for report in reports), "datasets": reports}
    rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    print(rendered, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    if not payload["ready"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
