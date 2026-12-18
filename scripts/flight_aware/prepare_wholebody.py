# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Relabel the matched 80+36 EE demonstrations while keeping their exact wrist frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from prepare_joint_data import (
    REPO_ROOT,
    file_digest,
    json_digest,
    read_json,
    read_jsonl,
    require,
    write_json,
)

sys.path.insert(0, str(REPO_ROOT / "source/ambench"))
from ambench.flight_state import FLIGHT_STATE_DIMS, FLIGHT_STATE_FRAME

EE_ID = "am_bench/lemon_flight116"
BODY_ID = "am_bench/lemon_wholebody116"
DEFAULT_ROOT = REPO_ROOT / "datasets/openpi"
STRIDE = 6
SOURCES = {"original80": 80, "supplement36": 36}
LABELS = [
    "base_x",
    "base_y",
    "base_z",
    "qw",
    "qx",
    "qy",
    "qz",
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "gripper",
]
JOINTS = ["joint1", "joint2", "joint3", "joint4"]


def solver_digest() -> str:
    package = REPO_ROOT / "source/ambench/ambench"
    inputs = [
        Path(__file__).resolve(),
        Path(__file__).with_name("wholebody_ik.py"),
        package / "controllers/pyroki_ik_ctrl.py",
        package / "controllers/pyroki_ctrl/floating_base_ik.py",
        package / "robots/fa_hexa.py",
        package / "assets/robots/urdf/hexa_scorpion.urdf",
        package / "tasks/base/robot_profiles.py",
        package / "tasks/lemon_harvesting/lemon_harvesting_env_cfg.py",
    ]
    return json_digest([file_digest(path) for path in inputs])


def verify_dataset(root: Path, *, wholebody: bool) -> dict:
    """Check the actual files, including the source mapping and any post-transfer corruption."""
    manifest = read_json(root / "joint_training_manifest.json")
    info = read_json(root / "meta/info.json")
    expected_id = BODY_ID if wholebody else EE_ID
    require(
        manifest["status"] == "ready" and manifest["repo_id"] == expected_id,
        f"Need verified {expected_id}",
    )
    require(
        info["fps"] == 20 and info["total_episodes"] == manifest["total_episodes"] == 116,
        "Expected 116 at 20 Hz",
    )
    require(info["total_frames"] == manifest["total_frames"] > 0, "Dataset length mismatch")
    require(
        info["features"]["actions"]["shape"] == [12 if wholebody else 8],
        "Wrong action width",
    )
    schema = info["ambench"]["openpi_export"]
    require(schema["flight_state_frame"] == FLIGHT_STATE_FRAME, "Unexpected base frame")
    require(
        schema["flight_state_fields"] == list(FLIGHT_STATE_DIMS),
        "Unexpected flight fields",
    )
    if wholebody:
        require(
            schema["action_semantics"] == "base_joint_absolute",
            "Not a direct-control dataset",
        )
        require(
            info["features"]["arm_joint_pos"]["shape"] == [4],
            "Missing measured or reconstructed joints",
        )
    rows = manifest["episode_mapping"]
    require(len(rows) == 116, "Missing episode provenance")
    require(
        sum(row["logical_frames"] for row in rows) == info["total_frames"],
        "Incomplete episode mapping",
    )
    for i, row in enumerate(rows):
        role, idx = ("original80", i) if i < 80 else ("supplement36", i - 80)
        require(
            (row["output_episode_index"], row["source_id"], row["source_episode_index"]) == (i, role, idx)
            and row["logical_frames"] == row["raw_frames"] // STRIDE > 0,
            f"Unexpected provenance at episode {i}",
        )
    digests = manifest["dataset_files"]
    require(
        json_digest(digests) == manifest["export_content_sha256"],
        "Manifest digest mismatch",
    )
    paths = {str(p.relative_to(root)) for d in ("data", "meta") for p in (root / d).rglob("*") if p.is_file()}
    require(paths == set(digests), "Missing or unexpected data/meta files")
    for name in sorted(paths):
        require(
            file_digest(root / name) == digests[name],
            f"Damaged or stale dataset file: {name}",
        )
    return manifest


def _array(column: Any) -> np.ndarray:
    return np.asarray(column.to_pylist(), dtype=np.float32)


def raw_episodes(session: Path, count: int) -> dict[int, dict[str, np.ndarray]]:
    """Read raw numeric columns once even when episodes share LeRobot v3 shards."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = session / "lerobot"
    info = read_json(root / "meta/info.json")
    require(
        info["fps"] == 120 and info["total_episodes"] == count,
        f"Wrong source: {session}",
    )
    require(
        info["ambench"]["state_keys"] == ["ee_pos", "ee_quat", "gripper_width"],
        "Unexpected EE state layout",
    )
    require(info["ambench"]["action_semantics"] == "ee_absolute", "Expected 8D EE commands")
    columns = [
        "episode_index",
        "frame_index",
        "action",
        "observation.state",
        "observation.gripper_joint_pos",
    ]
    columns.extend("observation." + name for name in FLIGHT_STATE_DIMS)
    shards = [pq.read_table(p, columns=columns) for p in sorted((root / "data").rglob("*.parquet"))]
    require(bool(shards), f"No raw data under {root}")
    data = pa.concat_tables(shards).sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
    ids = data["episode_index"].to_numpy()
    unique, starts, lengths = np.unique(ids, return_index=True, return_counts=True)
    require(np.array_equal(unique, np.arange(count)), "Unexpected source episode IDs")
    episodes = {}
    for idx, start, length in zip(unique, starts, lengths, strict=True):
        table = data.slice(int(start), int(length))
        require(
            np.array_equal(table["frame_index"].to_numpy(), np.arange(length)),
            f"Frame gap in {idx}",
        )
        values = {name.removeprefix("observation."): _array(table[name]) for name in columns[2:]}
        for key, dim in {
            "state": 8,
            "action": 8,
            "gripper_joint_pos": 2,
            **FLIGHT_STATE_DIMS,
        }.items():
            require(
                values[key].shape == (length, dim) and np.isfinite(values[key]).all(),
                f"Invalid {key} in {idx}",
            )
        episodes[int(idx)] = values
    return episodes


def joint_feedback(path: Path, rows: list[dict]) -> dict[int, np.ndarray]:
    """Match the 36 saved successes by original trial ID, never by position in the 40 attempts."""
    selected = {r["trial_id"]: r["raw_frames"] for r in rows if r["source_id"] == "supplement36"}
    require(len(selected) == SOURCES["supplement36"], "Duplicate or missing supplemental trial IDs")
    joints = {i: [] for i in selected}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            trial = row["trial_id"]
            if trial not in selected or not row["command_executed"]:
                continue
            require(
                row["recorded_frame_index"] == len(joints[trial]),
                f"Misaligned feedback in trial {trial}",
            )
            joints[trial].append(row["observation"]["arm_joint_pos"])
    arrays = {idx: np.asarray(values, dtype=np.float32) for idx, values in joints.items()}
    for idx, array in arrays.items():
        require(
            array.shape == (selected[idx], 4) and np.isfinite(array).all(),
            f"Missing arm data in trial {idx}",
        )
    return arrays


def check_alignment(table: Any, raw: dict[str, np.ndarray], row: dict) -> None:
    """Prove exact numeric correspondence to the original wrist-image export before replacing labels."""
    n = row["logical_frames"]
    require(
        len(raw["state"]) == row["raw_frames"] and len(table) == n,
        "Wrong raw or exported length",
    )
    require(
        np.array_equal(table["frame_index"].to_numpy(), np.arange(n)),
        "Noncontiguous exported frames",
    )
    require(
        np.all(table["episode_index"].to_numpy() == row["output_episode_index"]),
        "Episode mismatch",
    )
    pairs = {
        "actions": raw["action"],
        "ee_pos": raw["state"][:, :3],
        "ee_quat": raw["state"][:, 3:7],
        "gripper_width": raw["state"][:, 7:],
        **{name: raw[name] for name in FLIGHT_STATE_DIMS},
    }
    for key, raw_feature in pairs.items():
        sample = raw_feature[: n * STRIDE : STRIDE]
        exported = _array(table[key]).reshape(n, -1)
        require(
            exported.shape == sample.shape and np.allclose(sample, exported, atol=1e-6, rtol=0),
            f"Misaligned {key}",
        )


def replace_labels(table: Any, joints: np.ndarray, commands: np.ndarray, stats: dict) -> Any:
    """Preserve encoded image bytes, timestamps and the pinned HF Sequence metadata."""
    import pyarrow as pa

    metadata = dict(table.schema.metadata)
    hf = json.loads(metadata[b"huggingface"])
    features = hf["info"]["features"]
    for name, size, values in (("actions", 12, commands), ("arm_joint_pos", 4, joints)):
        x = np.ascontiguousarray(values[: len(table) * STRIDE : STRIDE], dtype=np.float32)
        require(x.shape == (len(table), size) and np.isfinite(x).all(), f"Invalid {name}")
        vector = pa.FixedSizeListArray.from_arrays(pa.array(x.ravel()), size)
        if name == "actions":
            table = table.set_column(table.schema.get_field_index(name), name, vector)
        else:
            table = table.append_column(name, vector)
        features[name] = {
            "_type": "Sequence",
            "feature": {"dtype": "float32", "_type": "Value"},
            "length": size,
        }
        stats[name] = {f: getattr(x, f)(axis=0).tolist() for f in ("mean", "std", "min", "max")}
        stats[name]["count"] = [len(table)]
    metadata[b"huggingface"] = json.dumps(hf).encode()
    return table.replace_schema_metadata(metadata)


def solve_episode(solver: Any, raw: dict, measured: np.ndarray | None, cache: Path, version: str) -> tuple:
    """Cache complete 120 Hz results only, keyed to both telemetry and solver inputs."""
    digest = hashlib.sha256(version.encode())
    for name in sorted(raw):
        digest.update(raw[name].tobytes())
    if measured is not None:
        digest.update(measured.tobytes())
    fingerprint = digest.hexdigest()
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            if str(data["fingerprint"]) == fingerprint:
                return data["joints"], data["commands"], json.loads(str(data["report"]))
    joints, commands, report = solver.relabel(
        raw["state"][:, :7],
        np.hstack((raw["base_pos"], raw["base_quat"])),
        raw["state"][:, 7:],
        raw["action"],
        measured_joints=measured,
        finger_joints=raw["gripper_joint_pos"],
    )
    temp = cache.with_suffix(".tmp.npz")
    np.savez(
        temp,
        fingerprint=fingerprint,
        joints=joints,
        commands=commands,
        report=json.dumps(report, allow_nan=False),
    )
    temp.replace(cache)
    return joints, commands, report


def prepare(args: argparse.Namespace, manifest: dict, solver: Any) -> None:
    import pyarrow.parquet as pq

    source, output = args.source, args.output
    info = read_json(source / "meta/info.json")
    mapping = manifest["episode_mapping"]
    pools = {p["source_id"]: Path(p["session_root"]) for p in manifest["source_pools"]}
    sessions = {
        "original80": args.original_session or pools["original80"],
        "supplement36": args.supplement_session or pools["supplement36"],
    }
    measured = joint_feedback(sessions["supplement36"] / "feedback_steps.jsonl", mapping)
    stats = read_jsonl(source / "meta/episodes_stats.jsonl")
    require(len(stats) == len(mapping), "Missing episode statistics")
    cache = output.parent / f".{output.name}-ik"
    cache.mkdir(parents=True, exist_ok=True)
    version = solver_digest()
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-export-", dir=output.parent) as tmp:
        staging = Path(tmp) / "dataset"
        shutil.copytree(source / "meta", staging / "meta")
        # Check one episode from each source before the full batch, including ground-truth arm telemetry.
        raw_sets = {role: raw_episodes(sessions[role], count) for role, count in SOURCES.items()}
        order = [80, 0] + [i for i in range(116) if i not in (80, 0)]
        for idx in order[:2] if args.pilot else order:
            row = mapping[idx]
            role = row["source_id"]
            raw = raw_sets[role][row["source_episode_index"]]
            path = Path("data/chunk-000") / f"episode_{idx:06d}.parquet"
            table = pq.read_table(source / path)
            print(f"[IK] output={idx} source={role} trial={row['trial_id']}", flush=True)
            check_alignment(table, raw, row)
            arm = measured[row["trial_id"]] if role == "supplement36" else None
            joints, commands, report = solve_episode(solver, raw, arm, cache / f"{idx:03d}.npz", version)
            n = row["raw_frames"]
            require(
                joints.shape == (n, 4) and commands.shape == (n, 12),
                "Wrong joint/command shape",
            )
            require(
                np.isfinite(joints).all() and np.isfinite(commands).all(),
                "Invalid solver values",
            )
            require(
                np.allclose(np.linalg.norm(commands[:, 3:7], axis=1), 1, atol=1e-4),
                "Bad command quaternion",
            )
            require(
                np.array_equal(commands[:, -1], raw["action"][:, -1]),
                "Gripper command mismatch",
            )
            require(stats[idx]["episode_index"] == idx, "Statistics order mismatch")
            updated = replace_labels(table, joints, commands, stats[idx]["stats"])
            (staging / path).parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(updated, staging / path)
            row["wholebody_ik"] = report
            print(f"[OK] episode={idx} {json.dumps(report, allow_nan=False)}", flush=True)
        if args.pilot:
            print("PILOT_OK=2 (cached only, no training dataset published)")
            return
        with (staging / "meta/episodes_stats.jsonl").open("w") as stream:
            for item in stats:
                print(json.dumps(item, allow_nan=False), file=stream)
        for key, names in (("actions", LABELS), ("arm_joint_pos", JOINTS)):
            info["features"][key] = {
                "dtype": "float32",
                "shape": [len(names)],
                "names": names,
            }
        info["ambench"]["openpi_export"].update(
            action_semantics="base_joint_absolute",
            label_source="120 Hz sequential IK replay of EE targets; 20 Hz samples at frames 0,6,...",
            arm_observations="original80: analytic reconstruction; supplement36: measured feedback",
        )
        write_json(staging / "meta/info.json", info)
        manifest.update(
            repo_id=BODY_ID,
            mode="wholebody",
            parent_export_sha256=manifest["export_content_sha256"],
            solver_sha256=version,
            label_method="kinematic_replay",
            action_semantics="base_joint_absolute",
            raw_session_paths={k: str(v) for k, v in sessions.items()},
        )
        manifest["dataset_files"] = {
            str(path.relative_to(staging)): file_digest(path) for path in staging.rglob("*") if path.is_file()
        }
        manifest["export_content_sha256"] = json_digest(manifest["dataset_files"])
        write_json(staging / "joint_training_manifest.json", manifest)
        verify_dataset(staging, wholebody=True)
        require(not output.exists(), f"Refusing to replace {output}")
        staging.rename(output)
    print(f"WHOLEBODY_READY={output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_ROOT / EE_ID)
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT / BODY_ID)
    parser.add_argument("--original-session", type=Path)
    parser.add_argument("--supplement-session", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        saved = verify_dataset(args.output, wholebody=True)
        require(
            saved.get("solver_sha256") == solver_digest(), "Solver or robot configuration has changed since export."
        )
        if args.source.is_dir():
            parent = verify_dataset(args.source, wholebody=False)
            require(saved["parent_export_sha256"] == parent["export_content_sha256"], "The source dataset has changed.")
        print(f"[OK] 116 verified whole-body episodes at {args.output}")
        return
    require(
        not args.output.exists(),
        f"Output already exists: {args.output}. Use --verify-only or a new --output.",
    )
    manifest = verify_dataset(args.source, wholebody=False)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    try:
        from wholebody_ik import WholeBodyIK

        prepare(args, manifest, WholeBodyIK())
    finally:
        app.close()


if __name__ == "__main__":
    main()
