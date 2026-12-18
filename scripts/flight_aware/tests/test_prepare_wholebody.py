# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the complete LeRobot 80+36 relabeling path with a deterministic solver."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_wholebody as wb


def _source(tmp: Path) -> argparse.Namespace:
    root = tmp / "ee"
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    mapping, pools, trace = [], [], []
    quat = [1, 0, 0, 0]
    for role, count in wb.SOURCES.items():
        session = tmp / role
        folder = session / "lerobot"
        (folder / "meta").mkdir(parents=True)
        (folder / "data").mkdir()
        pools.append({"source_id": role, "session_root": str(session)})
        schema = {"state_keys": ["ee_pos", "ee_quat", "gripper_width"], "action_semantics": "ee_absolute"}
        wb.write_json(folder / "meta/info.json", {"fps": 120, "total_episodes": count, "ambench": schema})
        raw = []
        for i in range(count):
            k = len(mapping)
            trial = i + 4 if i >= 12 else i
            mapping.append(
                {
                    "source_id": role,
                    "source_episode_index": i,
                    "output_episode_index": k,
                    "trial_id": trial,
                    "logical_frames": 2,
                    "raw_frames": 13,
                }
            )
            logical = []
            for t in range(13):  # one remainder frame must be excluded
                pos = [k / 100, t / 100, 1]
                action = [*pos, *quat, 1 if t < 6 else -1]
                flight = {"base_pos": pos, "base_quat": quat, "base_lin_vel": [0] * 3, "base_ang_vel": [0] * 3}
                row = {"episode_index": i, "frame_index": t, "action": action}
                fields = dict(state=[*pos, *quat, 0.04], gripper_joint_pos=[0.02] * 2, **flight)
                raw.append({**row, **{"observation." + name: v for name, v in fields.items()}})
                if role == "supplement36":
                    trace.append(
                        {
                            "trial_id": trial,
                            "recorded_frame_index": t,
                            "command_executed": True,
                            "observation": {"arm_joint_pos": [trial / 100, t / 100, 0, 0]},
                        }
                    )
                if t in (0, 6):
                    logical.append(
                        dict(
                            episode_index=k,
                            frame_index=t // 6,
                            actions=action,
                            ee_pos=pos,
                            ee_quat=quat,
                            gripper_width=0.04,
                            ee_image={"bytes": bytes([k, t])},
                            **flight,
                        )
                    )
            hf = {"info": {"features": {"ee_image": {"_type": "Image"}, "actions": {"length": 8}}}}
            table = pa.Table.from_pylist(logical).replace_schema_metadata({b"huggingface": json.dumps(hf).encode()})
            pq.write_table(table, root / f"data/chunk-000/episode_{k:06d}.parquet")
        for j in range(2):  # adjacent samples of every episode live in different shards
            pq.write_table(pa.Table.from_pylist(raw[j::2]), folder / f"data/{j}.parquet")
    trace.insert(1, {"trial_id": 12, "command_executed": True})
    (tmp / "supplement36/feedback_steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in trace))
    (root / "meta/episodes_stats.jsonl").write_text(
        "".join(json.dumps({"episode_index": k, "stats": {}}) + "\n" for k in range(116))
    )
    schema = {"flight_state_frame": wb.FLIGHT_STATE_FRAME, "flight_state_fields": list(wb.FLIGHT_STATE_DIMS)}
    totals = {"total_episodes": 116, "total_frames": 232}
    wb.write_json(
        root / "meta/info.json",
        dict(fps=20, **totals, features={"actions": {"shape": [8]}}, ambench={"openpi_export": schema}),
    )
    files = {str(p.relative_to(root)): wb.file_digest(p) for p in root.rglob("*") if p.is_file()}
    wb.write_json(
        root / "joint_training_manifest.json",
        dict(
            repo_id=wb.EE_ID,
            status="ready",
            **totals,
            dataset_files=files,
            export_content_sha256=wb.json_digest(files),
            source_pools=pools,
            episode_mapping=mapping,
        ),
    )
    return argparse.Namespace(
        source=root, output=tmp / "body", original_session=None, supplement_session=None, pilot=True
    )


class _Solver:
    calls = 0

    def relabel(self, ee, base, width, actions, *, measured_joints, finger_joints):
        self.calls += 1
        assert len(ee) == 13
        np.testing.assert_allclose(width[:, 0], finger_joints.sum(axis=1))
        joints = measured_joints if measured_joints is not None else np.zeros((len(base), 4))
        return joints, np.c_[base, joints + 0.01, actions[:, -1]], {"raw_steps": len(base)}


def test_joint_export(tmp_path: Path) -> None:
    args = _source(tmp_path)
    solver = _Solver()
    wb.prepare(args, wb.verify_dataset(args.source, wholebody=False), solver)
    assert solver.calls == 2 and not args.output.exists()
    args.pilot = False
    wb.prepare(args, wb.verify_dataset(args.source, wholebody=False), solver)
    assert solver.calls == 116
    assert sorted(p.name for p in (args.output / "data/chunk-000").glob("*.parquet")) == [
        f"episode_{i:06d}.parquet" for i in range(116)
    ]
    wb.verify_dataset(args.output, wholebody=True)
    wb.verify_dataset(args.source, wholebody=False)
    path = args.output / "data/chunk-000/episode_000092.parquet"
    result = pq.read_table(path)
    assert result["ee_image"].to_pylist() == [{"bytes": bytes([92, t])} for t in (0, 6)]
    np.testing.assert_allclose(result["arm_joint_pos"].to_pylist(), [[0.16, 0, 0, 0], [0.16, 0.06, 0, 0]])
    np.testing.assert_allclose(
        np.array(result["actions"].to_pylist())[:, [7, 8, 11]], [[0.17, 0.01, 1], [0.17, 0.07, -1]]
    )
    hf = json.loads(result.schema.metadata[b"huggingface"])["info"]["features"]
    assert (hf["actions"]["length"], hf["arm_joint_pos"]["length"], hf["ee_image"]["_type"]) == (12, 4, "Image")
    stats = wb.read_jsonl(args.output / "meta/episodes_stats.jsonl")[92]["stats"]
    np.testing.assert_allclose(stats["actions"]["mean"][7:9], [0.17, 0.04])
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Damaged"):
        wb.verify_dataset(args.output, wholebody=True)


def test_invalid_inputs(tmp_path: Path) -> None:
    args = _source(tmp_path)
    raw = wb.raw_episodes(tmp_path / "original80", 80)[0]
    raw["action"][6, 2] += 1
    table = pq.read_table(args.source / "data/chunk-000/episode_000000.parquet")
    with pytest.raises(ValueError, match="Misaligned actions"):
        wb.check_alignment(table, raw, {"raw_frames": 13, "logical_frames": 2, "output_episode_index": 0})

    mapping = wb.verify_dataset(args.source, wholebody=False)["episode_mapping"]
    trace = tmp_path / "supplement36/feedback_steps.jsonl"
    trace.write_text(trace.read_text().split("\n", 1)[1])
    with pytest.raises(ValueError, match="Misaligned feedback"):
        wb.joint_feedback(trace, mapping)
    folder = tmp_path / "original80/lerobot/data"
    pq.write_table(pq.read_table(folder / "0.parquet").slice(0, 1), folder / "duplicate.parquet")
    with pytest.raises(ValueError, match="Frame gap"):
        wb.raw_episodes(tmp_path / "original80", 80)
