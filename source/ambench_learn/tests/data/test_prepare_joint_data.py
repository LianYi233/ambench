# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for selecting only successful paired trials and publishing a joint export."""

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
SPEC = importlib.util.spec_from_file_location(
    "prepare_joint_data", REPO_ROOT / "scripts/flight_aware/prepare_joint_data.py"
)
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)
PROMPT = "pick the yellow lemon and place it in the bin"


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def save_jsonl(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(value) + "\n" for value in values), encoding="utf-8")


def make_dataset(root, lengths, *, exported=False):
    fps = 20 if exported else 120
    prefix = "" if exported else "observation."
    features = {}
    fields = {
        "base_pos": [0.0, 0.0, 1.0],
        "base_quat": [1.0, 0.0, 0.0, 0.0],
        "base_lin_vel": [0.1, 0.0, 0.0],
        "base_ang_vel": [0.0, 0.0, 0.0],
        "gripper_contact_force_w": [2.0, 0.0, 0.0, -2.0, 0.0, 0.0],
        "gripper_contact_force_n": [2.0, 2.0],
        "gripper_net_force_w": [2.0, 0.0, 0.0, -2.0, 0.0, 0.0],
        "gripper_joint_pos": [0.02, 0.02],
        "gripper_joint_vel": [0.0, 0.0],
    }
    for key, value in fields.items():
        features[prefix + key] = {"dtype": "float32", "shape": [len(value)]}
    state = [0.2, 0.0, 1.1, 1.0, 0.0, 0.0, 0.0, 0.04]
    image_key = "ee_image" if exported else "observation.images.ee_camera"
    features[image_key] = {"dtype": "image", "shape": [1, 1, 3]}
    features["actions" if exported else "action"] = {"dtype": "float32", "shape": [8]}
    if exported:
        for key, value in (("ee_pos", state[:3]), ("ee_quat", state[3:7]), ("gripper_width", state[7:])):
            features[key] = {"dtype": "float32", "shape": [len(value)]}
    else:
        features["observation.state"] = {"dtype": "float32", "shape": [8]}
    rows = []
    for episode, length in enumerate(lengths):
        for frame in range(length):
            row = {prefix + key: value for key, value in fields.items()}
            row.update(episode_index=episode, frame_index=frame, timestamp=frame / fps)
            row["actions" if exported else "action"] = state
            row[image_key] = {"bytes": b"synthetic-image", "path": None}
            if exported:
                row.update(ee_pos=state[:3], ee_quat=state[3:7], gripper_width=state[7:])
            else:
                row["observation.state"] = state
            rows.append(row)
    settings = {"flight_state_frame": "env_origin_world_wxyz"}
    if exported:
        settings["source_action_semantics"] = "ee_absolute"
        metadata = {"openpi_export": settings}
    else:
        settings.update(action_semantics="ee_absolute", state_keys=["ee_pos", "ee_quat", "gripper_width"])
        settings["lemon_contact_model"] = {
            "mode": "compliant",
            "stiffness": 2000.0,
            "damping": 10.0,
            "material_override": True,
            "material_protocol": "preserve_original_v2",
            "resolved_materials": [{
                "source_material": "/World/material",
                "colliders": ["/World/lemon"],
                "static_friction": 0.5,
                "dynamic_friction": 0.5,
                "restitution": 0.0,
            }],
        }
        metadata = settings
    save_json(
        root / "meta/info.json",
        {
            "fps": fps,
            "features": features,
            "total_episodes": len(lengths),
            "total_frames": len(rows),
            "ambench": metadata,
        },
    )
    save_jsonl(
        root / "meta/episodes.jsonl",
        [{"episode_index": index, "length": length, "tasks": [PROMPT]} for index, length in enumerate(lengths)],
    )
    save_jsonl(root / "meta/tasks.jsonl", [{"task_index": 0, "task": PROMPT}])
    (root / "data/chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), root / "data/chunk-000/episode_000000.parquet")


def make_original(raw_root):
    session = raw_root / "lemon_flight80/LemonHarvestingFAHexaAbsPID/demo-original"
    make_dataset(session / "lerobot", [12] * 80)
    records = []
    for index in range(80):
        records.append({
            "trial_id": index,
            "completed": True,
            "success": True,
            "saved_episode_index": index,
            "executed_steps": 12,
            "battery": {"elapsed_s": 0.1, "energy_used_j": 100.0},
        })
        preview = session / f"videos/scripted-ee_camera-env0-eps{index}.mp4"
        preview.parent.mkdir(exist_ok=True)
        preview.write_bytes(b"synthetic-preview")
    save_jsonl(session / "energy_trials.jsonl", records)
    save_json(
        session / "energy_summary.json",
        {"successful_trials": 80, "incomplete_trials": 0, "completed_trials": 80, "failed_trials": 0},
    )
    return session


def make_supplement(raw_root):
    session = raw_root / "lemon_flight_diverse/run-session/main/LemonHarvestingFAHexaAbsPID/demo-supplement"
    make_dataset(session / "lerobot", [12 + 6 * (index % 2) for index in range(36)])
    records, audited, groups = [], [], []
    saved_index = 0
    conditions = ["stable", "forward_drift", "lateral_drift", "precontact_disturbance"]
    for index in range(40):
        group = index // 4
        success = group != 4
        row = {
            "trial_id": index,
            "group_id": f"main-layout-{group:03d}",
            "layout_id": group,
            "pair_seed": 93000 + group,
            "trajectory_seed": 1093000 + group,
            "condition": conditions[index % 4],
            "completed": True,
            "success": success,
            "task_success": success,
            "saved_episode_index": saved_index if success else None,
            "scene_signature": f"scene-{group}",
            "waypoint_signature": f"waypoints-{group}",
            "executed_steps": 12,
            "battery": {"elapsed_s": 0.1, "energy_used_j": 100.0},
            "success_criteria": {"lemon_grasped_and_detached": success, "lemon_delivered_released": success},
        }
        if success:
            row["video_path"] = f"videos/scripted-ee_camera-env0-eps{saved_index}.mp4"
            video = session / row["video_path"]
            video.parent.mkdir(exist_ok=True)
            video.write_bytes(b"synthetic-preview")
            saved_index += 1
        records.append(row)
        audited.append({**row, "errors": []})
        if index % 4 == 0:
            groups.append({"group_id": row["group_id"], "geometry_matched": True, "successful_quartet": success})
    save_jsonl(session / "diversity_trials.jsonl", records)
    report = {
        "suite": "main",
        "session_root": "/previous-machine/main/demo-supplement",
        "process_exit_code": 0,
        "finalized": True,
        "ready_for_next_stage": False,
        "saved_outputs": {"passed": True, "saved_episodes": 36, "errors": []},
        "flight_state_check_passed": True,
        "contacts_check_passed": True,
        "audit": {
            "suite": "main",
            "scheduled_trials": 40,
            "recorded_trial_rows": 40,
            "completed_trials": 40,
            "successful_trials": 36,
            "collection_complete": True,
            "protocol_valid": True,
            "usable_for_training": False,
            "diversity_evidence": "observed",
            "candidate_episode_indices": list(range(36)),
            "groups": groups,
            "trials": audited,
            "errors": [],
        },
    }
    save_json(session / "diversity_audit.json", report)
    return session


@pytest.fixture
def raw_sessions(tmp_path):
    raw = tmp_path / "raw"
    return raw, make_original(raw), make_supplement(raw)


def fake_export(monkeypatch, *, fail=False, wrong_lengths=False):
    real_run = prepare.subprocess.run

    def run(command, **kwargs):
        if str(command[1]).endswith("export_lerobot_to_openpi.py"):
            if fail:
                return subprocess.CompletedProcess(command, 1)
            roots = command[command.index("--dataset_roots") + 1 : command.index("--repo_id")]
            lengths = []
            for source in roots:
                metadata = prepare.read_jsonl(Path(source) / "meta/episodes.jsonl")
                lengths.extend(row["length"] // 6 for row in metadata)
            if wrong_lengths:
                lengths[-1], lengths[-2] = lengths[-2], lengths[-1]
            output = Path(command[command.index("--output_root") + 1])
            make_dataset(output, lengths, exported=True)
            save_json(output / "ambench_openpi_export_report.json", {"output_root": str(output)})
            return subprocess.CompletedProcess(command, 0)
        return real_run(command, **kwargs)

    monkeypatch.setattr(prepare.subprocess, "run", run)


def test_joint_export_accepts_verified_subset_and_preserves_layouts(raw_sessions, tmp_path, monkeypatch):
    raw, original, supplement = raw_sessions
    output = tmp_path / "export/am_bench/lemon_flight116"
    fake_export(monkeypatch)
    manifest = prepare.prepare_data(prepare.parse_args(["--raw-root", str(raw), "--output-root", str(output)]))
    assert manifest["total_episodes"] == 116
    assert manifest["total_frames"] == 250
    assert manifest["repo_id"] == "am_bench/lemon_flight116"
    mapping = manifest["episode_mapping"]
    assert [row["source_id"] for row in mapping[:80]] == ["original80"] * 80
    assert [row["output_episode_index"] for row in mapping[80:]] == list(range(80, 116))
    assert {row["trial_id"] for row in mapping[80:]} == set(range(40)) - {16, 17, 18, 19}
    assert len({row["group_id"] for row in mapping[80:]}) == 9
    assert all(sum(other["group_id"] == row["group_id"] for other in mapping[80:]) == 4 for row in mapping[80:])
    assert manifest["source_pools"][1]["cohort"]["whole_cohort_ready"] is False
    assert [row["trial_id"] for row in manifest["source_pools"][1]["excluded_trials"]] == [16, 17, 18, 19]
    assert (output / "joint_training_manifest.json").is_file()
    assert prepare.read_json(output / "ambench_openpi_export_report.json")["output_root"] == str(output)
    assert manifest["dataset_files"]["data/chunk-000/episode_000000.parquet"] == prepare.file_digest(
        output / "data/chunk-000/episode_000000.parquet"
    )
    assert manifest["export_content_sha256"] == prepare.json_digest(manifest["dataset_files"])
    assert (original / "energy_trials.jsonl").is_file() and (supplement / "diversity_audit.json").is_file()


def test_old80_only_explicit_canonical_path(raw_sessions, tmp_path, monkeypatch):
    _, original, _ = raw_sessions
    fake_export(monkeypatch)
    output = tmp_path / "old80"
    manifest = prepare.prepare_data(
        prepare.parse_args(
            ["--mode", "old80", "--original-session", str(original / "lerobot"), "--output-root", str(output)]
        )
    )
    assert manifest["total_episodes"] == 80
    assert manifest["total_frames"] == 160
    assert manifest["repo_id"] == "am_bench/lemon_flight80"
    assert len(manifest["source_pools"]) == 1


@pytest.mark.parametrize(
    "mutation",
    [
        "bad_candidates",
        "contacts_unverified",
        "incomplete_protocol",
        "pilot",
        "failed_saved",
        "audit_mismatch",
        "missing_video",
        "partial_quartet",
    ],
)
def test_supplement_rejects_unverified_or_mixed_records(raw_sessions, mutation):
    _, _, session = raw_sessions
    report_path = session / "diversity_audit.json"
    report = prepare.read_json(report_path)
    records = prepare.read_jsonl(session / "diversity_trials.jsonl")
    if mutation == "bad_candidates":
        report["audit"]["candidate_episode_indices"][-1] = 34
    elif mutation == "contacts_unverified":
        report["contacts_check_passed"] = False
    elif mutation == "incomplete_protocol":
        report["audit"]["completed_trials"] = 39
    elif mutation == "pilot":
        report["suite"] = "pilot"
    elif mutation == "failed_saved":
        records[16]["saved_episode_index"] = 0
    elif mutation == "audit_mismatch":
        records[0]["scene_signature"] = "different-scene"
    elif mutation == "missing_video":
        (session / records[0]["video_path"]).unlink()
    elif mutation == "partial_quartet":
        records[0]["condition"] = "forward_drift"
        report["audit"]["trials"][0]["condition"] = "forward_drift"
    save_json(report_path, report)
    save_jsonl(session / "diversity_trials.jsonl", records)
    with pytest.raises(ValueError):
        prepare.validate_supplement(session)


def test_discovery_refuses_ambiguity_and_never_selects_pilot(raw_sessions):
    raw, original, supplement = raw_sessions
    pilot = supplement.parents[2] / "pilot/LemonHarvestingFAHexaAbsPID/demo-pilot"
    shutil.copytree(supplement, pilot)
    report = prepare.read_json(pilot / "diversity_audit.json")
    report["suite"] = "pilot"
    save_json(pilot / "diversity_audit.json", report)
    sources = prepare.select_sources(prepare.parse_args(["--raw-root", str(raw)]))
    assert sources[0][1] == original and sources[1][1] == supplement
    duplicate = original.with_name("demo-second")
    shutil.copytree(original, duplicate)
    with pytest.raises(ValueError, match="found 2"):
        prepare.select_sources(prepare.parse_args(["--raw-root", str(raw)]))


def test_existing_destination_is_never_changed(raw_sessions, tmp_path):
    raw, _, _ = raw_sessions
    output = tmp_path / "already_exists"
    output.mkdir()
    (output / "keep.txt").write_text("user-data")
    with pytest.raises(ValueError, match="Nothing was overwritten"):
        prepare.prepare_data(prepare.parse_args(["--raw-root", str(raw), "--output-root", str(output)]))
    assert (output / "keep.txt").read_text() == "user-data"


@pytest.mark.parametrize("kind", ["source_short", "export_failed", "export_order"])
def test_invalid_export_does_not_publish_partial_dataset(raw_sessions, tmp_path, monkeypatch, kind):
    raw, original, _ = raw_sessions
    if kind == "source_short":
        shutil.rmtree(original / "lerobot")
        make_dataset(original / "lerobot", [5] + [12] * 79)
    fake_export(monkeypatch, fail=kind == "export_failed", wrong_lengths=kind == "export_order")
    output = tmp_path / "export"
    with pytest.raises(ValueError):
        prepare.prepare_data(prepare.parse_args(["--raw-root", str(raw), "--output-root", str(output)]))
    assert not output.exists()
    assert list(output.parent.glob(".export-preparing-*"))


def test_episode_metadata_must_match_actual_rows(tmp_path):
    dataset = tmp_path / "lerobot"
    make_dataset(dataset, [12, 18])
    save_jsonl(
        dataset / "meta/episodes.jsonl", [{"episode_index": 0, "length": 18}, {"episode_index": 1, "length": 12}]
    )
    with pytest.raises(ValueError, match="metadata lengths differ"):
        prepare.episode_lengths(dataset, 2)


def test_check_only_validates_but_does_not_export(raw_sessions, tmp_path, monkeypatch):
    raw, _, _ = raw_sessions
    fake_export(monkeypatch, fail=True)
    output = tmp_path / "export"
    manifest = prepare.prepare_data(
        prepare.parse_args(["--raw-root", str(raw), "--output-root", str(output), "--check-only"])
    )
    assert manifest["status"] == "sources_verified_export_not_run"
    assert not output.exists()


@pytest.mark.parametrize("index_name", [None, "task"])
def test_v3_task_index_and_sharded_episode_metadata(tmp_path, index_name):
    import pandas as pd

    dataset = tmp_path / "lerobot"
    make_dataset(dataset, [12, 18])
    (dataset / "meta/tasks.jsonl").unlink()
    tasks = pd.DataFrame({"task_index": [0]}, index=pd.Index([PROMPT], name=index_name))
    pq.write_table(pa.Table.from_pandas(tasks), dataset / "meta/tasks.parquet")
    episodes = prepare.read_jsonl(dataset / "meta/episodes.jsonl")
    (dataset / "meta/episodes.jsonl").unlink()
    folder = dataset / "meta/episodes/chunk-000"
    folder.mkdir(parents=True)
    for index, episode in enumerate(episodes):
        pq.write_table(pa.Table.from_pylist([episode]), folder / f"file-{index:03d}.parquet")
    assert prepare.task_prompts(dataset) == [PROMPT]
    assert prepare.episode_lengths(dataset, 2) == {0: 12, 1: 18}


@pytest.mark.parametrize("mismatch", ["prompt", "stiffness", "material_protocol", "friction"])
def test_cross_source_semantics_are_checked_before_export(raw_sessions, tmp_path, monkeypatch, mismatch):
    raw, _, supplement = raw_sessions
    dataset = supplement / "lerobot"
    if mismatch == "prompt":
        other_prompt = "pick the green lime"
        save_jsonl(dataset / "meta/tasks.jsonl", [{"task_index": 0, "task": other_prompt}])
        episodes = prepare.read_jsonl(dataset / "meta/episodes.jsonl")
        for row in episodes:
            row["tasks"] = [other_prompt]
        save_jsonl(dataset / "meta/episodes.jsonl", episodes)
    else:
        info = prepare.read_json(dataset / "meta/info.json")
        model = info["ambench"]["lemon_contact_model"]
        if mismatch == "stiffness":
            model["stiffness"] = 3000
        elif mismatch == "material_protocol":
            model["material_protocol"] = "different_material"
        else:
            model["resolved_materials"][0]["dynamic_friction"] = 0.8
        save_json(dataset / "meta/info.json", info)
    fake_export(monkeypatch, fail=True)
    output = tmp_path / "export"
    with pytest.raises(ValueError, match="different task prompts|different recorded lemon contact physics"):
        prepare.prepare_data(prepare.parse_args(["--raw-root", str(raw), "--output-root", str(output)]))
    assert not output.exists()


def test_material_paths_do_not_define_contact_physics(raw_sessions):
    _, original, _ = raw_sessions
    model = prepare.read_json(original / "lerobot/meta/info.json")["ambench"]["lemon_contact_model"]
    reference = prepare.contact_model_signature(model)
    model["resolved_materials"][0]["source_material"] = "/another/path"
    model["resolved_materials"][0]["colliders"] = ["/another/collider"]
    assert prepare.contact_model_signature(model) == reference
