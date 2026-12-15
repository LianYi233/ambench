# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Verify and export the original 80 plus 36 successful paired flight demonstrations.

Run on the recording workstation, in its existing LeRobot environment. The exporter
decodes the wrist videos; no Isaac application or GPU is started by this wrapper.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGET_HZ = 20
CONDITIONS = {"stable", "forward_drift", "lateral_drift", "precontact_disturbance"}
REPO_IDS = {"joint": "am_bench/lemon_flight116", "old80": "am_bench/lemon_flight80"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"Expected a JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    require(all(isinstance(record, dict) for record in records), f"Expected JSON objects: {path}")
    return records


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def json_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def resolve_session(path: Path) -> tuple[Path, Path]:
    path = path.expanduser().resolve()
    if (path / "lerobot/meta/info.json").is_file():
        return path, path / "lerobot"
    if path.name == "lerobot" and (path / "meta/info.json").is_file():
        return path.parent, path
    raise ValueError(f"Expected a recorder session or its lerobot directory: {path}")


def validate_success_records(session: Path, records: list[dict[str, Any]], expected: int) -> dict[int, dict[str, Any]]:
    """Require a one-to-one mapping from completed successes to saved demonstrations."""
    require(records and all(row.get("completed") is True for row in records), f"Incomplete trial log: {session}")
    ids = [row.get("trial_id") for row in records]
    require(all(type(value) is int for value in ids) and len(set(ids)) == len(ids), "Invalid or duplicate trial IDs.")
    successes = [row for row in records if row.get("success") is True]
    indices = [row.get("saved_episode_index") for row in successes]
    require(
        all(type(index) is int for index in indices) and sorted(indices) == list(range(expected)),
        f"Successful trials must map exactly to episodes 0..{expected - 1}: {session}",
    )
    require(
        all(row.get("saved_episode_index") is None for row in records if row.get("success") is not True),
        "A failed trial has a saved episode index; refusing to include it in behavior cloning.",
    )
    for row in successes:
        require(type(row.get("executed_steps")) is int and row["executed_steps"] > 0, "Missing executed control steps.")
        for name in ("elapsed_s", "energy_used_j"):
            value = row.get("battery", {}).get(name)
            require(
                isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0,
                f"Invalid battery {name} for trial {row['trial_id']}.",
            )
        index = row["saved_episode_index"]
        relative_video = row.get("video_path") or f"videos/scripted-ee_camera-env0-eps{index}.mp4"
        video = (session / relative_video).resolve()
        require(session in video.parents and video.is_file() and video.stat().st_size > 0, f"Missing preview: {video}")
    return {row["saved_episode_index"]: row for row in successes}


def validate_supplement(session: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Accept the verified successful subset, while preserving the failed quartet."""
    report = read_json(session / "diversity_audit.json")
    audit = report.get("audit", {})
    require(report.get("suite") == "main" and audit.get("suite") == "main", "Only the main cohort is a supplement.")
    require(
        report.get("process_exit_code") == 0 and report.get("finalized") is True, "Main collection was not finalized."
    )
    saved = report.get("saved_outputs", {})
    require(
        saved.get("passed") is True and saved.get("saved_episodes") == 36 and not saved.get("errors"),
        "Main saved-output verification did not confirm 36 successful demonstrations.",
    )
    require(
        report.get("flight_state_check_passed") is True and report.get("contacts_check_passed") is True,
        "Main flight-state/contact verification did not pass.",
    )
    require(
        audit.get("collection_complete") is True and audit.get("protocol_valid") is True and not audit.get("errors"),
        "The complete collection protocol must remain valid; partial-success acceptance does not bypass it.",
    )
    require(audit.get("diversity_evidence") == "observed", "Missing observed paired-condition diversity evidence.")
    for key in ("scheduled_trials", "recorded_trial_rows", "completed_trials"):
        require(audit.get(key) == 40, f"Expected all 40 main attempts to be completed: {key}.")
    require(audit.get("successful_trials") == 36, "Expected 36 successful main trials.")
    candidates = audit.get("candidate_episode_indices", [])
    require(
        all(type(value) is int for value in candidates) and sorted(candidates) == list(range(36)),
        "Audited candidate indices must be exactly 0..35.",
    )
    records = read_jsonl(session / "diversity_trials.jsonl")
    require(len(records) == 40, "Expected 40 raw main trial records.")
    successes = validate_success_records(session, records, 36)
    require(sorted(row["trial_id"] for row in records) == list(range(40)), "Main trial IDs must be exactly 0..39.")
    audited_trials = audit.get("trials", [])
    require(
        len(audited_trials) == 40 and sorted(row.get("trial_id", -1) for row in audited_trials) == list(range(40)),
        "The audit must cover every raw main trial exactly once.",
    )
    audited_by_id = {row["trial_id"]: row for row in audited_trials}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        checked = audited_by_id[row["trial_id"]]
        require(not checked.get("errors"), f"Trial {row['trial_id']} has protocol audit errors.")
        for key in (
            "group_id",
            "condition",
            "completed",
            "success",
            "saved_episode_index",
            "scene_signature",
            "waypoint_signature",
        ):
            require(row.get(key) == checked.get(key), f"Raw/audited trial mismatch: trial {row['trial_id']}, {key}.")
        if row.get("success") is True:
            criteria = row.get("success_criteria", {})
            require(
                row.get("task_success") is True
                and criteria.get("lemon_grasped_and_detached") is True
                and criteria.get("lemon_delivered_released") is True,
                f"Trial {row['trial_id']} lacks the complete successful task outcome.",
            )
        require(isinstance(row.get("group_id"), str) and row["group_id"], "Missing paired-layout group ID.")
        groups[row["group_id"]].append(row)
    require(len(groups) == 10, "Expected ten attempted layout groups.")
    checked_groups = audit.get("groups", [])
    require(
        len(checked_groups) == 10 and {row.get("group_id") for row in checked_groups} == set(groups),
        "Audit layout groups differ from raw trial groups.",
    )
    successful_groups = 0
    for checked in checked_groups:
        quartet = groups[checked["group_id"]]
        require(
            len(quartet) == 4 and {row.get("condition") for row in quartet} == CONDITIONS,
            "Incomplete condition quartet.",
        )
        for key in ("scene_signature", "waypoint_signature"):
            require(
                all(row.get(key) for row in quartet) and len({row[key] for row in quartet}) == 1, f"Unmatched {key}."
            )
        require(checked.get("geometry_matched") is True, "Paired layout geometry was not verified.")
        n_successes = sum(row.get("success") is True for row in quartet)
        require(
            n_successes in (0, 4), "Supplement must retain nine complete successful quartets, without splitting pairs."
        )
        require(checked.get("successful_quartet") is (n_successes == 4), "Successful-quartet audit mismatch.")
        successful_groups += n_successes == 4
    require(successful_groups == 9 and len(successes) == 36, "Expected nine complete successful condition quartets.")
    return report, records


def select_sources(args: argparse.Namespace) -> list[tuple[str, Path, Path]]:
    selected = []
    for role, explicit, directory, expected in (
        ("original80", args.original_session, "lemon_flight80", 80),
        ("supplement36", args.supplement_session, "lemon_flight_diverse", 36),
    ):
        if role == "supplement36" and args.mode == "old80":
            continue
        if explicit is not None:
            session, dataset = resolve_session(explicit)
        else:
            candidates = []
            rejected = []
            search_root = args.raw_root.expanduser().resolve() / directory
            for info_path in sorted(search_root.glob("**/lerobot/meta/info.json")):
                candidate = info_path.parents[2]
                try:
                    info = read_json(info_path)
                    if info.get("total_episodes") != expected:
                        continue
                    if role == "supplement36":
                        validate_supplement(candidate)
                    candidates.append(candidate)
                except (OSError, ValueError, TypeError, KeyError) as error:
                    rejected.append(f"{candidate}: {error}")
            require(
                len(candidates) == 1,
                f"Expected one {role} session under {search_root}; found {len(candidates)}. "
                f"Specify --{'original' if role == 'original80' else 'supplement'}-session explicitly. "
                f"Candidates: {[str(path) for path in candidates]}; rejected: {rejected}",
            )
            session, dataset = resolve_session(candidates[0])
        selected.append((role, session, dataset))
    require(len({item[2] for item in selected}) == len(selected), "Cannot include the same source twice.")
    return selected


def episode_lengths(dataset: Path, expected: int) -> dict[int, int]:
    import pyarrow.parquet as pq

    lengths: Counter[int] = Counter()
    for path in sorted((dataset / "data").rglob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(columns=["episode_index"], batch_size=65536):
            lengths.update(batch.column(0).to_pylist())
    require(sorted(lengths) == list(range(expected)), "Actual episode IDs must be contiguous and match metadata.")
    metadata_path = dataset / "meta/episodes.jsonl"
    metadata = read_jsonl(metadata_path) if metadata_path.is_file() else []
    if not metadata:
        for path in sorted((dataset / "meta/episodes").rglob("*.parquet")):
            metadata.extend(pq.read_table(path, columns=["episode_index", "length"]).to_pylist())
    require(len(metadata) == expected, f"Missing or incomplete episode metadata: {dataset}")
    require(
        sorted(row.get("episode_index", -1) for row in metadata) == list(range(expected))
        and all(row.get("length") == lengths[row["episode_index"]] for row in metadata),
        "Episode metadata lengths differ from recorded rows; source-to-output mapping would be unreliable.",
    )
    return dict(sorted(lengths.items()))


def task_prompts(dataset: Path) -> list[str]:
    """Read v2 task JSONL or v3 task Parquet, including a Pandas string index."""
    import pyarrow.parquet as pq

    path = dataset / "meta/tasks.jsonl"
    if path.is_file():
        values = [row.get("task") for row in read_jsonl(path)]
    else:
        path = dataset / "meta/tasks.parquet"
        require(path.is_file(), f"Missing task metadata: {dataset}")
        table = pq.read_table(path)
        if "task" in table.column_names:
            column = "task"
        else:
            pandas_metadata = json.loads((table.schema.metadata or {}).get(b"pandas", b"{}"))
            index_columns = pandas_metadata.get("index_columns", [])
            require(
                len(index_columns) == 1
                and isinstance(index_columns[0], str)
                and index_columns[0] in table.column_names,
                f"Task Parquet needs a task column or one recorded string index: {path}",
            )
            column = index_columns[0]
        values = table[column].to_pylist()
    require(
        values and all(isinstance(value, str) and value.strip() for value in values), "Empty or non-text task prompt."
    )
    prompts = sorted({value.strip() for value in values})
    episode_values = []
    path = dataset / "meta/episodes.jsonl"
    if path.is_file():
        episode_values = [row["tasks"] for row in read_jsonl(path) if "tasks" in row]
    else:
        for path in sorted((dataset / "meta/episodes").rglob("*.parquet")):
            if "tasks" in pq.ParquetFile(path).schema_arrow.names:
                episode_values.extend(pq.read_table(path, columns=["tasks"])["tasks"].to_pylist())
    if episode_values:
        require(
            all(
                isinstance(tasks, list) and tasks and all(isinstance(task, str) and task.strip() for task in tasks)
                for tasks in episode_values
            ),
            "Malformed task text in episode metadata.",
        )
        require(
            sorted({task.strip() for tasks in episode_values for task in tasks}) == prompts,
            "Task and episode metadata disagree about the recorded instruction.",
        )
    return prompts


def contact_model_signature(model: Any) -> dict[str, Any]:
    """Compare recorded physics parameters without treating USD paths as physics."""
    require(
        isinstance(model, dict) and isinstance(model.get("mode"), str) and model["mode"],
        "Missing recorded lemon contact model.",
    )
    for key in ("stiffness", "damping"):
        value = model.get(key)
        require(
            isinstance(value, (int, float)) and math.isfinite(value) and value >= 0, f"Invalid contact-model {key}."
        )
    result = {
        key: model[key]
        for key in ("mode", "stiffness", "damping", "material_override", "material_protocol")
        if key in model
    }
    if "resolved_materials" in model:
        materials = model["resolved_materials"]
        require(
            isinstance(materials, list) and all(isinstance(row, dict) for row in materials),
            "Invalid resolved contact materials.",
        )
        physical_keys = (
            "static_friction",
            "dynamic_friction",
            "restitution",
            "friction_combine_mode",
            "restitution_combine_mode",
            "stiffness",
            "damping",
        )
        result["resolved_materials"] = sorted(
            [{key: row[key] for key in physical_keys if key in row} for row in materials],
            key=lambda row: json.dumps(row, sort_keys=True),
        )
    return result


def child_environment() -> dict[str, str]:
    env = os.environ.copy()
    paths = [str(REPO_ROOT / "source/ambench"), str(REPO_ROOT / "source/ambench_learn")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def validate_numeric(dataset: Path, expected: int, checks: Path, label: str) -> dict[str, Any]:
    # Import only when inspecting a dataset; --help needs only the standard library.
    sys.path.insert(0, str(REPO_ROOT / "source/ambench"))
    sys.path.insert(0, str(REPO_ROOT / "scripts/data"))
    from audit_flight_state import audit_dataset

    audit = audit_dataset(dataset, require_contacts=True)
    write_json(checks / f"{label}_flight_state.json", audit)
    require(
        audit.get("ready") is True and audit.get("episodes_checked") == expected, f"Flight-state audit failed: {audit}"
    )
    log = checks / f"{label}_contacts.log"
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts/data/validate_gripper_contacts.py"),
        "--dataset_root",
        str(dataset),
        "--expected_episodes",
        str(expected),
    ]
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, env=child_environment(), stdout=stream, stderr=subprocess.STDOUT, check=False)
    require(result.returncode == 0, f"Contact audit failed; inspect {log}.")
    return audit


def inspect_source(role: str, session: Path, dataset: Path, checks: Path) -> dict[str, Any]:
    expected = 80 if role == "original80" else 36
    info = read_json(dataset / "meta/info.json")
    require(info.get("total_episodes") == expected, f"{role} must contain exactly {expected} saved successes.")
    fps = info.get("fps")
    require(
        isinstance(fps, (int, float)) and math.isfinite(fps) and fps >= TARGET_HZ and fps % TARGET_HZ == 0,
        "FPS must be an integer multiple of 20 Hz.",
    )
    metadata = info.get("ambench", info.get("am_isaac", {}))
    require(
        metadata.get("action_semantics", "ee_absolute") == "ee_absolute", "Only the original 8D EE action is supported."
    )
    prompts = task_prompts(dataset)
    contact_signature = contact_model_signature(metadata.get("lemon_contact_model"))
    if role == "supplement36":
        report, records = validate_supplement(session)
        cohort = {
            "scheduled_trials": 40,
            "completed_trials": 40,
            "successful_trials": 36,
            "failed_trials": 4,
            "successful_layout_groups": 9,
            "attempted_layout_groups": 10,
            "whole_cohort_ready": report.get("ready_for_next_stage"),
            "selected_successes_verified": True,
            "acceptance": "Completed protocol-valid main cohort; only the 36 verified successes enter BC.",
            "audit_session_root": report.get("session_root"),
            "condition_summary": report["audit"].get("condition_summary", {}),
        }
        write_json(checks / f"{role}_original_diversity_audit.json", report)
    else:
        records = read_jsonl(session / "energy_trials.jsonl")
        summary = read_json(session / "energy_summary.json")
        require(
            summary.get("successful_trials") == 80 and summary.get("incomplete_trials") == 0,
            "Original energy summary does not confirm 80 completed successes.",
        )
        failed = sum(row.get("success") is not True for row in records)
        require(
            summary.get("completed_trials") == len(records) and summary.get("failed_trials") == failed,
            "Original energy trial counts are inconsistent.",
        )
        cohort = {"completed_trials": len(records), "successful_trials": 80, "failed_trials": failed}
    accepted = validate_success_records(session, records, expected)
    audit = validate_numeric(dataset, expected, checks, role)
    from ambench.gripper_contacts import CONTACT_FEATURE_NAMES

    lengths = episode_lengths(dataset, expected)
    stride = int(fps / TARGET_HZ)
    require(
        all(length >= stride for length in lengths.values()), "A source episode would disappear during 20 Hz export."
    )
    source_files = {
        str(path.relative_to(session)): file_digest(path)
        for path in sorted((dataset / "meta").rglob("*"))
        if path.is_file()
    }
    for name in (
        "energy_summary.json",
        "energy_trials.jsonl",
        "diversity_audit.json",
        "diversity_trials.jsonl",
        "diversity_plan.json",
    ):
        if (session / name).is_file():
            source_files[name] = file_digest(session / name)
    mapping = []
    for index, row in sorted(accepted.items()):
        entry = {
            "source_id": role,
            "source_episode_index": index,
            "trial_id": row["trial_id"],
            "group_id": f"{role}:{row['group_id']}" if role == "supplement36" else f"{role}:episode-{index:03d}",
            "group_kind": "paired_layout" if role == "supplement36" else "episode_proxy_unknown_layout",
            "condition": row.get("condition", "original_scripted"),
            "raw_frames": lengths[index],
            "logical_frames": lengths[index] // stride,
            "battery": row["battery"],
        }
        for key in ("layout_id", "pair_seed", "trajectory_seed", "scene_signature", "waypoint_signature"):
            if key in row:
                entry[key] = row[key]
        mapping.append(entry)
    return {
        "source_id": role,
        "session_root": str(session),
        "dataset_root": str(dataset),
        "episodes": expected,
        "raw_fps": fps,
        "stride": stride,
        "raw_frames": sum(lengths.values()),
        "logical_frames": sum(entry["logical_frames"] for entry in mapping),
        "action_semantics": "ee_absolute",
        "contact_features": sorted(
            "observation." + key for key in CONTACT_FEATURE_NAMES if "observation." + key in info["features"]
        ),
        "lemon_contact_model": metadata.get("lemon_contact_model"),
        "task_prompts": prompts,
        "task_prompt_signature": json_digest(prompts),
        "contact_model_signature": contact_signature,
        "cohort": cohort,
        "accepted_trial_ids": [row["trial_id"] for row in accepted.values()],
        "excluded_trials": [
            {
                key: row.get(key)
                for key in ("trial_id", "group_id", "condition", "success", "termination_reason", "battery")
            }
            for row in records
            if row.get("success") is not True
        ],
        "source_files": source_files,
        "flight_state_audit": audit,
        "episode_mapping": mapping,
    }


def prepare_data(args: argparse.Namespace) -> dict[str, Any]:
    sources = select_sources(args)
    repo_id = REPO_IDS[args.mode]
    output = (args.output_root or REPO_ROOT / "datasets/openpi" / repo_id).expanduser().resolve()
    require(
        not output.exists(), f"Output already exists; choose a new --output-root. Nothing was overwritten: {output}"
    )
    for _, session, _ in sources:
        require(
            output != session and output not in session.parents and session not in output.parents,
            "Output must be separate from every recorder session.",
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{output.name}-preparing-", dir=output.parent))
    checks = work / "preparation_checks"
    checks.mkdir()
    try:
        print(f"PREPARATION_LOG_ROOT={checks}", flush=True)
        pools = []
        for role, session, dataset in sources:
            print(f"Checking {role}: {session}", flush=True)
            pools.append(inspect_source(role, session, dataset, checks))
        require(
            all(pool["contact_features"] == pools[0]["contact_features"] for pool in pools),
            "Cannot merge inconsistent contact schemas.",
        )
        require(
            all(pool["task_prompts"] == pools[0]["task_prompts"] for pool in pools),
            "Cannot merge sources with different task prompts.",
        )
        common_contact_fields = set.intersection(*(set(pool["contact_model_signature"]) for pool in pools))
        require(
            all(
                all(
                    pool["contact_model_signature"][key] == pools[0]["contact_model_signature"][key]
                    for key in common_contact_fields
                )
                for pool in pools
            ),
            "Cannot merge sources with different recorded lemon contact physics.",
        )
        mapping = []
        for pool in pools:
            for entry in pool.pop("episode_mapping"):
                mapping.append({"output_episode_index": len(mapping), **entry})
        manifest = {
            "schema_version": 1,
            "mode": args.mode,
            "repo_id": repo_id,
            "target_hz": TARGET_HZ,
            "total_episodes": len(mapping),
            "total_frames": sum(entry["logical_frames"] for entry in mapping),
            "source_match_signature": json_digest(
                {"sources": [pool["source_files"] for pool in pools], "mapping": mapping}
            ),
            "source_pools": pools,
            "source_compatibility": {
                "task_prompts": pools[0]["task_prompts"],
                "contact_fields_compared": sorted(common_contact_fields),
                "contact_fields_not_recorded_by_all_sources": sorted(
                    set.union(*(set(pool["contact_model_signature"]) for pool in pools)) - common_contact_fields
                ),
            },
            "episode_mapping": mapping,
            "split_policy": {
                "role": "training",
                "policy": (
                    "All selected successful episodes train both matched baselines; no automatic train/validation"
                    " split."
                ),
                "evaluation": (
                    "Use independent new layout/scene seeds; keep paired conditions from one layout together."
                ),
                "original80_grouping": "Episode proxies only: original layout independence is unknown.",
            },
            "action_semantics": (
                "8D ee_absolute; flight telemetry conditions observations, not an added UAV action head."
            ),
            "battery_scope": (
                "Simulation energy proxy retained in provenance; not an additional policy input or action."
            ),
        }
        if args.check_only:
            manifest["status"] = "sources_verified_export_not_run"
            write_json(work / "source_preflight.json", manifest)
            print(f"SOURCE_PREFLIGHT={work / 'source_preflight.json'}", flush=True)
            return manifest
        staging = work / "dataset"
        command = [
            sys.executable,
            str(REPO_ROOT / "scripts/data/export_lerobot_to_openpi.py"),
            "--dataset_roots",
            *[str(dataset) for _, _, dataset in sources],
            "--repo_id",
            repo_id,
            "--output_root",
            str(staging),
            "--target_hz",
            str(TARGET_HZ),
            "--include_flight_state",
            "--omit_base_image",
        ]
        write_json(checks / "export_command.json", {"argv": command, "final_output_root": str(output)})
        print(f"Verified {len(mapping)} successful episodes; exporting at {TARGET_HZ} Hz to {output}", flush=True)
        with (checks / "export.log").open("w", encoding="utf-8") as stream:
            result = subprocess.run(
                command, env=child_environment(), stdout=stream, stderr=subprocess.STDOUT, check=False
            )
        require(result.returncode == 0, f"Export failed; inspect {checks / 'export.log'}.")
        info = read_json(staging / "meta/info.json")
        require(
            info.get("fps") == TARGET_HZ
            and info.get("total_episodes") == manifest["total_episodes"]
            and info.get("total_frames") == manifest["total_frames"],
            "Exported counts/FPS differ from the verified source mapping.",
        )
        lengths = episode_lengths(staging, len(mapping))
        require(
            all(lengths[row["output_episode_index"]] == row["logical_frames"] for row in mapping),
            "Export changed source episode order or lengths.",
        )
        require(task_prompts(staging) == pools[0]["task_prompts"], "Export did not preserve the verified task prompt.")
        validate_numeric(staging, len(mapping), checks, "exported")
        export_report_path = staging / "ambench_openpi_export_report.json"
        export_report = read_json(export_report_path)
        export_report["output_root"] = str(output)
        write_json(export_report_path, export_report)
        shutil.move(str(checks), str(staging / "preparation_checks"))
        manifest["dataset_files"] = {
            str(path.relative_to(staging)): file_digest(path)
            for directory in ("data", "meta")
            for path in sorted((staging / directory).rglob("*"))
            if path.is_file()
        }
        manifest["export_content_sha256"] = json_digest(manifest["dataset_files"])
        manifest["content_verification"] = (
            "Data/meta contents hashed after full preparation audit; recheck hashes after transfer if integrity is in"
            " doubt."
        )
        manifest["status"] = "ready"
        write_json(staging / "joint_training_manifest.json", manifest)
        require(not output.exists(), f"Output appeared during export; refusing to overwrite {output}.")
        staging.rename(output)
        work.rmdir()
        print(
            f"EXPORTED_DATASET_ROOT={output}\nJOINT_TRAINING_MANIFEST={output / 'joint_training_manifest.json'}\nREPO_ID={repo_id}",
            flush=True,
        )
        return manifest
    except Exception:
        print(f"Preparation did not publish a dataset. Diagnostic files remain at {work}", file=sys.stderr, flush=True)
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(REPO_IDS), default="joint")
    parser.add_argument("--original-session", type=Path)
    parser.add_argument("--supplement-session", type=Path)
    parser.add_argument("--raw-root", type=Path, default=REPO_ROOT / "datasets/raw")
    parser.add_argument(
        "--output-root", type=Path, help="Full dataset destination; existing directories are never overwritten."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate sources and save a preflight report without decoding/exporting videos.",
    )
    args = parser.parse_args(argv)
    if args.mode == "old80" and args.supplement_session is not None:
        parser.error("--supplement-session is incompatible with --mode old80.")
    return args


def main() -> None:
    try:
        prepare_data(parse_args())
    except (OSError, ValueError, TypeError, KeyError, ImportError) as error:
        raise SystemExit(f"[STOP] {error}") from error


if __name__ == "__main__":
    main()
