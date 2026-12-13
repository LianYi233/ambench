# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Validate saved episodes and replay their decisions from the robot observations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

import numpy as np
from cbag2d_analyze import write_csv
from cbag3_plan import check_plan, get_case
from cbag3_run import execute, measurements
from plan import DT, digest, require, write_json

FIELDS = (
    "id",
    "pair",
    "regime",
    "method",
    "seed",
    "x_mm",
    "z_mm",
    "start_bias_mm",
    "status",
    "reason",
    "physical_retention_label",
    "elapsed_s",
    "last_attempt",
    "n_reclosures",
    "probe_count",
    "probe_complete",
    "probe_separation_over_20mm",
    "commanded_base_dx_mm",
    "measured_base_dx_mm",
    "max_base_error_mm",
    "reapproach_max_error_mm",
    "max_base_angle_error_deg",
    "motor_upper_sat_steps",
    "pull_motor_peak_fraction",
    "branch_contact_step_count",
    "final_fruit_pullback_mm",
    "final_anchor_separation_m",
)
COMPARISONS = (
    ("preset_forward", "direct"),
    ("always_forward", "direct"),
    ("cbag_2d", "always_forward"),
    ("loop", "cbag_2d"),
    ("probe", "loop"),
    ("probe", "blind_probe"),
    ("blind_probe", "loop"),
    ("team_forward", "always_forward"),
    ("team_loop", "loop"),
    ("team_probe", "probe"),
    ("team_probe", "always_move_probe"),
    ("team_probe", "team_loop"),
    ("team_probe", "sign_rule"),
    ("team_probe", "preset_forward"),
    ("team_probe", "always_forward"),
    ("team_probe", "cbag_2d"),
)


def verify(root: Path, plan: dict, sha: str, cid: str, videos: bool = True) -> dict:
    """Only resume intact episodes from this exact plan."""
    case = get_case(plan, cid)
    folder = root / "trials" / cid
    require(not (folder / "failure.txt").exists(), f"Inspect failure for {cid}")
    row = json.loads((folder / "summary.json").read_text())
    require(
        row["plan_sha256"] == sha and row["protocol"] == plan["protocol"] and row["stage"] == plan["stage"],
        "Wrong plan",
    )
    require(
        not row["sim_fixed_base"] and all(row[k] == v for k, v in case.items() if k not in ("q0", "segments")),
        "Scene mismatch",
    )
    require(
        row["trace_sha256"] == digest(folder / "trajectory.csv")
        and row["geometry_sha256"] == digest(folder / "geometry.json"),
        f"Corrupted trajectory or geometry for {cid}",
    )
    require(row["status"] in ("VALID", "INVALID_INIT", "COLLISION_ABORT", "UNREACHABLE", "ABSTAIN"), "Unknown status")
    require((row["status"] == "VALID") == isinstance(row["physical_retention_label"], bool), "Outcome mismatch")
    require(set(row["video_files"]) == set(plan["camera_names"]), "Missing camera")
    if videos:
        for name, rel in row["video_files"].items():
            file = root / rel
            require(
                file.resolve().is_relative_to((root / "videos").resolve())
                and file.name == f"{cid}_{name}.mp4"
                and file.is_file()
                and file.stat().st_size > 0,
                f"Missing video {cid} {name}",
            )
    return row


def same(left: object, right: object) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same(value, right[k]) for k, value in left.items())
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, float) and isinstance(right, float):
        return bool(np.isclose(left, right, rtol=1e-7, atol=1e-8))
    return left == right


def audit(case: dict, plan: dict, summary: dict, path: Path) -> str:
    """Replay phases, actions and retention using exactly the logged pre-action inputs."""
    with path.open(newline="") as handle:
        trace = [
            {k: v if k == "phase" else None if v == "" else float(v) for k, v in r.items()}
            for r in csv.DictReader(handle)
        ]
    require(bool(trace), "Empty trial")
    frames = 1

    def step(tick: int, phase: str, q: np.ndarray, grip: float, attempt: int, dz: int, base: np.ndarray) -> dict:
        require(tick <= len(trace), "Truncated trajectory")
        r = trace[tick - 1]
        require(
            phase == r["phase"]
            and attempt == r["attempt"]
            and grip == r["gripper_cmd"]
            and abs(r["t_s"] - tick * DT) < 1e-7,
            "Phase, time or command mismatch",
        )
        for name, values in (("q_ref", q), ("base_ref", base)):
            require(max(abs(r[f"{name}_{i}"] - v) for i, v in enumerate(values)) < 1e-6, "Motion mismatch")
        return r.copy()

    def record(tick: int, row: dict, stopped: bool) -> None:
        nonlocal frames
        frames += int(tick % 4 == 0 or stopped)
        require(all(row[k] == trace[tick - 1][k] for k in ("retry_dx_mm", "retry_dz_mm")), "Wrong offset")

    logged, outcome = execute(
        case, plan, summary["valid_reset"], np.asarray(summary["soft_limits"]), 30.0, step, record
    )
    require(len(logged) == len(trace) and frames == summary["frames_per_camera"], "Timing or rendering mismatch")
    replay = measurements(logged, outcome, case["fruit_root_m"][0])
    for k in replay:
        require(same(replay[k], summary[k]), f"{case['id']} replay mismatch: {k}")
    # A deliberately biased first approach has a different path_key.
    stop = round(sum(s["duration_s"] for s in case["segments"][:-2]) / DT)
    if len(trace) < stop:
        return ""
    return hashlib.sha256(b"".join(path.read_bytes().splitlines(keepends=True)[: stop + 1])).hexdigest()


def aggregate(rows: list[dict]) -> dict:
    usable = [r for r in rows if r["status"] != "INVALID_INIT"]
    n = len(usable)
    success = sum(r["physical_retention_label"] is True for r in usable)
    return dict(
        planned=len(rows),
        initialized=n,
        retained=success,
        retained_per_initialized=success / n if n else None,
        by_status=dict(Counter(r["status"] for r in rows)),
        probed=sum(r["probe_count"] for r in usable),
        reclosed_twice=sum(r["n_reclosures"] == 2 for r in usable),
        base_commanded=sum(abs(r["commanded_base_dx_mm"]) > 1 for r in usable),
        probe_early_separation=sum(r["probe_separation_over_20mm"] for r in usable),
        touched_branch=sum(r["branch_contact_step_count"] > 0 for r in usable),
        saturated=sum(r["motor_upper_sat_steps"] > 0 for r in usable),
        mean_time_s=fmean(r["elapsed_s"] for r in usable) if n else None,
    )


def compare(rows: list[dict]) -> list[dict]:
    """Non-completion counts against a method. Exclude invalid starts and unequal initial histories."""
    pairs = defaultdict(dict)
    for r in rows:
        require(r["method"] not in pairs[r["pair"]], "Repeated method")
        pairs[r["pair"]][r["method"]] = r
    records = []
    for method, control in COMPARISONS:
        comparisons = [(p[method], p[control]) for p in pairs.values() if method in p and control in p]
        if not comparisons:
            continue
        wins = losses = both = neither = invalid = mismatch = 0
        for a, b in comparisons:
            if "INVALID_INIT" in (a["status"], b["status"]):
                invalid += 1
                continue
            if a["path_key"] == b["path_key"] and (not a["prefix_sha256"] or a["prefix_sha256"] != b["prefix_sha256"]):
                mismatch += 1
                continue
            x, y = (r["physical_retention_label"] is True for r in (a, b))
            wins += int(x and not y)
            losses += int(y and not x)
            both += int(x and y)
            neither += int(not x and not y)
        records.append(
            dict(
                method=method,
                control=control,
                paired=wins + losses + both + neither,
                wins=wins,
                losses=losses,
                both=both,
                neither=neither,
                net=wins - losses,
                invalid_init=invalid,
                unmatched_prefix=mismatch,
            )
        )
    return records


def analyze(path: Path, plan: dict, sha: str, videos: bool) -> None:
    out = path.parent
    rows = [verify(out, plan, sha, t["id"], videos) for t in plan["trials"]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [
            pool.submit(
                audit,
                get_case(plan, r["id"]),
                {
                    "model": plan["model"],
                    "stage": plan["stage"],
                    "settle_guard": plan["settle_guard"],
                    "collision_guard": plan["collision_guard"],
                },
                r,
                out / "trials" / r["id"] / "trajectory.csv",
            )
            for r in rows
        ]
        for r, job in zip(rows, jobs, strict=True):
            r["prefix_sha256"] = job.result()
    actions = []
    for r in rows:
        for e in r["events"]:
            actions.append(
                dict(
                    id=r["id"],
                    method=r["method"],
                    step=e["step"],
                    attempt=e["attempt"],
                    **e["obs"],
                    **e["decision"],
                    probe_response=(e["probe"] or {}).get("state"),
                    load_travel_mm=(e["probe"] or {}).get("travel_mm"),
                    base_dx_mm=e.get("allocation", {}).get("base_dx_mm"),
                    allocation=e.get("allocation", {}).get("reason"),
                    unreachable=e.get("unreachable"),
                )
            )
    require(digest(path) == sha, "Plan changed")
    write_csv(out / "trial_summary.csv", [{k: r[k] for k in (*FIELDS, "prefix_sha256")} for r in rows])
    if actions:
        write_csv(out / "decisions.csv", actions)
    report = dict(
        protocol=plan["protocol"],
        stage=plan["stage"],
        plan_sha256=sha,
        video_files_checked=videos,
        by_method={m: aggregate([r for r in rows if r["method"] == m]) for m in sorted({r["method"] for r in rows})},
        pairs=compare(rows) if plan["stage"] != "smoke" else [],
    )
    if report["pairs"]:
        write_csv(out / "paired_summary.csv", report["pairs"])
    if plan["stage"] == "smoke":
        report["checks"] = {
            "all_initialized": all(r["status"] != "INVALID_INIT" for r in rows),
            "direct_pull": any(r["method"] == "direct" and r["status"] == "VALID" for r in rows),
            "probe": any(
                r["method"] == "test_tug"
                and r["probe_complete"]
                and any(((e["probe"] or {}).get("travel_mm") or 0) >= 1.5 for e in r["events"])
                for r in rows
            ),
            "regrasp": any(r["method"] == "test_cycle" and r["n_reclosures"] == 2 for r in rows),
            "arm_limit": any(r["method"] == "always_forward" and r["status"] == "UNREACHABLE" for r in rows),
            "team_motion": any(
                r["method"] == "team_forward"
                and r["n_reclosures"]
                and r["commanded_base_dx_mm"] > 45
                and r["measured_base_dx_mm"] > 25
                for r in rows
            ),
        }
    write_json(out / "summary.json", report)
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--case")
    parser.add_argument("--offline", action="store_true", help="Reanalyze an archived run without the videos")
    args = parser.parse_args()
    sha = digest(args.plan)
    plan = check_plan(args.plan)
    if args.case:
        verify(args.plan.parent, plan, sha, args.case, not args.offline)
        print("[VERIFIED]", args.case)
    else:
        analyze(args.plan, plan, sha, not args.offline)


if __name__ == "__main__":
    main()
