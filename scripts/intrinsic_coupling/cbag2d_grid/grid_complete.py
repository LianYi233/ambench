# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Verify the original boundary scan and run just the missing direct pulls.

The plotting tools also import the design on CPU-only machines. Keep planner,
physics and Isaac imports local to the operations that need them.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import product
from pathlib import Path

X = (-45, -40, -35, -20, 0, 5, 10)
Z = (-25, -20, -15, 0, 15, 20, 25)
OLD = (
    *product((-45, -40, -35), (-15, 0, 15)),
    *product((-40, -20, 0), (-25, -20, 20, 25)),
    *product((5, 10), (-15, 0, 15)),
    (-20, 0),
)
NEW = tuple(sorted(set(product(X, Z)).difference(OLD)))
STAGE = "boundary"
OUT = "boundary_fill84"
SEEDS = (7801, 7806)
# The original distributed runner did not store a parent plan digest.
ZIP_RUNNER_SHA256 = "e47f1d3536597c6ced79525ed9561f42664a045a70e783748f3f0b544d2ca50c"


def original_plan(root: Path) -> dict:
    """Use the archived 112-case plan as the source of model and physics identity."""
    import cbag2d_plan as planner
    from plan import require

    path = root / STAGE / "plan.json"
    require(path.is_file(), f"Original boundary plan required: {path}")
    require(tuple(planner.BOUNDARY) == OLD and len(NEW) == 21, "Unexpected v1 grid")
    require(tuple(planner.LEVELS) == ("near", "far") and planner.SEEDS[STAGE] == SEEDS, "Layout mismatch")
    original = planner.check_plan(path)
    require(original["stage"] == STAGE and len(original["cases"]) == 112, "Wrong original boundary plan")
    require(original["methods"] == ["open_loop"] and original["max_retries"] == 0, "Expected direct pulls")
    return original


@contextmanager
def select_missing() -> Iterator[None]:
    """Restrict the original planner to the complement for the duration of this operation."""
    import cbag2d_plan as planner
    from plan import require

    require(tuple(planner.BOUNDARY) == OLD, "Unexpected boundary grid")
    original = planner.BOUNDARY
    planner.BOUNDARY = NEW
    try:
        require(len(set(planner.conditions(STAGE))) == 84, "Expected 84 distinct missing conditions")
        yield
    finally:
        planner.BOUNDARY = original


def verify_plan(path: Path, original: dict) -> dict:
    """Validate both new and legacy fills against the same scanned positions and frozen fit."""
    import cbag2d_plan as planner
    from plan import digest, require

    require(path.name == "plan.json" and path.parent.name == OUT, "Use the separate fill directory")
    manifest = planner.check_plan(path)
    require(manifest["stage"] == STAGE and len(manifest["cases"]) == 84, "Unexpected fill plan")
    for field in ("methods", "max_retries", "v1_dependencies_sha256", "source_sha256", "urdf_sha256", "model_sha256"):
        require(manifest[field] == original[field], f"Fill differs from original: {field}")
    require(manifest["fill_cells_mm"] == [list(pair) for pair in NEW], "Fill grid changed")
    if manifest["fill_runner_sha256"] != ZIP_RUNNER_SHA256:
        require(manifest["fill_runner_sha256"] == digest(__file__), "Runner changed. Preserve this output root.")
        parent_hash = digest(path.parent.parent / STAGE / "plan.json")
        require(manifest["original_plan_sha256"] == parent_hash, "Original boundary plan changed")
    return manifest


def plan_cases(path: Path, original: dict) -> None:
    """Build new paths once or reuse a verified plan without touching previous results."""
    import cbag2d_plan as planner
    from cbag2d_analyze import write_csv
    from plan import digest, require, write_json

    if not path.exists():
        require(not (path.parent / "trials").exists(), "Do not mix trials from different plans")
        plan = planner.build(STAGE, original["model"], workers=4)
        plan["original_plan_sha256"] = digest(path.parent.parent / STAGE / "plan.json")
        plan["fill_runner_sha256"] = digest(__file__)
        plan["fill_cells_mm"] = [list(pair) for pair in NEW]
        write_json(path, plan)
    manifest = verify_plan(path, original)
    fields = (
        "id",
        "level",
        "seed",
        "depth_error_mm",
        "height_from_bbox_center_mm",
        "method",
        "planned_max_joint_speed_rad_s",
    )
    records = [{field: case[field] for field in fields} for case in manifest["cases"]]
    write_csv(path.parent / "planned_cases.csv", records)
    print(f"[PLAN] 21 missing cells, 84 direct pulls, 0 retries. {path}")


def diagnostic(row: dict, trace: list[dict]) -> dict:
    """Median summed vertical contact force over the last 0.15 s of the first closure."""
    from branch_xz_features import CLOSE_STEPS, TAIL_STEPS
    from plan import require

    metrics = {"id": row["id"], "double_fz_N": None, "fall_m": None}
    if row["status"] != "VALID":
        return metrics
    close = [t for t in trace if t["phase"] == "close" and int(t["attempt"]) == 0]
    require(len(close) == CLOSE_STEPS, "Incomplete first closure")
    forces = [float(t["net_contact_2"]) + float(t["net_contact_5"]) for t in close[-TAIL_STEPS:]]
    fall = float(row["fruit_root_m"][2]) - float(trace[-1]["fruit_pos_2"])
    require(all(math.isfinite(v) for v in [*forces, fall]), "Invalid force or height")
    metrics.update(double_fz_N=statistics.median(forces), fall_m=fall)
    return metrics


def baseline(root: Path) -> None:
    """Rebuild the original two CSVs from measured traces, including video-free archives."""
    from cbag2d_analyze import trial_record, write_csv
    from plan import digest, require

    original = original_plan(root)
    path = root / STAGE / "plan.json"
    plan_hash = digest(path)
    records, metrics = [], []
    for case in original["cases"]:
        folder = path.parent / "trials" / case["id"]
        require(not (folder / "failure.txt").exists(), f"Inspect {folder}/failure.txt")
        row = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        trace = _read_trace(folder)
        _check_archived_trial(original, plan_hash, case, row, trace)
        records.append(trial_record(row))
        metrics.append(diagnostic(row, trace))

    require(plan_hash == digest(path), "Original plan changed during replay")
    out = root / OUT / "baseline"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "trial_summary.csv", records)
    write_csv(out / "force_direction.csv", sorted(metrics, key=lambda metric: metric["id"]))
    print(f"[BASELINE] Audited {len(records)} original direct pulls. {out}")


def analyze(path: Path, manifest: dict) -> None:
    """Keep the simulator's full output checks, including all cameras, for new trials."""
    from cbag2d_analyze import audit_trace, report, write_csv
    from cbag2d_plan import verify_case

    rows, extra = [], []
    for case in manifest["cases"]:
        row = verify_case(path, case["id"], manifest)
        trace = _read_trace(path.parent / "trials" / row["id"])
        audit_trace(manifest, row, trace)
        rows.append(row)
        extra.append(diagnostic(row, trace))
    summary = report(path, manifest, rows)
    write_csv(path.parent / "force_direction.csv", extra)
    print("[AUDIT]", json.dumps(summary["overall"], ensure_ascii=False))


def episode() -> None:
    """Delegate Isaac Lab initialization, contact configuration and rendering to the archived runtime."""
    import branch_xz_run as runtime

    try:
        import cbag2d_run

        path = runtime.args.plan
        original = original_plan(path.parent.parent)
        with select_missing():
            verify_plan(path, original)
            cbag2d_run.main(runtime)
    finally:
        runtime.app.close()


def _read_trace(folder: Path) -> list[dict]:
    with (folder / "trajectory.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _check_archived_trial(original: dict, plan_hash: str, case: dict, row: dict, trace: list[dict]) -> None:
    """Validate the recorded direct pull independently of archived video availability."""
    from branch_xz_plan import STATUSES, outcome_tag
    from cbag2d_analyze import audit_trace
    from plan import DT, require

    cid = case["id"]
    require(row["plan_sha256"] == plan_hash, f"Wrong plan digest: {cid}")
    require(row["protocol"] == original["protocol"] and row["stage"] == STAGE, f"Wrong protocol: {cid}")
    for key, value in case.items():
        if key not in ("segments", "q0"):
            require(row[key] == value, f"Wrong {key}: {cid}")
    require(row["retry_executed"] is False and row["sim_fixed_base"] is False, f"Expected floating direct pull: {cid}")
    status, held = row["status"], row["retained_grasp"]
    require(status in STATUSES and row["collision_abort"] == (status == "COLLISION_ABORT"), f"Bad status: {cid}")
    if status == "VALID":
        require(isinstance(held, bool) and row["physical_retention_label"] is held, f"Invalid retention label: {cid}")
        require(
            row["closure_complete"] and row["final_closure_complete"] and row["pull_complete"], f"Incomplete: {cid}"
        )
    else:
        require(held is (False if status == "COLLISION_ABORT" else None), f"Wrong truncated label: {cid}")
    require(row["video_tag"] == outcome_tag(status, held), f"Wrong outcome tag: {cid}")

    phases = [s["phase"] for s in case["segments"] for _ in range(round(s["duration_s"] / DT))]
    require(0 < len(trace) <= len(phases) and (status != "VALID" or len(trace) == len(phases)), f"Bad duration: {cid}")
    require(abs(row["elapsed_s"] - len(trace) * DT) < 1e-6, f"Bad elapsed time: {cid}")
    for index, t in enumerate(trace):
        require(t["phase"] == phases[index] and abs(float(t["t_s"]) - (index + 1) * DT) < 1e-6, f"Bad clock: {cid}")
        require(all(float(t[k]) == 0 for k in ("attempt", "retry_dx_mm", "retry_dz_mm")), f"Unexpected retry: {cid}")
    pullback = 1000 * (case["fruit_root_m"][0] - float(trace[-1]["fruit_pos_0"]))
    require(abs(pullback - row["final_fruit_pullback_mm"]) < 1e-6, f"Wrong pullback: {cid}")
    separation = float(trace[-1]["anchor_separation_m"])
    require(abs(separation - row["final_anchor_separation_m"]) < 1e-9, f"Wrong separation: {cid}")
    audit_trace(original, _velocity_replay(row, trace), trace)


def _velocity_replay(row: dict, trace: list[dict]) -> dict:
    """Allow cross-BLAS rounding only in the two auxiliary base-speed norms.

    All decision inputs and outcome labels still pass unchanged through audit_trace.
    The original record is never modified.
    """
    from branch_xz_features import CLOSE_STEPS, force_features

    close = [t for t in trace if t["phase"] == "close"]
    if len(close) != CLOSE_STEPS:
        return row
    actual = force_features(close)
    replay = row.copy()
    for field in ("observable_closure_features", "final_closure_features"):
        if row[field] is None:
            continue
        replay[field] = row[field].copy()
        for metric in ("closure_base_linear_speed_peak_mps", "closure_base_angular_speed_peak_radps"):
            value = actual[metric]
            if abs(value - row[field][metric]) <= 4 * math.ulp(value):
                replay[field][metric] = value
    return replay


def main() -> None:
    if sys.argv[1:2] == ["episode"]:
        del sys.argv[1]
        episode()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("baseline", "plan", "verify", "analyze"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--case")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "baseline":
        baseline(root)
        return
    if args.action == "verify" and not args.case:
        parser.error("verify requires --case")
    original = original_plan(root)
    path = root / OUT / "plan.json"
    with select_missing():
        if args.action == "plan":
            plan_cases(path, original)
        elif args.action == "verify":
            from cbag2d_plan import verify_case

            row = verify_case(path, args.case, verify_plan(path, original))
            print("[VERIFIED]", row["id"], row["status"], row["video_tag"])
        else:
            analyze(path, verify_plan(path, original))


if __name__ == "__main__":
    main()
