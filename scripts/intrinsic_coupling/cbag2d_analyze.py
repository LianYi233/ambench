#!/usr/bin/env python3
"""Summarize verified branch trials and pair held-out policies with open loop."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from branch_xz_features import CLOSE_STEPS, force_features
from cbag2d_policy import decide
from plan import CONTACT_N, DT, digest, require, write_json

XZ = ("depth_error_mm", "height_from_bbox_center_mm")
CONDITION = ("level", "seed", *XZ)
IDENTITY = ("id", "method", *CONDITION, "status", "retained_grasp", "video_tag")
FEATURES = ("net_min_force_median_N", "net_balance_median", "width_tail_median_m", "net_bilateral_fraction")


def audit_trace(plan: dict, row: dict, trace: list[dict]) -> None:
    """Replay the action from the first closure and the outcome from the final attempt."""
    cid = row["id"]
    attempt = int(row["retry_executed"])
    require(bool(trace) and int(trace[-1]["attempt"]) == attempt, f"Attempt mismatch: {cid}")
    for index, field in ((0, "observable_closure_features"), (attempt, "final_closure_features")):
        close = [t for t in trace if t["phase"] == "close" and int(t["attempt"]) == index]
        require(len(close) <= CLOSE_STEPS, f"Duplicate closure: {cid}")
        features = force_features(close) if len(close) == CLOSE_STEPS else None
        require(features == row[field], f"{field} replay failed: {cid}")
        require(features is not None or row["status"] != "VALID", f"Missing closure: {cid}")
    decision = row["decision"]
    if decision is not None:
        first = row["observable_closure_features"]
        require(first is not None, f"Decision before closure: {cid}")
        action = {"retry": False, "dx_mm": 0, "dz_mm": 0}
        if plan["stage"] != "boundary":
            action = decide(plan["model"], row["method"], row["level"], first)
        require(all(action[k] == decision[k] for k in ("retry", "dx_mm", "dz_mm")), f"Action mismatch: {cid}")
        require(action["retry"] == row["retry_executed"], f"Retry mismatch: {cid}")
    else:
        require(row["status"] != "VALID" and not attempt, f"Missing decision: {cid}")
    if row["status"] != "VALID":
        require(row["physical_retention_label"] is None, f"Censored outcome labelled: {cid}")
        return
    final = [t for t in trace if int(t["attempt"]) == attempt and t["phase"] in ("close", "pull", "retain")]
    n = round(0.3 / DT)
    require(len(final) >= n and all(t["phase"] == "retain" for t in final[-n:]), f"Incomplete hold: {cid}")
    held = all(min(float(t["force_L_N"]), float(t["force_R_N"])) > CONTACT_N for t in final[-n:])
    pullback_mm = 1000 * (row["fruit_root_m"][0] - float(final[-1]["fruit_pos_0"]))
    retained = (
        held
        and any(int(t["valid_grasp"]) for t in final)
        and pullback_mm >= 20
        and float(final[-1]["anchor_separation_m"]) > 0.02
    )
    require(retained == row["retained_grasp"] == row["physical_retention_label"], f"Retention mismatch: {cid}")


def fraction(count: int, total: int) -> float | None:
    return count / total if total else None


def aggregate(rows: list[dict]) -> dict:
    """Separate protected noncompletion from measured retention after a full pull."""
    initialized = [r for r in rows if r["status"] != "INVALID_INIT"]
    completed = [r for r in initialized if r["status"] == "VALID"]
    n_success = sum(r["retained_grasp"] is True for r in completed)
    n_abort = sum(r["status"] == "COLLISION_ABORT" for r in initialized)
    require(len(initialized) == len(completed) + n_abort, "Unknown trial status")
    summary = {
        "n_planned": len(rows),
        "n_initialized": len(initialized),
        "n_invalid_init": len(rows) - len(initialized),
        "n_collision_abort": n_abort,
        "n_completed": len(completed),
        "n_success": n_success,
        "completion_rate": fraction(len(completed), len(initialized)),
        "protocol_success_rate": fraction(n_success, len(initialized)),
        "retained_rate_completed": fraction(n_success, len(completed)),
        "n_retry": sum(bool(r["retry_executed"]) for r in initialized),
        "n_branch_contact": sum(r["branch_contact_step_count"] > 0 for r in initialized),
    }
    # Compare the same time window. Partial pulls and initial settling bias flight peaks.
    for field in ("pull_motor_peak_fraction", "pull_base_angle_peak_deg", "elapsed_s"):
        values = [r[field] for r in completed if r[field] is not None]
        summary["mean_" + field] = fmean(values) if values else None
    sat = [r["pull_motor_upper_sat_steps"] for r in completed if r["pull_motor_upper_sat_steps"] is not None]
    summary["n_pull_motor_observed"] = len(sat)
    summary["n_pull_motor_sat"] = sum(steps > 0 for steps in sat)
    return summary


def paired(rows: list[dict]) -> dict:
    """Use common scenes across all methods, with a separate completed-only comparison."""
    scenes = defaultdict(dict)
    methods = {r["method"] for r in rows}
    require("open_loop" in methods, "Evaluation requires open_loop")
    for row in rows:
        key = tuple(row[k] for k in CONDITION)
        require(row["method"] not in scenes[key], f"Duplicate method in scene {key}")
        scenes[key][row["method"]] = row
    require(all(set(scene) == methods for scene in scenes.values()), "Unpaired evaluation plan")
    result = {}
    for label, statuses in (("protocol", {"VALID", "COLLISION_ABORT"}), ("completed", {"VALID"})):
        common = [s for s in scenes.values() if all(r["status"] in statuses for r in s.values())]
        comparisons = {}
        for method in sorted(methods - {"open_loop"}):
            pairs = [(s["open_loop"]["retained_grasp"], s[method]["retained_grasp"]) for s in common]
            gains = sum(not first and second for first, second in pairs)
            losses = sum(first and not second for first, second in pairs)
            comparisons[method] = {
                "gains": gains,
                "losses": losses,
                "both_success": sum(first and second for first, second in pairs),
                "both_failure": sum(not first and not second for first, second in pairs),
                "delta_success_rate": fraction(gains - losses, len(common)),
            }
        result[label] = {
            "n_matched": len(common),
            "n_excluded": len(scenes) - len(common),
            "open_loop_successes": sum(s["open_loop"]["retained_grasp"] for s in common),
            "comparisons": comparisons,
        }
    return result


def grouped(rows: list[dict], fields: tuple[str, ...]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[f] for f in fields)].append(row)
    return [{**dict(zip(fields, key)), **aggregate(group)} for key, group in sorted(groups.items())]


def trial_record(row: dict) -> dict:
    """Flatten selected trial, action and pre/post closure measurements for CSV."""
    fields = (
        *IDENTITY,
        "physical_retention_label",
        "retry_executed",
        "elapsed_s",
        "branch_contact_step_count",
        "max_branch_robot_force_sum_N",
        "first_close_center_fruit_x_mm",
        "first_close_center_fruit_z_mm",
        "final_fruit_pullback_mm",
        "final_anchor_separation_m",
        "pull_motor_peak_fraction",
        "pull_motor_upper_sat_steps",
        "pull_base_angle_peak_deg",
    )
    record = {field: row.get(field) for field in fields}
    decision = row["decision"] or {}
    record.update({"decision_" + field: decision.get(field) for field in ("retry", "dx_mm", "dz_mm")})
    for prefix, key in (("first_", "observable_closure_features"), ("final_", "final_closure_features")):
        record.update({prefix + field: (row[key] or {}).get(field) for field in FEATURES})
    return record


def write_csv(path: Path, records: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def report(path: Path, plan: dict, rows: list[dict]) -> dict:
    """Export a complete plan only, preserving failures, aborts and invalid starts."""
    require(bool(rows) and len(rows) == len(plan["cases"]), "Incomplete trial set")
    methods = sorted({r["method"] for r in rows})
    cells = grouped(rows, ("method", *XZ))
    summary = {
        "protocol": plan["protocol"],
        "stage": plan["stage"],
        "plan_sha256": digest(path),
        "overall": aggregate(rows),
        "by_method": {m: aggregate([r for r in rows if r["method"] == m]) for m in methods},
        "by_method_level": grouped(rows, ("method", "level")),
        "by_method_seed": grouped(rows, ("method", "seed")),
        "invalid_init_ids": [r["id"] for r in rows if r["status"] == "INVALID_INIT"],
        "collision_abort_ids": [r["id"] for r in rows if r["status"] == "COLLISION_ABORT"],
        "note": (
            "Protocol rates exclude invalid initialization and count collision aborts as noncompletion. "
            "Physical retention and pull metrics use completed trials only. Paired comparisons use "
            "common scenes across all methods, keyed by distance, seed, X and Z."
        ),
    }
    if plan["stage"] == "eval":
        summary["paired_vs_open_loop"] = paired(rows)
    if plan["stage"] == "boundary":
        summary["by_xz"] = cells
    videos = [{**{k: r[k] for k in IDENTITY}, **r["video_files"]} for r in rows]
    write_csv(path.parent / "trial_summary.csv", [trial_record(r) for r in rows])
    write_csv(path.parent / "video_index.csv", videos)
    write_csv(path.parent / "xz_cells.csv", cells)
    write_json(path.parent / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    from cbag2d_plan import check_plan, verify_case

    plan = check_plan(args.plan)
    rows = []
    for case in plan["cases"]:
        row = verify_case(args.plan, case["id"], plan=plan)
        with (args.plan.parent / "trials" / row["id"] / "trajectory.csv").open(newline="") as file:
            audit_trace(plan, row, list(csv.DictReader(file)))
        rows.append(row)
    summary = report(args.plan, plan, rows)
    print("[CBAG-2D]", summary["stage"], json.dumps(summary["by_method"], indent=2))
    if "paired_vs_open_loop" in summary:
        print("[PAIRED]", json.dumps(summary["paired_vs_open_loop"], indent=2))


if __name__ == "__main__":
    main()
