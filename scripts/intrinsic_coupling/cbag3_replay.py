# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Offline first actions on paired CBAG-2D traces. No probe, retry or flight outcomes are inferred."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cbag3_policy as policy
from branch_xz_features import CLOSE_STEPS
from cbag2d_analyze import write_csv
from cbag2d_plan import RETRY_DURATION_S, case_id, check_plan, conditions
from cbag2d_policy import FEATURES
from cbag2d_policy import decide as recorded_action
from plan import CONTACT_N, DT, digest, require, write_json

FIRST_STEPS = round(5.2 / DT)
SENSORS = (
    "gripper_width_m",
    "base_pos_error_m",
    "base_angle_error_deg",
    *(f"net_contact_{j}" for j in range(6)),
    *(f"base_{axis}_vel_{j}" for axis in ("lin", "ang") for j in range(3)),
)
ACTION_TYPES = ("pull", "retry", "probe", "stop")


def closure(lines: list[bytes]) -> list[dict]:
    """Restrict the policy input to the first 72 closing samples up to step 624."""
    require(len(lines) == FIRST_STEPS + 1, "Wrong prefix length")
    rows = csv.DictReader(line.decode() for line in [lines[0], *lines[-CLOSE_STEPS:]])
    result = []
    for sample, row in enumerate(rows, FIRST_STEPS - CLOSE_STEPS + 1):
        require(row["phase"] == "close" and int(row["attempt"]) == 0, "Wrong closure")
        require(abs(float(row["t_s"]) - sample * DT) < 1e-6, "Closure timestamp mismatch")
        result.append({"phase": "close", "attempt": 0, **{k: float(row[k]) for k in SENSORS}})
    require(len(result) == CLOSE_STEPS, "Incomplete closure")
    return result


def check_retention(lines: list[bytes], record: dict) -> bool:
    """Recompute the historical label from the final close, pull and hold, for reporting only."""
    retry = int(record["retry_executed"])
    steps = round((7.7 + RETRY_DURATION_S * retry) / DT)
    require(len(lines) == steps + 1, "Incomplete archived trajectory")
    n = CLOSE_STEPS + round(2.5 / DT)
    tail = list(csv.DictReader(line.decode() for line in [lines[0], *lines[-n:]]))
    require(len(tail) == n and all(int(t["attempt"]) == retry for t in tail), "Final attempt mismatch")
    expected = ["close"] * CLOSE_STEPS + ["pull"] * round(1.5 / DT) + ["retain"] * round(1 / DT)
    require([r["phase"] for r in tail] == expected, "Invalid final phases")
    held = all(min(float(r["force_L_N"]), float(r["force_R_N"])) > CONTACT_N for r in tail[-round(0.3 / DT) :])
    pullback = 1000 * (record["fruit_root_m"][0] - float(tail[-1]["fruit_pos_0"]))
    label = (
        held
        and any(int(r["valid_grasp"]) for r in tail)
        and pullback >= 20
        and float(tail[-1]["anchor_separation_m"]) > 0.02
    )
    require(
        record["retained_grasp"] is label and record["physical_retention_label"] is label, "Archived retention mismatch"
    )
    return label


def paired_scene(root: Path, plan: dict, plan_hash: str, cases: dict, group: tuple) -> tuple[dict, str, dict]:
    """Require the six original methods to have byte-identical telemetry through first closure."""
    original = {}
    prefix_hash = None
    obs = {}
    for method in plan["methods"]:
        cid = case_id("eval", group, method)
        folder = root / "trials" / cid
        record = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        require(record["plan_sha256"] == plan_hash and record["protocol"] == plan["protocol"], f"Wrong plan: {cid}")
        require(
            record["status"] == "VALID" and record["pull_complete"] and record["stage"] == "eval", f"Incomplete: {cid}"
        )
        for field in (
            "id",
            "method",
            "level",
            "seed",
            "depth_error_mm",
            "height_from_bbox_center_mm",
            "fruit_root_m",
            "base",
        ):
            require(record[field] == cases[cid][field], f"Scene mismatch: {cid}")
        lines = (folder / "trajectory.csv").read_bytes().splitlines(keepends=True)
        prefix = lines[: FIRST_STEPS + 1]
        current_hash = hashlib.sha256(b"".join(prefix)).hexdigest()
        if prefix_hash is None:
            prefix_hash = current_hash
            obs = policy.observe(closure(prefix))
        require(prefix_hash == current_hash, f"Unpaired first contact: {cid}")
        require(
            all(abs(record["observable_closure_features"][k] - obs[k]) < 1e-9 for k in FEATURES),
            f"Wrong sensor data: {cid}",
        )
        action = recorded_action(plan["model"], method, group[0], obs)
        require(
            all(record["decision"][k] == action[k] for k in ("retry", "dx_mm", "dz_mm")), f"Incorrect v1 action: {cid}"
        )
        require(record["retry_executed"] is action["retry"], f"Incorrect retry flag: {cid}")
        original[method] = check_retention(lines, record)
    require(prefix_hash is not None, "Missing paired methods")
    return obs, prefix_hash, original


def proposals(model: dict, level: str, obs: dict) -> dict:
    """Predict a single decision. Probe and team methods have no extra observations yet."""
    decisions = {}
    for method in policy.METHODS:
        history = [{"obs": obs.copy(), "probe": None, "action": None}]
        action = policy.decide(model, method, level, history)
        require(action["kind"] in ACTION_TYPES, "Unrecognized first decision")
        decisions[method] = {k: action[k] for k in ("kind", "dx_mm", "dz_mm", "reason")}
    for source, target in (("probe", "blind_probe"), ("probe", "team_probe"), ("loop", "team_loop")):
        require(
            all(decisions[source][k] == decisions[target][k] for k in ("kind", "dx_mm", "dz_mm")),
            f"First-action control differs: {target}",
        )
    for new, old in (("direct", "open_loop"), ("force_forward", "fixed_forward"), ("cbag_2d", "cbag_2d")):
        baseline = recorded_action(model, old, level, obs)
        action = decisions[new]
        require(
            action["kind"] == ("retry" if baseline["retry"] else "pull")
            and all(action[k] == baseline[k] for k in ("dx_mm", "dz_mm")),
            f"Baseline differs: {new}",
        )
    return decisions


def action_counts(rows: list[dict], method: str) -> dict:
    """Cross-tabulate proposed actions against measured v1 direct pulls only."""
    selected = [r for r in rows if r["method"] == method]
    counts = Counter(r["kind"] for r in selected)
    probes = [r for r in selected if r["kind"] == "probe"]
    return {
        "method": method,
        "n_scenes": len(selected),
        **{k: counts[k] for k in ACTION_TYPES},
        "probe_on_archived_direct_failure": sum(not r["v1_direct_retained"] for r in probes),
        "probe_on_archived_direct_success": sum(r["v1_direct_retained"] for r in probes),
    }


def replay(root: Path, out: Path) -> dict:
    """Read the frozen v1 manifest and report one first action per scene per method."""
    path = root / "plan.json"
    plan_hash = digest(path)
    plan = check_plan(path)
    require(plan["stage"] == "eval", "Expected the CBAG-2D eval archive")
    cases = {c["id"]: c for c in plan["cases"]}
    groups = conditions("eval")
    totals = Counter()
    rows = []
    for group in groups:
        level, seed, x, z = group
        obs, prefix_hash, archived = paired_scene(root, plan, plan_hash, cases, group)
        totals.update(archived)
        for method, action in proposals(plan["model"], level, obs).items():
            rows.append({
                "level": level,
                "seed": seed,
                "initial_x_mm": x,
                "initial_z_mm": z,
                "method": method,
                **action,
                "v1_direct_retained": archived["open_loop"],
                "prefix_sha256": prefix_hash,
            })
    require(plan_hash == digest(path), "Plan changed while replaying")
    counts = [action_counts(rows, m) for m in policy.METHODS]
    report = {
        "scope": "Offline first decisions only. All recorded outcomes refer to CBAG-2D. No v3 results were simulated.",
        "source_plan_sha256": plan_hash,
        "model_sha256": plan["model_sha256"],
        "policy_sha256": digest(policy.__file__),
        "n_archived_trials": len(cases),
        "n_paired_scenes": len(groups),
        "prefix_steps": FIRST_STEPS,
        "v1_measured_retained": dict(totals),
        "first_action_counts": counts,
    }
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "first_decisions.csv", rows)
    write_csv(out / "first_action_counts.csv", counts)
    write_json(out / "replay_summary.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval", type=Path, required=True, help="Directory containing CBAG-2D eval/plan.json and trials/"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.eval, args.out), indent=2))


if __name__ == "__main__":
    main()
