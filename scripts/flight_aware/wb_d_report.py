# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Audit paired WholeBody D evaluations using saved v2 rollout summaries."""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections.abc import Callable
from pathlib import Path
from statistics import fmean, median

import numpy as np
import wb_c_noise as paired
from prepare_joint_data import read_json, read_jsonl, require, write_json
from summarize_energy_eval import format_number, summarize
from wb_d import CONTROLLERS as VARIANTS

SHARED = ("Task", "Prompt", "Eval overrides", "Seed", "Server metadata", "Battery model", "Evaluation protocol")
MOTION = ("base_dv_p95_mm_s", "ee_dv_p95_mm_s", "joint_dv_p95_rad_s")
STATE = dict(
    base_pos=3, base_quat=4, arm_joint_pos=4, gripper_width=1, base_lin_vel=3, base_ang_vel=3, ee_pos=3, ee_quat=4
)


def _check_start(log: dict, reference: dict) -> bool:
    """Compare numeric starts with C tolerances. Rendering can differ after a scene reset."""
    for key, dim in STATE.items():
        x, y = (np.asarray(d["initial_state"][key], dtype=float) for d in (log, reference))
        require(x.shape == y.shape == (dim,) and np.isfinite(x).all(), f"Invalid initial {key}")
        if key.endswith("_quat") and x @ y < 0:
            x = -x
        tol = 5e-3 if key.endswith("_vel") else 5e-4
        require(np.allclose(x, y, rtol=0, atol=tol), f"Unmatched initial {key} for seed {log['seed']}")
    require(re.fullmatch("[0-9a-f]{64}", log["image_sha256"]) is not None, "Invalid initial image digest")
    return log["image_sha256"] == reference["image_sha256"]


def _check_settings(meta: dict, variant: str) -> None:
    d, server = meta["WholeBody D"], meta["Server metadata"]
    require(d["variant"] == variant and d["controller"] == VARIANTS[variant], "Wrong D controller")
    require((meta["Seed"], meta["Requested rollouts"]) in ((2100, 5), (2200, 30)), "Unexpected seed set")
    require(meta["Whole-body"] is True, "Wrong environment")
    require(
        server["checkpoint"]
        .rstrip("/")
        .endswith("/pi05_am_bench_lemon_wholebody/wholebody116-2gpu-fullft-10000-seed0/10000")
        and server["dataset_id"] == "am_bench/lemon_wholebody116"
        and server["serve_seed"] == 2000
        and server["paired_noise_protocol"] == paired.PROTOCOL
        and server["state_dim"] == 25
        and server["physical_action_dim"] == 12,
        "Unexpected model or noise protocol",
    )


def _check_protocol(meta: dict) -> None:
    require(meta["Num envs"] == 1 and not meta["Disturbance"], "Wrong environment")
    require(meta["Prompt"] == "pick the yellow lemon and place it in the bin", "Unexpected prompt")
    require(meta["Task"] == "LemonHarvesting-Am-FAHexa-Abs-PID-Direct-v0", "Unexpected task")
    require(
        meta["Eval overrides"] == dict(action_execution_stride=6, policy_target_hz=20, n_action_steps=25), "Wrong rates"
    )
    p = meta["Evaluation protocol"]
    require(
        p["pickup_rule"] == "outside_bin_bilateral_after_co_motion_v2"
        and p["grasp_history_requirement"] is True
        and p["delivery_confirm_s"] == 0.3
        and p["release_force_threshold_n"] == 0.05
        and p["episode_time_limit_s"] is None
        and p["initialization_check"]["duration_s"] == 0.5,
        "Expected the v2 energy protocol",
    )


def _trial(row: dict, log: dict, ref: dict, variant: str, seed: int) -> dict:
    battery, terminal = row["battery"], row["terminal_task_diagnostics"]
    steps, success = row["executed_steps"], row["success"]
    require(log["seed"] == seed and log["variant"] == variant, f"Unpaired {variant} seed {seed}")
    require(type(steps) is int and steps > 0 and row["completed"] is True, "Incomplete episode")
    require(
        type(success) is bool and row["termination_reason"] == ("success" if success else "battery_depleted"),
        "Unexpected termination",
    )
    require(
        terminal and terminal["terminal"] and terminal["battery_depleted"] is (not success), "Missing terminal evidence"
    )
    require(math.isclose(battery["initial_energy_wh"], 100) and 0 <= battery["energy_score"] <= 1, "Wrong budget")
    require(math.isclose(steps / 120, battery["elapsed_s"], rel_tol=1e-5), "Invalid episode duration")
    require(math.isfinite(battery["energy_used_j"]) and battery["energy_used_j"] >= 0, "Invalid energy")
    n = (steps + 149) // 150
    # A successful trial can be shorter than its pair. Compare each call to its own deterministic key.
    expected = [paired.digest(paired.draw_noise(seed, i)) for i in range(n)]
    require(log["noise_sha256"] == expected, f"Noise mismatch in {variant} seed {seed}")
    pickup = terminal["pickup_verified"]
    require(pickup is (log["first_pickup_s"] is not None), "Pickup evidence mismatch")
    contact_s, pickup_s = log["first_contact_s"], log["first_pickup_s"]
    require(contact_s is None or 0 < contact_s <= battery["elapsed_s"], "Invalid contact time")
    require(
        not pickup or (contact_s is not None and contact_s <= pickup_s <= battery["elapsed_s"]), "Invalid pickup time"
    )
    require(log["motion"]["steps"] == steps - 1, "Unexpected motion sample count")
    milestones = {}
    for event, time in (
        ("first_3s", 3.0 if steps >= 360 else None),
        ("first_contact", contact_s),
        ("first_pickup", pickup_s),
    ):
        point = log["milestones"].get(event)
        require((point is None) == (time is None), f"Inconsistent {event} milestone")
        if point is not None:
            require(math.isclose(point["elapsed_s"], time, rel_tol=1e-5), f"Invalid {event} timing")
            require(
                0 <= point["rotor_energy_j"] <= point["energy_used_j"] <= battery["energy_used_j"],
                f"Invalid {event} energy",
            )
        for field in ("energy_used_j", "rotor_energy_j"):
            milestones[f"{event}_{field}"] = None if point is None else point[field]
    motion = {k: log["motion"][k] for k in MOTION}
    motion.update({f"first_3s_{k}": (log["motion"]["first_3s"] or {}).get(k) for k in MOTION})
    require(all(x is None or (math.isfinite(x) and x >= 0) for x in motion.values()), "Invalid motion summary")
    return dict(
        variant=variant,
        seed=seed,
        rollout_idx=row["rollout_idx"],
        pickup=pickup,
        success=success,
        termination_reason=row["termination_reason"],
        first_contact_s=contact_s,
        first_contact_ee_to_lemon_root_mm=log["first_contact_ee_to_lemon_root_mm"],
        first_pickup_s=pickup_s,
        elapsed_s=battery["elapsed_s"],
        energy_used_j=battery["energy_used_j"],
        score=100 * battery["energy_score"],
        paired_image_equal=_check_start(log, ref),
        requests=n,
        **milestones,
        **motion,
    )


def _correction_fields(row: dict) -> dict:
    log = row["wholebody_d"]
    variant, n = log["variant"], len(log["noise_sha256"])
    corrections = log["first_xyz_correction_mm"]
    require(len(corrections) == n and all(math.isfinite(x) and x >= 0 for x in corrections), "Invalid corrections")
    require(corrections[0] == 0 and (variant == "D2" or not any(corrections)), "Unexpected blend")
    return {"max_first_xyz_correction_mm": max(corrections)}


def audit_groups(
    root: Path,
    variants: dict,
    log_key: str,
    check_settings: Callable[[dict, str], None],
    trial_fields: Callable[[dict], dict],
) -> tuple[dict, dict[str, list[dict]]]:
    """Pair each variant with the same starts, layouts, v2 protocol and inference draws."""
    groups, reference, layouts, starts = {}, {}, {}, {}
    for variant in variants:
        path = root / variant
        message, ok = summarize(path)
        require(ok, message)
        data = read_json(path / "eval_summary.json")
        meta = data["metadata"]
        _check_protocol(meta)
        check_settings(meta, variant)
        commit = (path / "source_commit.txt").read_text().strip()
        shared = {k: meta[k] for k in SHARED}
        shared["commit"] = commit
        if not reference:
            reference = shared
        require(bool(commit) and shared == reference, f"{variant} source, server, seed or evaluation settings differ")
        seed, count = meta["Seed"], meta["Requested rollouts"]
        records = sorted(data["rollouts"], key=lambda x: x["rollout_idx"])
        require([r["rollout_idx"] for r in records] == list(range(count)), "Missing or duplicate rollout")
        # The common report already checks retry numbering, accepted status and seed for every attempt.
        for attempt in read_jsonl(path / "initialization.jsonl"):
            layout = np.asarray(attempt["layout_xyz_m"], dtype=float)
            ref = layouts.setdefault(attempt["seed"], layout)
            require(
                layout.ndim == 2
                and layout.shape == ref.shape
                and layout.shape[1] == 3
                and len(layout) >= 2
                and np.isfinite(layout).all()
                and np.allclose(layout, ref, atol=1e-5, rtol=0),
                "Layout mismatch",
            )
        groups[variant] = []
        for i, row in enumerate(records):
            log = row[log_key]
            trial = _trial(row, log, starts.setdefault(seed + i, log), variant, seed + i)
            groups[variant].append({**trial, **trial_fields(row)})
    return reference, groups


def summarize_groups(groups: dict[str, list[dict]]) -> dict:
    """Use all attempts in energy per success, including depleted trials."""
    control = next(iter(groups))
    baseline = groups[control]
    count = len(baseline)
    results = {}
    for variant, trials in groups.items():
        successes = [t for t in trials if t["success"]]
        motion = {}
        for k in MOTION:
            values = [t[k] for t in trials if t[k] is not None]
            motion[k] = median(values) if len(values) == count else None
        results[variant] = dict(
            pickups=sum(t["pickup"] for t in trials),
            successes=len(successes),
            mean_score=fmean(t["score"] for t in trials),
            mean_success_s=fmean(t["elapsed_s"] for t in successes) if successes else None,
            energy_per_success_j=sum(t["energy_used_j"] for t in trials) / len(successes) if successes else None,
            initial_image_differences=sum(not t["paired_image_equal"] for t in trials),
            **motion,
        )
        for key, prefix in (("success", ""), ("pickup", "pickup_")):
            pairs = [(t["seed"], t[key], b[key]) for t, b in zip(trials, baseline, strict=True)]
            results[variant][f"{prefix}wins_vs_{control}"] = [seed for seed, t, b in pairs if t and not b]
            results[variant][f"{prefix}losses_vs_{control}"] = [seed for seed, t, b in pairs if b and not t]
    return results


def publish(root: Path, reference: dict, groups: dict[str, list[dict]], results: dict) -> None:
    """Write common paired outcomes after every run has passed its audit."""
    control = next(iter(groups))
    count = len(groups[control])
    rows = [trial for trials in groups.values() for trial in trials]
    write_json(root / "comparison.json", dict(settings=reference, trials_per_variant=count, results=results))
    with (root / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"组别 | 抓持率 | 成功率 | 能耗评分 /100 | 成功耗时 s | 每成功一次总能耗 J | 机体 Δv | 末端 Δv | 关节 Δω | 对 {control} 新增/失去成功"
    )
    for v, r in results.items():
        rates = [f"{r[k]}/{count} ({r[k]/count:.1%})" for k in ("pickups", "successes")]
        values = [
            format_number(r[k], digits=4 if k == MOTION[-1] else 2)
            for k in ("mean_score", "mean_success_s", "energy_per_success_j", *MOTION)
        ]
        changes = [len(r[f"{key}_vs_{control}"]) for key in ("wins", "losses")]
        print(" | ".join([v, *rates, *values, f"{changes[0]}/{changes[1]}"]))
    print("运动量取非终止步的逐回合 P95 后取中位数，单位为 mm/s 和 rad/s。NA 表示不可用。")
    print(f"首帧图像哈希与 {control} 不同的场景数", {v: r["initial_image_differences"] for v, r in results.items()})


def report(root: Path) -> None:
    """Require all three groups and verify the pairing before publishing any statistics."""
    reference, groups = audit_groups(root, VARIANTS, "wholebody_d", _check_settings, _correction_fields)
    publish(root, reference, groups, summarize_groups(groups))
    print(f"WB_D_OK={sum(map(len, groups.values()))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
