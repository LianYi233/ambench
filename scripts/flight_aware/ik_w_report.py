# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Audit paired EE-Flight evaluations and summarize W0–W4 IK allocation and outcomes."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import fmean

from ik_w import FIXED, RULES, smoothness, validate_server
from prepare_joint_data import require
from summarize_energy_eval import format_number
from wb_d_report import audit_groups, publish, summarize_groups

PATHS = ("base_path_m", "arm_path_rad")
FIELDS = (
    "min_r",
    "max_r",
    "mean_r",
    "first_3s_mean_r",
    "mean_base_weight",
    "mean_joint_weight",
    *PATHS,
    "first_3s_base_path_m",
    "first_3s_arm_path_rad",
)


def _check_settings(meta: dict, variant: str) -> None:
    settings = meta["IK W"]
    require(settings["variant"] == variant and settings["rule"] == RULES[variant], "Wrong IK allocation rule")
    require((meta["Seed"], meta["Requested rollouts"]) in ((2290, 1), (2300, 5), (2400, 30)), "Unexpected seeds")
    require(
        meta["Flight-aware"] is True and meta["Force-aware"] is False and meta["Whole-body"] is False,
        "Expected EE-Flight evaluation",
    )
    server = meta["Server metadata"]
    validate_server(server, server["checkpoint"])


def _allocation_fields(row: dict) -> dict:
    log, steps = row["ik_w"], row["executed_steps"]
    a = log["allocation"]
    require(type(a["steps"]) is int and a["steps"] == steps, "Unexpected IK weight sample count")
    require(all(type(a[k]) in (float, int) and math.isfinite(a[k]) for k in FIELDS), "Invalid allocation values")
    low, high = a["min_r"], a["max_r"]
    require(-1 <= low <= high <= 1, "Out-of-range IK weight input")
    for key in ("mean_r", "first_3s_mean_r"):
        require(low - 1e-7 <= a[key] <= high + 1e-7, "Invalid mean IK weight input")
    fixed = FIXED.get(log["variant"])
    require(fixed is None or low == high == fixed, "Incorrect fixed IK allocation")
    # The logged weights average exp(r) over steps, not exp(mean(r)).
    at_mean = smoothness(max(low, min(high, a["mean_r"])))
    for i, key in enumerate(("mean_base_weight", "mean_joint_weight")):
        lower = at_mean[i]
        upper = max(smoothness(low)[i], smoothness(high)[i])
        require(lower * (1 - 1e-6) <= a[key] <= upper * (1 + 1e-6), f"Invalid {key}")
    for key in PATHS:
        require(0 <= a[f"first_3s_{key}"] <= a[key] + 1e-7, f"Invalid {key}")
    return {key: a[key] for key in FIELDS}


def report(root: Path) -> None:
    """Publish only complete comparisons with the same initial conditions for every rule."""
    reference, groups = audit_groups(root, RULES, "ik_w", _check_settings, _allocation_fields)
    results = summarize_groups(groups)
    for variant, trials in groups.items():
        result = results[variant]
        result["rule"] = RULES[variant]
        result["mean_r_span"] = fmean(t["max_r"] - t["min_r"] for t in trials)
        result["allocation"] = {key: fmean(t[key] for t in trials) for key in FIELDS}
    publish(root, reference, groups, results)
    print(
        "组别 | r 变化范围宽度 | 全程平均 r | 前 3 秒平均 r | 前 3 秒机体路程 m | 前 3 秒关节路径 rad | 对 W0 新增/失去抓取"
    )
    for variant, result in results.items():
        keys = ("mean_r", "first_3s_mean_r", "first_3s_base_path_m", "first_3s_arm_path_rad")
        values = [format_number(result["allocation"][k], digits=4) for k in keys]
        changes = [len(result[f"pickup_{key}_vs_W0"]) for key in ("wins", "losses")]
        print(
            " | ".join([variant, format_number(result["mean_r_span"], digits=4), *values, f"{changes[0]}/{changes[1]}"])
        )
    print("每回合等权平均，路径累计至终止前一帧。短于 3 秒的回合只统计可用时段。r 表示代价偏好。")
    print(f"IK_W_OK={sum(map(len, groups.values()))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
