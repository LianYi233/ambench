# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Compare saved EE-Flight and WholeBody lemon v2 evaluations offline, using only the standard library."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from statistics import median
from typing import Any

STAGES = (
    "未检出目标接触",
    "有接触但未同时双指",
    "有双指但无完整抓取证据",
    "已验证抓取但未成功交付",
    "成功",
    "日志不足，无法细分",
)
EVENTS = {
    "first_contact_s": "目标接触",
    "first_both_s": "双指同时接触",
    "first_both_outside_s": "盒外双指同时接触",
    "first_co_motion_s": "共同移动判据",
    "first_pickup_s": "完整抓取证据",
    "first_in_bin_s": "目标入盒",
}
METRICS = {
    "p3_w": "前 3 秒总功率 W",
    "precontact_w": "首次接触前总功率 W（接触前至少 0.5 秒）",
    "p10_w": "前 10 秒总功率 W",
    "rotor10_w": "前 10 秒旋翼功率 W",
    "arm10_w": "前 10 秒臂爪功率 W",
    "post10_fail_w": "10 秒后总功率 W（仅失败）",
    "post10_fail_rotor_w": "10 秒后旋翼功率 W（仅失败）",
    "post10_fail_arm_w": "10 秒后臂爪功率 W（仅失败）",
    "cmd_rot_deg": "前 10 秒机体目标转角 P95（度/记录间隔）",
    "cmd_pos_mm": "前 10 秒机体目标位移 P95（mm/记录间隔）",
    "cmd_arm_deg": "前 10 秒关节目标变化 L2 P95（度/记录间隔）",
    "err_rot_deg": "前 10 秒机体姿态误差 P95（度）",
    "err_pos_mm": "前 10 秒机体位置误差 P95（mm）",
    "tilt_deg": "前 10 秒机体倾角 P95（度）",
    "outside_pct": "前 10 秒至少一桨超标称范围的采样占比 %",
}
Row = dict[str, Any]
Rows = dict[int, Row]


def number(value: Any) -> float | None:
    """Treat nulls and nonfinite sensor readings as unavailable."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def lines(path: Path) -> Iterator[Row]:
    if not path.is_file():
        print(f"提示  缺少 {path.name}，相关诊断显示 NA")
        return
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path} 第 {index} 行未能解析") from exc


def contacts(path: Path, rows: Rows, threshold: float) -> None:
    """Split failures by target-specific contact history, preserving the official terminal outcome."""
    count = defaultdict(int)
    invalid = set()
    flags = ("pose_valid", "lemon_in_bin", "pickup_verified", "lemon_grasped_and_detached")
    for x in lines(path):
        i = int(x["rollout_idx"])
        r = rows[i]
        count[i] += 1
        forces = x.get("gripper_contact_force_n")
        t = number(x.get("time_s"))
        if (
            not isinstance(forces, list)
            or len(forces) != 2
            or any(number(v) is None or float(v) < 0 for v in forces)
            or t is None
            or x.get("timestep") != count[i]
            or any(not isinstance(x.get(field), bool) for field in flags)
        ):
            invalid.add(i)
            continue
        left, right = (float(v) > threshold for v in forces)
        if left or right:
            r.setdefault("first_contact_step", count[i])
            r.setdefault("first_contact_s", t)
        if left and right:
            r.setdefault("first_both_s", t)
            if x["pose_valid"] and not x["lemon_in_bin"]:
                r.setdefault("first_both_outside_s", t)
        if x["lemon_grasped_and_detached"]:
            r.setdefault("first_co_motion_s", t)
        if x["pickup_verified"]:
            r.setdefault("first_pickup_s", t)
        if x["lemon_in_bin"]:
            r.setdefault("first_in_bin_s", t)
    for i, r in rows.items():
        ok = count[i] > 0 and count[i] == r["steps"] and i not in invalid
        r["task_log_complete"] = ok
        if not ok:
            for key in (*EVENTS, "first_contact_step"):
                r.pop(key, None)
        elif ("first_pickup_s" in r) != r["pickup"]:
            raise ValueError(f"回合 {i} 的逐步抓取证据与评测汇总不一致")
        if r["success"]:
            stage = 4
        elif r["pickup"]:
            stage = 3
        elif not ok:
            stage = 5
        elif "first_both_s" in r:
            stage = 2
        else:
            stage = int("first_contact_s" in r)
        r["stage"] = STAGES[stage]


def energy(path: Path, rows: Rows, hz: float) -> None:
    """Use cumulative joules at the requested step, excluding all preflight and service waiting time."""
    if not path.is_file():
        print("提示  缺少 energy_steps.csv，分段功率显示 NA")
        return
    early, split = round(3 * hz), round(10 * hz)
    parts = (
        ("energy_used_j", "p10_w", "post10_fail_w"),
        ("rotor_energy_j", "rotor10_w", "post10_fail_rotor_w"),
        ("arm_energy_j", "arm10_w", "post10_fail_arm_w"),
    )
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for sample in csv.DictReader(stream):
            r = rows[int(sample["trial_id"])]
            step = int(sample["step"])
            before = r.get("first_contact_step", -1) - 1
            if step <= 0 or step not in (before, early, split):
                continue
            t = number(sample.get("elapsed_s"))
            total = number(sample.get("energy_used_j"))
            if t is None or t <= 0 or total is None or abs(t - step / hz) > 0.51 / hz:
                continue
            if step == before and t >= 0.5 - 1e-6 and t < r["first_contact_s"]:
                r["precontact_w"] = total / t
            if step == early:
                r["p3_w"] = total / t
            if step == split:
                for source, first, later in parts:
                    used = number(sample.get(source))
                    if used is None:
                        continue
                    r[first] = used / t
                    end = r[source]
                    if not r["success"] and end is not None and end >= used and r["elapsed_s"] > t + 0.5 / hz:
                        r[later] = (end - used) / (r["elapsed_s"] - t)


def tracking(path: Path, rows: Rows, stride: int) -> None:
    """Use raw simulation step numbers. The collector samples step 1, then every stride before termination."""
    stats = defaultdict(lambda: defaultdict(list))
    for x in lines(path):
        if x.get("event") != "timestep":
            continue
        v = x["record"]
        step = int(v["timestep"])
        dt = number(v.get("dt"))
        if dt is None or dt <= 0 or step * dt > 10.0001:
            continue
        a = stats[int(x["rollout_idx"])]
        a["step"].append(step)
        a["dt"].append(dt)
        c, e = v.get("control") or {}, v.get("error") or {}
        for field, source, name, scale in (
            ("cmd_rot_deg", c, "base_cmd_step_rot_rad", 180 / math.pi),
            ("cmd_pos_mm", c, "base_cmd_step_pos_norm_m", 1000),
            ("cmd_arm_deg", c, "joint_cmd_step_l2_rad", 180 / math.pi),
            ("tilt_deg", c, "base_tilt_rad", 180 / math.pi),
            ("err_rot_deg", e, "base_rot_rad", 180 / math.pi),
            ("err_pos_mm", e, "base_pos_norm_m", 1000),
        ):
            z = number(source.get(name))
            if z is not None and not (field.startswith("cmd_") and step == 1):
                a[field].append(z * scale)
        limits, thrust = c.get("motor_thrust_limits"), c.get("motor_thrusts")
        if limits and len(limits) == 2 and thrust and all(number(z) is not None for z in limits + thrust):
            a["outside_pct"].append(100 * int(min(thrust) < limits[0] or max(thrust) > limits[1]))
    for i, a in stats.items():
        r = rows[i]
        steps = a.pop("step")
        dt = a.pop("dt")[0]
        r["n_tracking10"] = len(steps)
        expected = [1, *range(max(2, stride), math.floor(10.0001 / dt) + 1, stride)]
        if steps != expected or r["elapsed_s"] < 10:
            continue
        for key, values in a.items():
            if len(values) != len(steps) - int(key.startswith("cmd_")):
                continue
            if key == "outside_pct":
                r[key] = sum(values) / len(values)
            else:
                r[key] = sorted(values)[math.ceil(0.95 * len(values)) - 1]


def read_run(root: Path, variant: str) -> tuple[list[Row], dict]:
    """Validate the model and protocol before reading the optional step logs."""
    summary = json.loads((root / "eval_summary.json").read_text(encoding="utf-8"))
    metadata = summary["metadata"]
    protocol = metadata["Evaluation protocol"]
    if (
        summary.get("status") != "completed"
        or protocol.get("name") != "energy_budget"
        or not protocol.get("grasp_history_requirement")
    ):
        raise ValueError(f"{root} 需要已完成的 energy_budget v2 结果")
    server = metadata.get("Server metadata") or {}
    wholebody = variant == "wholebody"
    if (
        metadata.get("Whole-body", wholebody) != wholebody
        or server.get("input_variant", variant) != variant
        or server.get("physical_action_dim", 12 if wholebody else 8) != (12 if wholebody else 8)
    ):
        raise ValueError(f"{root} 与期望的 {variant} 模型不匹配，请核对 --old 和 --new")
    threshold = float(protocol["release_force_threshold_n"])
    sampling = metadata.get("Tracking sampling", {})
    hz = float(sampling.get("criteria_and_battery_rate_hz", 120))
    stride = int(sampling.get("stride", 12))
    if hz <= 0 or stride < 1 or not math.isfinite(hz) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError(f"{root} 日志采样参数或接触阈值无效")
    rows = {}
    for x in summary["rollouts"]:
        i = int(x["rollout_idx"])
        b = x["battery"]
        z = x.get("terminal_task_diagnostics") or x.get("last_task_diagnostics") or {}
        if i in rows or not x.get("completed", True) or not isinstance(z.get("pickup_verified"), bool):
            raise ValueError(f"{root} ID {i} 重复、未完成或缺少抓取证据字段")
        if not isinstance(x["success"], bool) or (x["success"] and not z["pickup_verified"]):
            raise ValueError(f"{root} ID {i} 的成功标记无效或与抓取证据矛盾")
        rows[i] = dict(
            model=variant,
            id=i,
            success=x["success"],
            pickup=z["pickup_verified"],
            final_in_bin=z.get("lemon_in_bin"),
            steps=x["executed_steps"],
            elapsed_s=b["elapsed_s"],
            energy_used_j=b["energy_used_j"],
            rotor_energy_j=number(b.get("rotor_energy_j")),
            arm_energy_j=number(b.get("arm_energy_j")),
            mean_power_w=b["energy_used_j"] / b["elapsed_s"],
        )
    if not rows or len(rows) != int(metadata["Requested rollouts"]):
        raise ValueError(f"{root} 回合数不匹配")
    print(f"\n{variant}  {root.name}  目标接触阈值 > {threshold:g} N  跟踪采样 {hz/stride:g} Hz", flush=True)
    contacts(root / "task_diagnostics.jsonl", rows, threshold)
    energy(root / "energy_steps.csv", rows, hz)
    tracking(root / "tracking" / "tracking.jsonl", rows, stride)
    return [rows[i] for i in sorted(rows)], metadata


def report(rows: list[Row]) -> None:
    print(
        f"  有抓取证据 {sum(r['pickup'] for r in rows)}/{len(rows)}  成功 {sum(r['success'] for r in rows)}/{len(rows)}"
    )
    for stage in STAGES:
        ids = [r["id"] for r in rows if r["stage"] == stage]
        print(f"  {stage}  {len(ids)}  {ids}")
    valid = [r for r in rows if r["task_log_complete"]]
    for k, title in EVENTS.items():
        if not valid:
            print(f"  {title}  NA")
            continue
        print(
            f"  {title}  前10秒 {sum(r.get(k, math.inf) <= 10.0001 for r in valid)}/{len(valid)}"
            f"  全程 {sum(k in r for r in valid)}/{len(valid)}"
        )
    fail = [r for r in rows if not r["success"]]
    if fail:
        pooled = sum(r["energy_used_j"] for r in fail) / sum(r["elapsed_s"] for r in fail)
        print(f"  失败回合合计能量 / 合计时间  {pooled:.1f} W")


def value(group: list[Row], key: str) -> str:
    measurements = [x for r in group if (x := number(r.get(key))) is not None]
    return f"{median(measurements):.3f} (n={len(measurements)})" if measurements else "NA"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True, help="EE-Flight v2 结果目录")
    parser.add_argument("--new", type=Path, required=True, help="WholeBody v2 结果目录")
    parser.add_argument("--csv", type=Path, help="另存逐回合明细，新文件名")
    args = parser.parse_args()
    try:
        if args.old.resolve() == args.new.resolve():
            raise ValueError("需要两个不同的评测目录")
        if args.csv and args.csv.exists():
            raise FileExistsError(f"{args.csv} 已存在，请换新文件名")
        old, old_meta = read_run(args.old, "ee-flight")
        report(old)
        new, new_meta = read_run(args.new, "wholebody")
        report(new)
        for key in ("Seed", "Task", "Prompt", "Tracking sampling", "Battery model"):
            if old_meta.get(key) != new_meta.get(key):
                print(f"提示  两组 {key} 不同，请核对可比性")
        for key in ("release_force_threshold_n", "delivery_confirm_s", "pickup_rule"):
            if old_meta["Evaluation protocol"].get(key) != new_meta["Evaluation protocol"].get(key):
                print(f"提示  两组 {key} 不同，请核对可比性")
        print("\n逐回合指标的中位数  |  EE-Flight  |  WholeBody")
        for key, name in METRICS.items():
            print(f"{name}  |  {value(old, key)}  |  {value(new, key)}")
        print("前 10 秒可能已含抓取。仅在采样率相同时比较相邻记录变化量。跟踪采样可能漏掉短时推力峰值。")
        print("NA 表示缺失、窗口不足或未观测到事件。接触只统计目标柠檬。")
        print(
            "\nWholeBody ID | 前10秒旋翼 W | 臂爪 W | 推力越界 % | 首次双指 s | 抓取确认 s | 失败后段旋翼 W | 后段臂爪 W"
        )
        columns = (
            "rotor10_w",
            "arm10_w",
            "outside_pct",
            "first_both_s",
            "first_pickup_s",
            "post10_fail_rotor_w",
            "post10_fail_arm_w",
        )
        for r in new:
            cells = ["NA" if r.get(key) is None else f"{r[key]:.3f}" for key in columns]
            print(f'{r["id"]:2d}  |  ' + "  |  ".join(cells))
        if args.csv:
            keys = list(dict.fromkeys([*old[0], *EVENTS, *METRICS, "first_contact_step", "n_tracking10"]))
            with args.csv.open("x", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=keys)
                writer.writeheader()
                for r in old + new:
                    writer.writerow({key: "NA" if r.get(key) is None else r[key] for key in keys})
            print(f"已写入 {args.csv.resolve()}")
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        parser.exit(1, f"诊断失败  {exc}\n")


if __name__ == "__main__":
    main()
