# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Read-only audit of completed single-environment energy-budget trials."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def audit(root: Path) -> None:
    payload = json.loads((root / "eval_summary.json").read_text(encoding="utf-8"))
    metadata = payload["metadata"]
    protocol = metadata["Evaluation protocol"]
    if protocol["name"] != "energy_budget" or metadata.get("Num envs", 1) != 1:
        raise ValueError("仅支持单环境能量预算评测。")
    threshold = float(protocol["release_force_threshold_n"])
    confirm = float(protocol["delivery_confirm_s"])
    rows = {r["rollout_idx"]: r for r in payload["rollouts"] if r.get("completed", True)}
    if not rows or len(rows) != metadata["Requested rollouts"] or payload["status"] != "completed":
        raise ValueError("仅对完整评测计算复核结果。")
    states = {i: {"step": 0, "last": -1.0, "terminal": False} for i in rows}
    with (root / "task_diagnostics.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            i = r["rollout_idx"]
            s = states[i]
            t = float(r["time_s"])
            if s["terminal"] or r["timestep"] != s["step"] + 1 or not math.isfinite(t) or t <= s["last"]:
                raise ValueError(f"回合 {i} 日志不连续或终止后仍有记录。")
            s.update(step=r["timestep"], last=t, terminal=r["terminal"])
            left, right = r["gripper_contact_force_n"]
            if not all(math.isfinite(v) and v >= 0 for v in (left, right)):
                raise ValueError(f"回合 {i} 接触力无效。")
            if max(left, right) > threshold:
                s.setdefault("touch", t)
            if "touch" not in s and r["pose_valid"]:
                z = r["lemon_pos_w"][2]
                if s.setdefault("initial_z", z) - z > 0.05:
                    s.setdefault("fall", t)
            if r["lemon_in_bin"]:
                s.setdefault("bin", t)
            if r["lemon_grasped_and_detached"] and r["pose_valid"] and not r["lemon_in_bin"]:
                if min(left, right) > threshold:
                    s.setdefault("pickup", t)
            if "pickup" in s and r["lemon_in_bin"] and r["lemon_released"]:
                s.setdefault("start", t)
            else:
                s.pop("start", None)
            if r["terminal"]:
                if bool(r["task_success"]) != bool(rows[i]["success"]):
                    raise ValueError(f"回合 {i} 日志与汇总不一致。")
                s["verified"] = (
                    r["delivery_confirmed"] and "start" in s and t - s["start"] >= confirm - 1e-5
                )

    print("ID | 首次接触 | 抓取证据 | 首次入盒 | 接触前下落超5cm | 复核结果（时间单位为秒）")
    rejected, review, accepted = [], [], []
    for i, s in sorted(states.items()):
        if not s["terminal"]:
            raise ValueError(f"回合 {i} 缺少终止记录。")
        if "fall" in s:
            review.append(i)
        result = "原失败"
        if rows[i]["success"]:
            if s["verified"]:
                result = "有抓取与交付证据"
                accepted.append(i)
            else:
                result = "原成功缺少完整证据"
                rejected.append(i)
        fields = [f"{s[k]:.3f}" if k in s else "--" for k in ("touch", "pickup", "bin", "fall")]
        print(i, *fields, result, sep=" | ")
    print("原成功中未通过复核的回合", rejected)
    print("接触前下落超过 5 cm，建议检查初始化或意外碰撞", review)
    print(f"原轨迹中有完整证据的成功数 {len(accepted)}/{len(rows)} ({len(accepted)/len(rows):.2%})")
    print("下落提示仅用于筛查。旧成功触发提前终止，无法推断其后动作、能耗或新版最终成功率。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    audit(parser.parse_args().root)
