# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Report an energy-budget evaluation and reject incomplete result bundles."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


def format_number(value: Any, *, scale: float = 1.0, digits: int = 2) -> str:
    """Format a measured value without treating missing observations as zero."""
    if value is None:
        return "NA"
    return f"{float(value) * scale:.{digits}f}"


def yes_no(value: Any) -> str:
    """Preserve the distinction between false and unrecorded predicates."""
    return "NA" if value is None else ("是" if value else "否")


def check_initializations(output_dir: Path, metadata: dict, rows: list, issues: list[str]) -> str:
    """Require one admitted reset per rollout, including any same-seed retries."""
    config = metadata["Evaluation protocol"]["initialization_check"]
    history: dict[int, list] = {}
    try:
        with (output_dir / "initialization.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                history.setdefault(item["rollout_idx"], []).append(item)
        if set(history) != {row["rollout_idx"] for row in rows}:
            issues.append("初始环境记录与正式回合编号不一致。")
        admitted = rejected = 0
        for idx, attempts in history.items():
            start = idx - idx % metadata["Num envs"]
            seed = metadata.get("Seed")
            expected_seed = attempts[0]["seed"] if seed is None else seed + start
            if len(attempts) > config["max_attempts"]:
                issues.append(f"回合 {idx} 的初始环境检查超出次数限制。")
            for number, record in enumerate(attempts, 1):
                if record["attempt"] != number or record["seed"] != expected_seed:
                    issues.append(f"回合 {idx} 的重试序号或环境种子不一致。")
                is_last = number == len(attempts)
                if type(record["accepted"]) is not bool or record["accepted"] != is_last:
                    issues.append(f"回合 {idx} 应仅接受最后一次初始环境检查。")
                if record["accepted"]:
                    admitted += 1
                    duration = record["duration_s"]
                    if (
                        record["passed"] is not True
                        or not math.isfinite(duration)
                        or duration + 1e-7 < config["duration_s"]
                    ):
                        issues.append(f"回合 {idx} 未完整通过初始环境检查。")
                else:
                    rejected += 1
    except (OSError, ValueError, TypeError, KeyError, ZeroDivisionError) as error:
        issues.append(f"无法核验初始环境记录 {error}")
        return "初始环境检查记录缺失或损坏。"
    return f"初始环境检查通过 {admitted} 个回合，另有 {rejected} 次未采用的初始化。预检能耗单独记录。"


def summarize(output_dir: Path) -> tuple[str, bool]:
    """Read saved summaries, check agreement, and return text plus completeness."""
    payload = json.loads((output_dir / "eval_summary.json").read_text(encoding="utf-8"))
    metadata = payload["metadata"]
    protocol = metadata.get("Evaluation protocol", {})
    if protocol.get("name") != "energy_budget":
        raise ValueError("此目录不是新的 energy_budget 评测；不要混用旧协议结果。")
    controlled = protocol.get("success") == "controlled_delivery_v3"
    pickup_required = protocol.get("grasp_history_requirement") is True
    energy_path = output_dir / "energy_summary.json"
    energy = json.loads(energy_path.read_text(encoding="utf-8")) if energy_path.exists() else {}
    rows = payload["rollouts"]
    complete = [row for row in rows if row.get("completed", True)]
    successful = [row for row in complete if row.get("success", False)]
    expected = metadata.get("Requested rollouts")
    exit_path = output_dir / "launcher_exit_code.txt"
    exit_code = int(exit_path.read_text(encoding="utf-8").strip()) if exit_path.exists() else None
    issues = []
    if payload.get("status") != "completed":
        issues.append(f"评测状态为 {payload.get('status')}：{payload.get('error')}")
    if len(complete) != expected or len(rows) != len(complete):
        issues.append("实际完成数与请求数不一致，或存在中断回合。")
    if exit_code != 0:
        issues.append("启动器退出码未确认为 0，请检查 launcher.log 和 launcher_exit_code.txt。")
    if energy.get("completed_trials") != len(complete) or energy.get("successful_trials") != len(successful):
        issues.append("能耗汇总与逐回合记录不一致，或 energy_summary.json 尚未生成。")
    for row in complete:
        battery = row.get("battery", {})
        score = battery.get("energy_score")
        fraction = battery.get("remaining_energy_fraction")
        expected_score = fraction if row.get("success") else 0.0
        if score is None or expected_score is None or not math.isclose(score, expected_score, abs_tol=1e-7):
            issues.append(f"回合 {row['rollout_idx']} 的能耗评分缺失或不一致。")
        evidence = row.get("terminal_task_diagnostics") or {}
        if controlled:
            delivered = (row.get("controlled_delivery") or {}).get("controlled")
            if (
                type(delivered) is not bool
                or evidence.get("controlled_delivery_confirmed") is not delivered
                or row.get("success") is not (delivered and not battery.get("depleted"))
            ):
                issues.append(f"回合 {row['rollout_idx']} 的受控投放判据与终止记录不符。")
        if row.get("success"):
            if not all(
                evidence.get(key)
                for key in ("terminal", "task_success", "lemon_in_bin", "lemon_released", "delivery_confirmed")
            ):
                issues.append(f"成功回合 {row['rollout_idx']} 缺少完整终止判据证据。")
            if pickup_required and not evidence.get("pickup_verified"):
                issues.append(f"回合 {row['rollout_idx']} 缺少盒外双指抓持及共同移动证据。")
            if battery.get("depleted") or evidence.get("battery_depleted"):
                issues.append(f"回合 {row['rollout_idx']} 同时记录成功和电量耗尽。")
        elif row.get("termination_reason") == "battery_depleted" and not battery.get("depleted"):
            issues.append(f"回合 {row['rollout_idx']} 的耗尽原因与电量记录不一致。")
    lines = [
        f"结果目录：{output_dir}",
        f"评测状态：{payload.get('status')}；启动器退出码：{exit_code if exit_code is not None else 'NA'}",
        f"模型：{metadata.get('Server metadata', {}).get('checkpoint', 'NA')}",
        (
            "协议 v3  验证持续抓持、盒口附近主动松爪和实际张开，再连续确认入盒与分离。"
            if controlled
            else (
                "协议 v2  先确认共同移动和盒外双指抓持，再连续确认入盒与分离。"
                if pickup_required
                else "旧协议  只确认入盒与分离，未要求抓取证据。"
            )
        ),
        f"请求回合：{expected}；完成回合：{len(complete)}；中断回合：{len(rows) - len(complete)}",
        (
            f"整体成功率：{len(successful)}/{len(complete)}"
            f" ({format_number(len(successful) / len(complete) if complete else None, scale=100)}%)"
        ),
        f"综合能耗评分：{format_number(energy.get('mean_energy_score'), scale=100)} / 100",
        f"成功回合平均剩余可用电量：{format_number(energy.get('mean_success_remaining_energy_fraction'), scale=100)}%",
        f"成功回合平均首次成功时间：{format_number(energy.get('mean_first_success_time_s'))} 仿真秒",
        f"每成功一次的总能耗成本：{format_number(energy.get('total_energy_per_success_j'))} J",
        f"结束原因：{dict(Counter(row.get('termination_reason', 'NA') for row in rows))}",
        "",
        "ID | 成功 | 结束原因 | 仿真秒 | 能耗Wh | 剩余电量% | 评分/100 | 抓取证据 | 盒内 | 已分离 | 确认秒",
    ]
    if controlled:
        lines[-1] += " | 受控投放 | 判定原因"
    if "initialization_check" in protocol:
        lines.insert(4, check_initializations(output_dir, metadata, rows, issues))
    for row in rows:
        battery = row.get("battery", {})
        evidence = row.get("terminal_task_diagnostics") or row.get("last_task_diagnostics") or {}
        values = [
            str(row["rollout_idx"]),
            yes_no(row.get("success")),
            row.get("termination_reason", "NA"),
            format_number(battery.get("elapsed_s")),
            format_number(battery.get("energy_used_wh")),
            format_number(battery.get("soc_percent")),
            format_number(battery.get("energy_score"), scale=100),
            yes_no(evidence.get("pickup_verified")),
            yes_no(evidence.get("lemon_in_bin")),
            yes_no(evidence.get("lemon_released")),
            format_number(evidence.get("delivery_confirm_elapsed_s")),
        ]
        if controlled:
            delivery = row.get("controlled_delivery") or {}
            values.extend([yes_no(delivery.get("controlled")), delivery.get("reason", "NA")])
        lines.append(" | ".join(values))
    lines.extend([
        "",
        "NA 表示未记录。失败得分为 0，表中剩余电量仍为真实记录值。",
        "能耗按仿真时间计算，不包含模型服务等待的墙钟时间；属于未实机标定的能耗代理。",
    ])
    if issues:
        lines.append("[未通过完整性检查]")
        lines.extend("- " + issue for issue in issues)
    else:
        lines.append("[完整性检查通过] 仍需对照正式回合视频确认抓持、入盒和分离判据。")
    return "\n".join(lines) + "\n", not issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    report, valid = summarize(output_dir)
    print(report, end="")
    (output_dir / "energy_report.txt").write_text(report, encoding="utf-8")
    return 0 if valid else 3


if __name__ == "__main__":
    raise SystemExit(main())
