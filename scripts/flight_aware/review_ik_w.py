# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Review a completed W0–W4 v2 pilot without changing its results or estimating new energy scores."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import tarfile
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import TextIO

from controlled_delivery import PROTOCOL, ControlledDelivery

GROUPS = ("W0", "W1", "W2", "W3", "W4")
HZ, STRIDE, CHUNK = 120, 6, 25
LABELS = {
    "v2_failure": "原失败",
    "confirmed_slip": "视频确认滑落入盒",
    "missing_diagnostics": "缺逐步日志，待复核",
    "supported": "旧轨迹支持受控投放",
    "unverified": "旧轨迹未证实受控投放",
}
NOTES = (
    "按 v2 终止时刻复核。旧成功会提前终止，无法推断继续执行后的结果、成功率或能耗。",
    "有逐步日志时，使用 120 Hz 传感器记录，按每 6 步线性插值近似还原 20 Hz 夹爪目标间的指令。",
    "每次重规划沿用上一段末指令。仅初始指令未知，首 6 步用首个目标近似。",
    (
        "抓持后，20 Hz 目标由负转为非负记一次正向过零，反向过零记一次回闭。目标未过零也可能张开，"
        "次数和终帧开度只用于定位视频。"
    ),
    "视频确认的滑落单独标注。没有逐步日志的其余原成功回合保留待复核状态。",
)


def _trial(record: dict, trace: Iterator[dict], log: TextIO | None, group: str, index: int, slips: set[str]) -> dict:
    seed = 2300 + index
    key = f"{group}:{seed}"
    steps, success = record["executed_steps"], record["success"]
    ik, last = record["ik_w"], record["terminal_task_diagnostics"]
    pickup = ik["first_pickup_s"]
    if not (
        record["rollout_idx"] == last["rollout_idx"] == index
        and ik["variant"] == group
        and ik["seed"] == seed
        and steps == last["timestep"] > 0
        and math.isclose(last["time_s"], steps / HZ, rel_tol=1e-6, abs_tol=1e-6)
        and record["completed"] is True
        and last["terminal"] is True
        and type(success) is bool
        and record["termination_reason"] == ("success" if success else "battery_depleted")
        and last["battery_depleted"] is (not success)
        and last["pickup_verified"] is (pickup is not None)
        and (pickup is None or 0 < pickup <= last["time_s"])
        and (not success or (last["task_success"] and last["pickup_verified"] and last["delivery_confirmed"]))
    ):
        raise ValueError(f"{key} 的回合编号、时长或终止记录无效")
    if key in slips and not success:
        raise ValueError(f"{key} 并非 v2 成功，不能标记为误计成功的滑落")

    # Match each [start_step, end_step) target window with its 1-based post-action samples.
    metric = ControlledDelivery()
    previous = first_open = replan_s = None
    openings = reclosures = 0
    drop = 0.0
    for start in range(0, steps, STRIDE):
        end = min(start + STRIDE, steps)
        target = next(trace, None)
        if not (
            target
            and target["variant"] == group
            and int(target["seed"]) == seed
            and int(target["start_step"]) == start
            and int(target["end_step"]) == end
            and math.isfinite(float(target["gripper_cmd"]))
        ):
            raise ValueError(f"{key} 第 {start} 步指令窗口不完整")
        command = float(target["gripper_cmd"])
        if pickup is not None and start >= round(pickup * HZ) and previous is not None:
            if previous < 0 <= command:
                openings += 1
                if first_open is None:
                    first_open = start / HZ
            if openings and previous >= 0 > command:
                reclosures += 1
            if start % (STRIDE * CHUNK) == 0 and previous - command > drop:
                drop, replan_s = previous - command, start / HZ
        if log is not None:
            # Mirror interpolate_absolute_action_for_execution. The final window
            # can be truncated by v2 termination, but its ramp still spans 6 steps.
            anchor = command if previous is None else previous
            for step in range(start + 1, end + 1):
                line = next(log, None)
                frame = json.loads(line) if line else {}
                if not (
                    frame.get("rollout_idx") == index
                    and frame["env_index"] == 0
                    and frame["timestep"] == step
                    and math.isclose(frame["time_s"], step / HZ, rel_tol=1e-6, abs_tol=1e-6)
                    and frame["terminal"] is (step == steps)
                    and (step != steps or frame == last)
                    and frame["pickup_verified"] is (pickup is not None and step >= round(pickup * HZ))
                ):
                    raise ValueError(f"{key} 第 {step} 步传感器记录缺失或不匹配")
                metric.update(frame, anchor + (command - anchor) * ((step - start) / STRIDE))
        previous = command

    replay = metric.summary() if log is not None else None
    if not success:
        status = "v2_failure"
    elif key in slips:
        status = "confirmed_slip"
    elif replay is None:
        status = "missing_diagnostics"
    else:
        status = "supported" if replay["controlled"] else "unverified"
    event = (replay or {}).get("last_release") or {}
    return dict(
        variant=group,
        seed=seed,
        rollout_idx=index,
        v2_success=success,
        review=status,
        label=LABELS[status],
        pickup_s=pickup,
        end_s=last["time_s"],
        final_width_mm=last["gripper_width_m"] * 1000,
        first_open_s=first_open,
        open_crossings=openings if pickup else None,
        reclosures=reclosures if pickup else None,
        max_replan_drop=drop if replan_s is not None else None,
        replan_s=replan_s,
        proxy_status=replay["status"] if replay else None,
        release_s=replay["release_s"] if replay else None,
        reason=replay["reason"] if replay else None,
        release_in_zone=event.get("in_zone"),
        command_rise=event.get("command_rise"),
        width_rise_mm=event["width_rise_m"] * 1000 if event else None,
        replay=replay,
    )


def _group(source: Path, archive: tarfile.TarFile | None, group: str, slips: set[str]) -> list[dict]:
    with ExitStack() as stack:

        def read(name: str) -> TextIO:
            # Never follow paths from eval_summary.json or extract the supplied archive to disk.
            path = f"{group}/{name}"
            if archive is None:
                return stack.enter_context((source / path).open(encoding="utf-8-sig"))
            matches = [m for m in archive.getmembers() if m.name == path]
            if not matches:
                raise FileNotFoundError(path)
            if len(matches) != 1 or not matches[0].isfile():
                raise ValueError(f"压缩包成员重复或类型错误 {path}")
            return stack.enter_context(io.TextIOWrapper(archive.extractfile(matches[0]), encoding="utf-8-sig"))

        data = json.load(read("eval_summary.json"))
        meta = data["metadata"]
        protocol = meta["Evaluation protocol"]
        if not (
            data["status"] == "completed"
            and meta["IK W"]["variant"] == group
            and meta["Action semantics"] == "ee_absolute"
            and meta["Num envs"] == 1
            and meta["Seed"] == 2300
            and meta["Requested rollouts"] == len(data["rollouts"]) == 5
            and meta["Eval overrides"]
            == dict(action_execution_stride=STRIDE, policy_target_hz=20, n_action_steps=CHUNK)
            and protocol["success"] == "verified_pickup_then_lemon_inside_bin_and_released"
            and protocol["pickup_rule"] == "outside_bin_bilateral_after_co_motion_v2"
            and protocol["delivery_confirm_s"] == 0.3
            and protocol["release_force_threshold_n"] == 0.05
        ):
            raise ValueError(f"{group} 需为完整的 v2 试验，种子 2300 至 2304")
        trace = csv.DictReader(read("ik_weights.csv"))
        try:
            log = read("task_diagnostics.jsonl")
        except FileNotFoundError:
            log = None
        ordered = sorted(data["rollouts"], key=lambda r: r["rollout_idx"])
        rows = [_trial(record, trace, log, group, i, slips) for i, record in enumerate(ordered)]
        if next(trace, None) is not None or (log and next(log, None) is not None):
            raise ValueError(f"{group} 终止后仍有记录")
        return rows


def review(source: Path, output: Path, confirmed_slips: list[str]) -> dict:
    """Write only to a new directory after all present logs pass consistency checks."""
    if output.exists():
        raise FileExistsError(output)
    slips = set(confirmed_slips)
    valid = {f"{g}:{seed}" for g in GROUPS for seed in range(2300, 2305)}
    if not slips <= valid or len(slips) != len(confirmed_slips):
        raise ValueError("--confirmed-slip 需为不重复的组名及种子，例如 W2:2300")
    groups, trials = {}, []
    with ExitStack() as stack:
        archive = None if source.is_dir() else stack.enter_context(tarfile.open(source, "r:gz"))
        for group in GROUPS:
            rows = _group(source, archive, group, slips)
            groups[group] = {status: sum(row["review"] == status for row in rows) for status in LABELS}
            trials.extend(rows)
    disagreements = [
        f"{r['variant']}:{r['seed']}"
        for r in trials
        if r["review"] == "confirmed_slip" and r["replay"] and r["replay"]["controlled"]
    ]
    result = dict(
        video_disagreements=disagreements,
        count=len(trials),
        full_logs=all(r["replay"] is not None for r in trials),
        confirmed_slips=sorted(slips),
        notes=NOTES,
        protocol=PROTOCOL,
        groups=groups,
        trials=trials,
    )
    text = ["W0～W4 旧轨迹复核", *NOTES, "", "组别 | " + " | ".join(LABELS.values())]
    for group, counts in groups.items():
        text.append(" | ".join([group, *map(str, counts.values())]))
    text.extend(["", "组别 | 种子 | ID | 抓持秒 | 结束秒 | 终帧开度 mm | 正向过零/回闭次数 | 复核结果 | 逐步复核代码"])
    for r in trials:
        counts = f"{r['open_crossings']}/{r['reclosures']}" if r["pickup_s"] else "--"
        pickup = f"{r['pickup_s']:.2f}" if r["pickup_s"] else "--"
        text.append(
            f"{r['variant']} | {r['seed']} | {r['rollout_idx']} | {pickup} | {r['end_s']:.2f} | "
            f"{r['final_width_mm']:.1f} | {counts} | {r['label']} | {r['proxy_status'] or '--'}"
        )
    if disagreements:
        text.append("视频确认滑落但重放通过，请复查判据与插值误差 " + ", ".join(disagreements))
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    output.mkdir(parents=True)
    (output / "review.json").write_text(payload + "\n", encoding="utf-8")
    (output / "review.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    with (output / "review.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[k for k in trials[0] if k != "replay"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trials)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="v2 结果总目录或 ik_w_results.tar.gz")
    parser.add_argument("--confirmed-slip", action="append", default=[], metavar="GROUP:SEED")
    parser.add_argument("--output", type=Path, required=True, help="新的复核目录")
    args = parser.parse_args()
    result = review(args.input, args.output, args.confirmed_slip)
    print((args.output / "review.txt").read_text(encoding="utf-8"))
    print(f"REVIEWED={result['count']}\nFULL_LOGS={int(result['full_logs'])}\nREVIEW_DIR={args.output.resolve()}")
