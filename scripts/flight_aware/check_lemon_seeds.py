#!/usr/bin/env python3
# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Compare lemon suspension on clean simulator starts and repeated resets."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
_WORKER = Path(__file__).resolve().with_name("probe_lemon_initialization.py")
_POSITION_TOLERANCE_M = 0.005


def _number(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _position(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 3 and all(_number(v) for v in value)


def reference_positions(root: Path, seeds: list[int]) -> dict[int, list[float]]:
    """Use step 1 of each requested rollout as a position proxy for the archived scene."""
    metadata = json.loads((root / "eval_summary.json").read_text(encoding="utf-8"))["metadata"]
    base = metadata["Seed"]
    if type(base) is not int or metadata.get("Num envs") != 1:
        raise ValueError("需要带整数环境种子的单环境参考评测。")
    wanted = {seed - base: seed for seed in seeds}
    positions = {}
    with (root / "task_diagnostics.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            idx = row["rollout_idx"]
            if idx not in wanted:
                continue
            xyz = row["lemon_pos_w"]
            if row["timestep"] != 1 or row.get("env_index", 0) != 0 or not row.get("pose_valid") or not _position(xyz):
                raise ValueError(f"参考回合 {idx} 缺少有效首步坐标。")
            positions[wanted.pop(idx)] = xyz
            if not wanted:
                break
    if wanted:
        raise ValueError(f"参考评测中未找到种子 {sorted(wanted.values())}")
    return positions


def read_probe(path: Path, requested: list[int], references: dict[int, list[float]], rows: list[dict]) -> None:
    """Retain complete records from a partial worker output in their original order."""
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            result = json.loads(line)
            if i >= len(requested) or type(result["seed"]) is not int or result["seed"] != requested[i]:
                raise ValueError(f"第 {i + 1} 条种子顺序不符。")
            seed = requested[i]
            xyz = result["initial_xyz_m"]
            drop = result["max_drop_m"]
            first = result["first_drop_s"]
            reason = result["reason"]
            if not isinstance(result["passed"], bool) or (reason is not None and not isinstance(reason, str)):
                raise ValueError(f"种子 {seed} 的判定格式异常。")
            if (xyz is not None and not _position(xyz)) or (drop is not None and not _number(drop)):
                raise ValueError(f"种子 {seed} 的初始位置或下落量无效。")
            if first is not None and (not _number(first) or first < 0):
                raise ValueError(f"种子 {seed} 的下落时间无效。")
            if result["passed"] and (xyz is None or drop is None):
                raise ValueError(f"种子 {seed} 缺失初始坐标或下落量，不能判定通过。")
            delta = math.dist(xyz, references[seed]) if seed in references and xyz is not None else None
            rows.append(
                {
                    **result,
                    "position_error_m": delta,
                    "position_match": delta <= _POSITION_TOLERANCE_M if delta is not None else None,
                }
            )
    if len(rows) != len(requested):
        raise ValueError(f"仅收到 {len(rows)}/{len(requested)} 条记录。")


def save_summary(folder: Path, report: dict) -> None:
    """Separate cold starts, first scene of a sequence, and subsequent in-process resets."""
    counts = {}
    for worker in report["workers"]:
        for i, row in enumerate(worker["observations"]):
            start = worker["mode"]
            if start == "sequence":
                start = "reset" if i else "sequence_start"
            group = counts.setdefault((start, row["seed"]), Counter())
            group["passed" if row["passed"] else "failed"] += 1
            if row["first_drop_s"] is not None:
                group["drops"] += 1
            if row["position_match"] is True:
                group["matched"] += 1
                group["matched_drops"] += int(row["first_drop_s"] is not None)
                if row.get("drop_before_contact") is True:
                    group["matched_precontact_drops"] += 1
            elif row["position_match"] is False:
                group["mismatched"] += 1
            else:
                group["unverified"] += 1
    fields = (
        "passed",
        "failed",
        "drops",
        "matched",
        "matched_drops",
        "matched_precontact_drops",
        "mismatched",
        "unverified",
    )
    report["counts"] = [
        {"start": start, "seed": seed, **{k: group[k] for k in fields}} for (start, seed), group in counts.items()
    ]
    temporary = folder / ".summary.tmp"
    temporary.write_text(json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(folder / "summary.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="柠檬初始悬挂检查，独立启动与连续重置对照")
    parser.add_argument("--seeds", nargs="+", type=int, default=[2025, 2029])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--mode", choices=("fresh", "sequence", "both"), default="both")
    parser.add_argument("--reference-results", type=Path, help="原始单环境能量评测目录")
    parser.add_argument("--output-root", type=Path, default=_ROOT / "results")
    args = parser.parse_args(argv)
    if args.repeats < 1 or min(args.seeds) < 0:
        parser.error("重复次数必须为正，种子必须非负。")
    reference = args.reference_results.expanduser().resolve() if args.reference_results else None
    try:
        references = reference_positions(reference, args.seeds) if reference else {}
    except (KeyError, TypeError, OSError, ValueError) as exc:
        parser.error(f"无法核对参考位置，{exc}")
    parent = args.output_root.expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="lemon-seeds-", dir=parent))
    print(f"RESULT_DIR={folder}", flush=True)
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        JAX_PLATFORMS="cpu",
        AMBENCH_GRIPPER_CONTACTS="1",
        AMBENCH_LEMON_CONTACT_MODEL="compliant",
        AMBENCH_LEMON_CONTACT_STIFFNESS="2000",
        AMBENCH_LEMON_CONTACT_DAMPING="10",
    )
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    schedule = []
    if args.mode != "sequence":
        schedule.extend(("fresh", [seed]) for seed in args.seeds * args.repeats)
    if args.mode != "fresh":
        schedule.append(("sequence", args.seeds * args.repeats))
    report = {
        "status": "running",
        "commit": commit,
        "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
        "reference": str(reference) if reference else None,
        "reference_first_step_xyz_m": references,
        "position_tolerance_m": _POSITION_TOLERANCE_M,
        "mode": args.mode,
        "seeds": args.seeds,
        "repeats": args.repeats,
        "requested": sum(len(seeds) for _, seeds in schedule),
        "workers": [],
    }
    for n, (mode, seeds) in enumerate(schedule, 1):
        prefix = folder / f"{n:03d}-{mode}"
        log = prefix.with_suffix(".log")
        output = prefix.with_suffix(".jsonl")
        cmd = [
            sys.executable,
            "-u",
            str(_WORKER),
            "--seeds",
            *map(str, seeds),
            "--output",
            str(output),
            "--device",
            "cuda:0",
            "--headless",
            "--enable_cameras",
        ]
        worker = {"mode": mode, "seeds": seeds, "log": log.name, "data": output.name, "observations": []}
        report["workers"].append(worker)
        save_summary(folder, report)
        print(f"[{n}/{len(schedule)}] {mode} {seeds}  {log.name}", flush=True)
        try:
            with log.open("x", encoding="utf-8") as stream:
                run = subprocess.run(cmd, cwd=_ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
            worker["exit_code"] = run.returncode
            read_probe(output, seeds, references, worker["observations"])
            if run.returncode:
                raise ValueError(f"仿真进程退出码 {run.returncode}")
        except (OSError, ValueError, KeyError, TypeError, KeyboardInterrupt) as exc:
            report["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "incomplete"
            worker["error"] = str(exc) or type(exc).__name__
            save_summary(folder, report)
            print(f"[STOP] {worker['error']}，请检查 {log}", file=sys.stderr)
            return 130 if isinstance(exc, KeyboardInterrupt) else 1
        save_summary(folder, report)

    report["status"] = "completed"
    save_summary(folder, report)
    print("启动方式 | 种子 | 通过 | 未通过 | 下落 | 位置匹配 | 匹配且下落 | 匹配且接触前下落 | 位置不符 | 未核对")
    for counts in report["counts"]:
        print(" | ".join(map(str, counts.values())))
    print("位置匹配仅指柠檬初始位置与参考首步距离不超过 5 mm，不能单独证明场景完全一致。")
    print(f"SUMMARY={folder / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
