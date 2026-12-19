# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Validate paired B0-B3 replay logs and compare the first physics step of each target."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from wb_b_plans import CHUNK, HZ, STRIDE, VARIANTS, make_plans

_STEPS = 3 * HZ
_KEYS = ("episode", "seed", "variant")
_COMMAND = tuple(f"cmd_{j}" for j in range(12))
_TRACE = ("step", "time_s", "phase", "rotor_w", "dv_m_s", *_COMMAND)
_SUMMARY = (
    "rotor_first_w",
    "rotor_rest_w",
    "rotor_mean_w",
    "dv_first_m_s",
    "dv_rest_m_s",
    "dv_p95_m_s",
    "base_tracking_p95_mm",
    "base_angular_dv_p95_rad_s",
    "joint_dv_p95_rad_s",
    "ee_dv_p95_m_s",
)
_Key = tuple[int, int, str]


def _read(path: Path, required: tuple[str, ...]) -> dict[_Key, np.ndarray]:
    """Preserve within-run order, so that repeated, missing or reordered steps are detectable."""
    rows: dict[_Key, list[list[float]]] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not set((*_KEYS, *required)).issubset(fields):
            raise ValueError(f"Missing or duplicated columns in {path}")
        extra = set(fields) - set(required) - set(_KEYS)
        for row in reader:
            if None in row or None in row.values() or row["variant"] not in VARIANTS:
                raise ValueError(f"Invalid row {reader.line_num} in {path}")
            if any(not math.isfinite(float(row[name])) for name in extra):
                raise ValueError(f"Nonfinite telemetry at row {reader.line_num} in {path}")
            key = int(row["episode"]), int(row["seed"]), row["variant"]
            rows.setdefault(key, []).append([float(row[name]) for name in required])
    if not rows:
        raise ValueError(f"Empty log: {path}")
    return {key: np.array(values) for key, values in rows.items()}


def _phase_rows(key: _Key, trace: np.ndarray, summary: np.ndarray) -> list[dict]:
    if trace.shape[0] != _STEPS or summary.shape[0] != 1:
        raise ValueError(f"Expected {_STEPS} physics steps and one summary for {key}")
    if not np.isfinite(trace).all() or not np.isfinite(summary).all() or (summary < 0).any():
        raise ValueError(f"Invalid telemetry or summary for {key}")
    step, time_s, phase, watts, dv = trace[:, :5].T
    index = np.arange(_STEPS)
    if (
        not np.array_equal(step, index + 1)
        or not np.array_equal(phase, index % STRIDE + 1)
        or not np.allclose(time_s, step / HZ, rtol=0, atol=1e-6)
        or (watts < 0).any()
        or (dv < 0).any()
    ):
        raise ValueError(f"Invalid sampling or negative metrics for {key}")
    first = phase == 1
    checks = [
        watts[first].mean(),
        watts[~first].mean(),
        watts.mean(),
        dv[first].mean(),
        dv[~first].mean(),
        np.percentile(dv, 95),
    ]
    if not np.allclose(summary[0, :6], checks, rtol=1e-6, atol=1e-9):
        raise ValueError(f"Summary disagrees with trace for {key}")

    target = index // STRIDE
    # Separate both first targets after each plan switch from the remainder of that plan.
    masks = {
        "start": first & (target < 2),
        "replan": first & (target >= CHUNK) & (target % CHUNK < 2),
        "interior": first & (target % CHUNK >= 2),
        "rest": ~first,
    }
    # Second differences end at step 3 and later. No fabricated zero or reset at plan boundaries.
    # csv stores the shortest float32 representation of each commanded value.
    positions = trace[:, 5:].astype(np.float32).astype(np.float64)
    dcmd = np.diff(positions, n=2, axis=0) * HZ
    base = np.linalg.norm(dcmd[:, :3], axis=1) * 1000
    arm = np.linalg.norm(dcmd[:, 7:11], axis=1)
    return [
        dict(
            zip(_KEYS, key, strict=True),
            phase=name,
            steps=int(mask.sum()),
            rotor_mean_w=float(watts[mask].mean()),
            rotor_energy_j=float(watts[mask].sum() / HZ),
            measured_dv_mean_mm_s=float(dv[mask].mean() * 1000),
            cmd_steps=int(mask[2:].sum()),
            cmd_dv_mean_mm_s=float(base[mask[2:]].mean()),
            joint_cmd_dv_mean_rad_s=float(arm[mask[2:]].mean()),
        )
        for name, mask in masks.items()
    ]


def _validate_commands(plans: dict[str, np.ndarray]) -> None:
    """The frozen target knots and all non-treatment channels must be identical."""
    # Match at the original float32 precision after the CSV round trip.
    expected = make_plans(plans["B0"].astype(np.float32))
    for name, cmd in plans.items():
        if not np.array_equal(cmd.astype(np.float32), expected[name]):
            raise ValueError(f"Unmatched target knots, channels or interpolation for {name}")


def _paired(summaries: dict, scenes: set) -> dict:
    """Subtract within each seed before reducing. Negative means lower, in original physical units."""
    pairs = {}
    for variant in VARIANTS[1:]:
        delta = np.stack(
            [summaries[ep, seed, variant][0] - summaries[ep, seed, "B0"][0] for ep, seed in sorted(scenes)]
        )
        pairs[variant] = {
            "median_delta": dict(zip(_SUMMARY, np.median(delta, axis=0).tolist(), strict=True)),
            "lower_count": dict(zip(_SUMMARY, (delta < 0).sum(axis=0).tolist(), strict=True)),
        }
    return pairs


def report(output: Path) -> None:
    """Check all runs before writing phase means and across-scene medians."""
    traces = _read(output / "trace.csv", _TRACE)
    summaries = _read(output / "summary.csv", _SUMMARY)
    scenes = {(episode, seed) for episode, seed, _ in traces}
    expected = {(episode, seed, variant) for episode, seed in scenes for variant in VARIANTS}
    if traces.keys() != expected or summaries.keys() != expected or len({ep for ep, _ in scenes}) != len(scenes):
        raise ValueError("Expected paired B0-B3 traces and summaries with one seed per episode")
    phases = []
    for episode, seed in sorted(scenes):
        plans = {}
        for variant in VARIANTS:
            key = (episode, seed, variant)
            phases.extend(_phase_rows(key, traces[key], summaries[key]))
            plans[variant] = traces[key][:, 5:]
        _validate_commands(plans)

    medians = {}
    for variant in VARIANTS:
        values = [summaries[ep, seed, variant][0] for ep, seed in scenes]
        m = dict(zip(_SUMMARY, np.median(values, axis=0).tolist(), strict=True))
        for phase in ("start", "replan", "interior", "rest"):
            watts = [row["rotor_mean_w"] for row in phases if row["variant"] == variant and row["phase"] == phase]
            m[f"phase_{phase}_w"] = float(np.median(watts))
        medians[variant] = m
    with (output / "phases.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(phases[0]))
        writer.writeheader()
        writer.writerows(phases)
    paired = _paired(summaries, scenes)
    payload = {"scene_count": len(scenes), "median": medians, "paired_vs_B0": paired}
    (output / "medians.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"前 3 秒，{len(scenes)} 个场景的中位数。旋翼功率为仿真估计，单位 W。")
    print("起始与重规划各取块内前两个目标的首步，块内取其余目标首步，段内取每个目标的第 2～6 步。")
    print("组别 | 起始 | 重规划 | 块内 | 段内 | 全程均值 | 机体Δv mm/s | 末端Δv mm/s | 关节Δω rad/s | 基座跟踪误差 mm")
    for name, m in medians.items():
        print(
            f"{name} | {m['phase_start_w']:.1f} | {m['phase_replan_w']:.1f} | {m['phase_interior_w']:.1f}"
            f" | {m['phase_rest_w']:.1f} | {m['rotor_mean_w']:.1f} | {1000*m['dv_p95_m_s']:.2f}"
            f" | {1000*m['ee_dv_p95_m_s']:.2f} | {m['joint_dv_p95_rad_s']:.4f} | {m['base_tracking_p95_mm']:.2f}"
        )
    print("速度变化和跟踪误差均先取场景内 P95。固定指令回放不计采摘成功率。")
    print("同场景相对 B0 的差值中位数，负数表示降低。括号内为降低的场景数。")
    for variant, comparison in paired.items():
        d, n = comparison["median_delta"], comparison["lower_count"]
        print(
            f"{variant} | 平均功率 {d['rotor_mean_w']:+.1f} W ({n['rotor_mean_w']}/{len(scenes)})"
            f" | 末端Δv {d['ee_dv_p95_m_s']*1000:+.2f} mm/s ({n['ee_dv_p95_m_s']}/{len(scenes)})"
            f" | 基座跟踪误差 {d['base_tracking_p95_mm']:+.2f} mm"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="B0-B3 output directory containing trace.csv and summary.csv")
    report(parser.parse_args().output)
