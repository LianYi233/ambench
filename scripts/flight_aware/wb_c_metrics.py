# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compare complete 120 Hz windows in the three-second closed-loop C0-C3 runs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from prepare_joint_data import require, write_json
from wb_b import HZ, SEEDS
from wb_b_metrics import _KEYS, _SUMMARY, _TRACE, _phase_rows
from wb_c_plans import VARIANTS

_VECTORS = tuple(f"{field}_{i}" for field in ("base_lin_vel", "ee_pos", "lemon_pos") for i in range(3))
_SLOW_MM_S = 50  # Descriptive threshold only. A low-speed sample need not indicate a stall.


def report(output: Path) -> None:
    """Validate the complete paired design, allowing predictions to diverge after feedback."""
    traces = _read(output / "trace.csv", _TRACE + _VECTORS)
    summaries = _read(output / "summary.csv", _SUMMARY)
    expected = [(ep, seed, v) for ep, seed in enumerate(SEEDS) for v in VARIANTS]
    require(set(expected) == traces.keys() == summaries.keys(), "Expected all paired C0-C3 traces and summaries")
    windows, scenes = [], []
    for key in expected:
        trace, summary = traces[key], summaries[key]
        # Reuse the common step, timing, power and delta-v checks. Do not require frozen commands.
        _phase_rows(key, trace[:, : len(_TRACE)], summary)
        step, watts, dv = trace[:, 0], trace[:, 3], trace[:, 4] * 1000
        velocity, ee, lemon = np.split(trace[:, len(_TRACE) :], 3, axis=1)
        speed = np.linalg.norm(velocity, axis=1) * 1000
        # Each seam includes one target before the switch and the next two targets.
        start = step <= 12
        first, second = (145 <= step) & (step <= 162), (295 <= step) & (step <= 312)
        seam = first | second
        masks = dict(start=start, seam_1=first, seam_2=second, rest=~(start | seam))
        tag = dict(zip(_KEYS, key, strict=True))
        metrics = dict(zip(_SUMMARY, summary[0].tolist(), strict=True))
        for name, mask in masks.items():
            energy = float(watts[mask].sum() / HZ)
            metrics[f"{name}_energy_j"] = energy
            windows.append(
                dict(
                    tag,
                    window=name,
                    steps=int(mask.sum()),
                    rotor_energy_j=energy,
                    rotor_peak_w=float(watts[mask].max()),
                    base_dv_rms_mm_s=float(np.sqrt(np.mean(dv[mask] ** 2))),
                    base_dv_peak_mm_s=float(dv[mask].max()),
                    base_speed_min_mm_s=float(speed[mask].min()),
                    base_speed_rms_mm_s=float(np.sqrt(np.mean(speed[mask] ** 2))),
                    base_speed_max_mm_s=float(speed[mask].max()),
                    base_slow_ms=float((speed[mask] < _SLOW_MM_S).sum() * 1000 / HZ),
                )
            )
        metrics.update(
            rotor_energy_j=float(watts.sum() / HZ),
            seam_energy_j=float(watts[seam].sum() / HZ),
            seam_base_slow_ms=float((speed[seam] < _SLOW_MM_S).sum() * 1000 / HZ),
            seam_base_dv_rms_mm_s=float(np.sqrt(np.mean(dv[seam] ** 2))),
            seam_base_dv_peak_mm_s=float(dv[seam].max()),
            ee_end_distance_mm=float(np.linalg.norm(ee[-1] - lemon[-1]) * 1000),
            # The reset position is absent. Sum the 359 observed displacements only.
            ee_path_mm=float(np.linalg.norm(np.diff(ee, axis=0), axis=1).sum() * 1000),
        )
        scenes.append(dict(tag, metrics=metrics))

    fields = tuple(scenes[0]["metrics"])
    medians, paired = {}, {}
    groups = {
        v: np.array([[r["metrics"][field] for field in fields] for r in scenes if r["variant"] == v]) for v in VARIANTS
    }
    for variant, values in groups.items():
        medians[variant] = dict(zip(fields, np.median(values, axis=0).tolist(), strict=True))
        if variant == "C0":
            continue
        delta = values - groups["C0"]
        paired[variant] = dict(
            median_delta=dict(zip(fields, np.median(delta, axis=0).tolist(), strict=True)),
            lower_count=dict(zip(fields, (delta < 0).sum(axis=0).tolist(), strict=True)),
        )
    with (output / "windows.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(windows[0]))
        writer.writeheader()
        writer.writerows(windows)
    write_json(
        output / "medians.json",
        dict(
            scene_count=len(SEEDS), slow_threshold_mm_s=_SLOW_MM_S, scenes=scenes, median=medians, paired_vs_C0=paired
        ),
    )
    print(f"闭环前 3 秒，{len(SEEDS)} 个场景的中位数。能耗为旋翼仿真估计，不计采摘成功率。")
    print(f"两次切换取第 145–162、295–312 步。低速时长累计机体速度低于 {_SLOW_MM_S} mm/s 的时间。")
    print("组别 | 平均功率 W | 总能耗 J | 切换能耗 J | 切换低速 ms | 切换Δv RMS mm/s | 末端路程 mm | 结束距柠檬 mm")
    for variant, m in medians.items():
        print(
            f"{variant} | {m['rotor_mean_w']:.1f} | {m['rotor_energy_j']:.1f} | {m['seam_energy_j']:.1f}"
            f" | {m['seam_base_slow_ms']:.1f} | {m['seam_base_dv_rms_mm_s']:.2f}"
            f" | {m['ee_path_mm']:.1f} | {m['ee_end_distance_mm']:.1f}"
        )
    print("相对 C0 的同场景差值中位数。负数表示降低，括号内为降低的场景数。")
    for variant, pair in paired.items():
        d, n = pair["median_delta"], pair["lower_count"]
        print(
            f"{variant} | 总能耗 {d['rotor_energy_j']:+.1f} J ({n['rotor_energy_j']}/{len(SEEDS)})"
            f" | 切换能耗 {d['seam_energy_j']:+.1f} J | 末端Δv P95 {d['ee_dv_p95_m_s']*1000:+.2f} mm/s"
            f" | 基座跟踪 P95 {d['base_tracking_p95_mm']:+.2f} mm | 结束距柠檬 {d['ee_end_distance_mm']:+.1f} mm"
        )


def _read(path: Path, required: tuple[str, ...]) -> dict[tuple[int, int, str], np.ndarray]:
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        require(len(set(fields)) == len(fields) and set(_KEYS + required) <= set(fields), f"Invalid columns in {path}")
        numeric = set(fields) - set(_KEYS)
        for row in reader:
            require(None not in row and None not in row.values(), f"Malformed row {reader.line_num} in {path}")
            key = int(row["episode"]), int(row["seed"]), row["variant"]
            values = {name: float(row[name]) for name in numeric}
            require(np.isfinite(list(values.values())).all(), f"Nonfinite row {reader.line_num} in {path}")
            rows.setdefault(key, []).append([values[name] for name in required])
    return {key: np.asarray(values) for key, values in rows.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="C0-C3 directory containing trace.csv and summary.csv")
    report(parser.parse_args().output)
