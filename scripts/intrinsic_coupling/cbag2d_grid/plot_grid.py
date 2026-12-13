# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Audit direct pulls on the fine X-Z grid. Keep calibration and Eval separate."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from itertools import product
from pathlib import Path

from cbag2d_grid.grid_complete import NEW, OLD, SEEDS, X, Z
from cbag2d_grid.inspect_grid import write_inspector

LEVELS = ("near", "far")
CENSORED = {"中止", "无效"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def position(r: dict) -> tuple:
    return r["x"], r["z"], r["level"], r["seed"]


def number(s: str) -> float:
    v = float(s)
    require(math.isfinite(v), f"Expected finite data, got {s!r}")
    return v


def observations(path: Path, cells: tuple, source: str) -> list[dict]:
    """Reject mismatched direct pulls before combining distinct sets of positions."""
    traces = read(path.with_name("force_direction.csv"))
    track = {t["id"]: t for t in traces}
    trials = read(path)
    require(
        len(track) == len(traces) == len(trials) and set(track) == {r["id"] for r in trials},
        f"Check duplicate IDs, trial summaries and force_direction.csv for {source}",
    )
    rows = []
    for r in trials:
        x, z = int(r["depth_error_mm"]), int(r["height_from_bbox_center_mm"])
        i, level, seed = r["id"], r["level"], int(r["seed"])
        require(r["method"] == "open_loop" and r["retry_executed"] == "False", f"Not a direct pull: {i}")
        require(i == f"cbag2d-boundary-{level}-open_loop-x{x:+d}mm-z{z:+d}mm-s{seed}", f"Wrong case ID: {i}")
        t = track[i]
        fz = None
        if r["status"] == "VALID":
            require(
                r["retained_grasp"] in {"True", "False"} and r["retained_grasp"] == r["physical_retention_label"],
                f"Conflicting labels: {i}",
            )
            require(abs(number(r["elapsed_s"]) - 7.7) < 1e-5, f"Wrong duration: {i}")
            require(all(number(r[f"decision_{f}_mm"]) == 0 for f in ("dx", "dz")), f"Shift: {i}")
            fz, fall = number(t["double_fz_N"]), number(t["fall_m"])
            sep = number(r["final_anchor_separation_m"])
            if r["retained_grasp"] == "True":
                require(sep > 0.02 and number(r["final_fruit_pullback_mm"]) >= 20, f"Bad retained grasp: {i}")
                result = "夹稳"
            elif sep <= 0.02:
                result = "留枝"
            else:
                result = "掉果" if fall > 0.10 else "未夹稳"
        else:
            require(
                r["status"] in {"COLLISION_ABORT", "INVALID_INIT"} and not r["physical_retention_label"],
                f"Check censoring: {i}",
            )
            result = "中止" if r["status"] == "COLLISION_ABORT" else "无效"
        rows.append(dict(x=x, z=z, level=level, seed=seed, outcome=result, fz=fz, id=i, batch=source))
    want = {(x, z, level, seed) for x, z in cells for level, seed in product(LEVELS, SEEDS)}
    got = set(map(position, rows))
    require(
        want == got and len(rows) == len(want),
        f"{source} does not match design. Missing {len(want - got)}, unexpected {len(got - want)}.",
    )
    return rows


def reference_data(directory: Path | None) -> tuple[list[dict], list[dict]]:
    """Load optional local exports, keeping each reference cohort separate."""
    calibration, evaluation = [], []
    if directory is None:
        return calibration, evaluation
    if (directory / "calibration196.csv").is_file():
        for r in read(directory / "calibration196.csv"):
            x, z = int(r["X设定_mm"]), int(r["Z设定_mm"])
            level, seed = r["level"], int(r["seed"])
            cid = f"branchxz-{level}-x{x:+d}mm-z{z:+d}mm-s{seed}"
            require(
                r["trial_id"] == cid and r["结果"] in {"留存", "未夹住", "碰果梗", "掉果", "留枝"},
                f"Invalid calibration: {cid}",
            )
            calibration.append(
                dict(x=x, z=z, level=level, seed=seed, outcome=r["结果"].replace("留存", "夹稳"), fz=None, id=cid)
            )
        expected = set(product(range(-60, 1, 10), range(-45, 46, 15), LEVELS, (7700, 7701)))
        require(len(calibration) == 196 and set(map(position, calibration)) == expected, "Invalid calibration grid")
    if (directory / "eval60.csv").is_file():
        from cbag2d_plan import conditions

        for r in read(directory / "eval60.csv"):
            x, z = int(r["X设定_mm"]), int(r["Z设定_mm"])
            level, seed = r["距离"], int(r["seed"])
            cid = f"cbag2d-eval-{level}-open_loop-x{x:+d}mm-z{z:+d}mm-s{seed}"
            require(
                r["直接试次ID"] == cid and r["直接拉取实测"] in {"留存", "掉果", "留枝", "未留存"},
                f"Invalid evaluation: {cid}",
            )
            outcome = {"留存": "夹稳", "未留存": "未夹稳"}.get(r["直接拉取实测"], r["直接拉取实测"])
            evaluation.append(dict(x=x, z=z, level=level, seed=seed, outcome=outcome, fz=number(r["双指Fz_N"]), id=cid))
        design = {(x, z, level, seed) for level, seed, x, z in conditions("eval")}
        require(len(evaluation) == 60 and set(map(position, evaluation)) == design, "Invalid evaluation grid")
    require(bool(calibration or evaluation), f"No matching reference CSV files in {directory}")
    return calibration, evaluation


def summary(out: Path, rows: list[dict], ref: list[dict]) -> None:
    grouped = {}
    for r in rows:
        grouped.setdefault((r["x"], r["z"]), []).append(r)
    require(len(set(map(position, rows))) == len(rows), "Duplicated scene")
    require(
        set(grouped) in (set(OLD), set(OLD) | set(NEW)) and all(len(group) == 4 for group in grouped.values()),
        "Incomplete grid",
    )
    write(out / "boundary_trials.csv", sorted(rows, key=position))
    cells = []
    for x, z in product(X, reversed(Z)):
        fits = grouped.get((x, z), [])
        counts = Counter(r["outcome"] for r in fits)
        valid = len(fits) - sum(counts[k] for k in CENSORED)
        cells.append(
            dict(
                X_mm=x,
                Z_mm=z,
                本轮状态="待测" if not fits else ("已测" if valid == 4 else "有中止或无效"),
                有效拉取=valid,
                夹稳=counts["夹稳"],
                留枝=counts["留枝"],
                掉果=counts["掉果"],
                其他未夹稳=counts["未夹稳"],
                中止=counts["中止"],
                无效=counts["无效"],
                夹稳比例=counts["夹稳"] / valid if valid else "",
            )
        )
    write(out / "boundary_positions.csv", cells)
    plan = [
        dict(
            x_mm=x,
            z_mm=z,
            level=level,
            seed=seed,
            method="open_loop",
            id=f"cbag2d-boundary-{level}-open_loop-x{x:+d}mm-z{z:+d}mm-s{seed}",
        )
        for (x, z), level, seed in product(sorted(NEW), LEVELS, SEEDS)
    ]
    write(out / "supplement_design.csv", plan)
    counts = Counter(r["outcome"] for r in rows)
    valid = [r for r in rows if r["outcome"] not in CENSORED]
    eligible = len(rows) - counts["无效"]
    report = dict(
        design="Boundary open_loop only",
        positions_planned=49,
        positions_attempted=len(grouped),
        trials_planned=196,
        trials_recorded=len(rows),
        trials_remaining=196 - len(rows),
        trials_valid=len(valid),
        n_by_outcome=dict(counts),
        all_positions_measured=len(valid) == 196,
        success_rate_completed=counts["夹稳"] / len(valid) if valid else None,
        protocol_rate_excluding_invalid_init=counts["夹稳"] / eligible if eligible else None,
        eval_direct_separate=len(ref),
    )
    (out / "coverage.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--original", type=Path, required=True, help="Audited 112-trial CSV next to force_direction.csv")
    cli.add_argument("--extra", type=Path, help="Verified 84-trial CSV next to force_direction.csv")
    cli.add_argument("--references", type=Path, help="Optional local exports calibration196.csv and/or eval60.csv")
    args = cli.parse_args()
    rows = observations(args.original, OLD, "boundary")
    if args.extra:
        rows.extend(observations(args.extra, NEW, "boundary_fill84"))
    calibration, evaluation = reference_data(args.references)
    args.out.mkdir(parents=True, exist_ok=True)
    summary(args.out, rows, evaluation)
    write_inspector(args.out, rows, calibration, evaluation)
    try:
        from cbag2d_grid.draw_grid import figures
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        print("[PLOT] CSV and HTML written. Install Matplotlib to export PNG and PDF.", file=sys.stderr)
        return
    figures(args.out, rows, calibration, evaluation)


if __name__ == "__main__":
    main()
