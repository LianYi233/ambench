# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Matched trials for feedback, active probing and repositioning before re-approach."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from branch_xz_plan import CAMERAS, COLLISION_GUARD, SETTLE_GUARD, identity, make_case
from cbag2d_plan import checksum
from plan import DT, ArmFK, digest, require, write_json

PROTOCOL = "cbag3-branch-interaction-v1"
STAGES = ("smoke", "reach", "pilot")
PILOT = (
    "direct",
    "preset_forward",
    "always_forward",
    "force_forward",
    "sign_rule",
    "cbag_2d",
    "loop",
    "blind_probe",
    "probe",
    "team_loop",
    "team_probe",
    "always_move_probe",
)
REACH = ("always_forward", "team_forward", "loop", "team_loop", "probe", "team_probe", "always_move_probe")
FIXTURES = ((-45, 0), (0, 0), (40, 0), (60, 0), (-20, 30), (-20, -30))
SOURCES = (
    "cbag3_motion.py",
    "cbag3_plan.py",
    "cbag3_policy.py",
    "cbag3_run.py",
    "cbag3_analyze.py",
    "cbag2d_run.py",
    "cbag2d_policy.py",
    "cbag2d_plan.py",
    "grip_control.py",
    "plan.py",
    "grip_geometry.py",
)
HERE = Path(__file__).resolve().parent


def design(stage: str) -> list[dict]:
    """The fixed first-approach baseline gets a separate path but shares the error draw."""
    require(stage in STAGES, "Invalid stage")
    if stage == "smoke":
        groups = [
            ("near", 8010, 0, 0, ("direct", "test_tug")),
            ("near", 8010, -45, 0, ("test_cycle", "team_probe")),
            ("long", 8001, -45, 15, ("always_forward", "team_forward")),
        ]
    elif stage == "reach":
        groups = [("long", s, -45, z, REACH) for s, z in product((8001, 8002, 8003), (0, -15))]
    else:
        groups = [(level, s, x, z, PILOT) for level, s, (x, z) in product(("near", "far"), (8001, 8002), FIXTURES)]
    trials = []
    for regime, seed, x, z, methods in groups:
        group = f"{regime}-s{seed}-x{x:+d}-z{z:+d}"
        for method in methods:
            bias = 10 if method == "preset_forward" else 0
            trials.append(
                dict(
                    id=f"cbag3-{stage}-{group}-{method}",
                    pair=group,
                    path_key=f"{group}-b{bias}",
                    method=method,
                    regime=regime,
                    seed=seed,
                    x_mm=x,
                    z_mm=z,
                    start_bias_mm=bias,
                )
            )
    if stage != "smoke":
        np.random.default_rng(8145).shuffle(trials)
    return trials


def metadata(stage: str, model: dict) -> dict:
    require(model["protocol"] == "cbag2d-kernel-v1" and model["seeds"] == [7700, 7701], "Use the v1 calibration")
    return dict(
        protocol=PROTOCOL,
        stage=stage,
        dt=DT,
        model_sha256=checksum(model),
        source_sha256={name: digest(HERE / name) for name in SOURCES},
        scan_sha256=checksum(identity()),
        settle_guard=SETTLE_GUARD,
        collision_guard=COLLISION_GUARD,
        camera_names=list(CAMERAS),
        trials=design(stage),
    )


def initial(trial: dict) -> dict:
    """Plan only the commanded approach. Later actions depend on live measurements."""
    from cbag3_motion import long_case

    regime, seed = trial["regime"], trial["seed"]
    x, z = trial["x_mm"] + trial["start_bias_mm"], trial["z_mm"]
    if regime == "long":
        return long_case(seed, x, z)
    return make_case(ArmFK(), regime, seed, x, z)


def prepare(path: Path, stage: str, model: dict, workers: int = 4) -> dict:
    if not path.exists():
        require(not (path.parent / "trials").exists(), "Do not mix untracked episodes with a new plan")
        plan = metadata(stage, model)
        paths = {t["path_key"]: t for t in plan["trials"]}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            paths = dict(zip(paths, pool.map(initial, paths.values()), strict=True))
        write_json(path, dict(**plan, model=model, paths=paths, paths_sha256=checksum(paths)))
    plan = check_plan(path)
    require(
        plan["stage"] == stage and plan["model_sha256"] == checksum(model), "Output directory belongs to another run"
    )
    return plan


def check_plan(path: Path) -> dict:
    plan = json.loads(path.read_text(encoding="utf-8"))
    expected = metadata(plan["stage"], plan["model"])
    require(
        all(plan.get(k) == v for k, v in expected.items()),
        "Protocol, code, design or calibration changed. Preserve this run.",
    )
    require(checksum(plan["paths"]) == plan["paths_sha256"], "Modified arm paths")
    require(set(plan["paths"]) == {t["path_key"] for t in plan["trials"]}, "Wrong scene inventory")
    for t in plan["trials"]:
        c = plan["paths"][t["path_key"]]
        require(
            c["seed"] == t["seed"]
            and c["depth_error_mm"] == t["x_mm"] + t["start_bias_mm"]
            and c["height_from_bbox_center_mm"] == t["z_mm"]
            and c["base_mode"] == "floating",
            "Mismatched scene",
        )
    return plan


def get_case(plan: dict, cid: str) -> dict:
    trial = next((t for t in plan["trials"] if t["id"] == cid), None)
    require(trial is not None, f"Unknown trial {cid}")
    return {**plan["paths"][trial["path_key"]], **trial}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    model = json.loads(args.model.read_text()) if args.model.is_file() else None
    if model is None and (args.model.parent.parent / "eval" / "plan.json").is_file():
        archived = json.loads((args.model.parent.parent / "eval" / "plan.json").read_text())
        require(
            archived["stage"] == "eval" and checksum(archived["model"]) == archived["model_sha256"],
            "Invalid archived calibration",
        )
        model = archived["model"]
    if model is None and args.plan.is_file():
        model = json.loads(args.plan.read_text())["model"]
    require(model is not None, f"Missing frozen calibration {args.model}. Fit the original CBAG-2D pilot first.")
    plan = prepare(args.plan, args.stage, model)
    print("[READY]", args.stage, len(plan["trials"]), "episodes", args.plan)


if __name__ == "__main__":
    main()
