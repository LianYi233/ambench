"""Plan a paired, one-regrasp pilot without changing the frozen X-Z scan."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from branch_xz_plan import (
    CAMERAS,
    COLLISION_GUARD,
    LEVELS,
    SETTLE_GUARD,
    STATUSES,
    fruit_layout,
    identity as scan_identity,
    key,
    make_case,
    outcome_tag,
    video_paths,
)
from cbag2d_policy import ACTIONS, METHODS, PROTOCOL as MODEL_PROTOCOL, decide
from plan import APPROACH_M, DT, PULL_M, ArmFK, digest, require, segment, validate_segments, write_json

PROTOCOL = "branch-cbag2d-pilot-v1"
SEEDS = {"smoke": (7800,), "boundary": (7801, 7806), "eval": (7904, 7905, 7906)}
# Layouts span different fruit positions. All positions are in the v1 command frame.
BOUNDARY = (
    *product((-45, -40, -35), (-15, 0, 15)),
    *product((-40, -20, 0), (-25, -20, 20, 25)),
    *product((5, 10), (-15, 0, 15)),
    (-20, 0),
)
EVALUATION = (
    (-20, 0), (-50, -15), (-45, 0), (-40, 15), (-40, 0),
    (-35, 25), (-20, 30), (-10, -30), (5, -20), (10, 15),
)
RETRY_DURATION_S = 0.4 + 0.8 + 0.6 + 1.5 + 0.1 + 0.6
HERE = Path(__file__).resolve().parent


def conditions(stage: str) -> list[tuple[str, int, int, int]]:
    """Return the predeclared group keys. Never select groups on test outcomes."""
    if stage == "smoke":
        return [("near", 7800, -20, 0), ("far", 7800, -50, -15)]
    cells = BOUNDARY if stage == "boundary" else EVALUATION
    return [(level, seed, x, z) for level, seed, (x, z) in product(LEVELS, SEEDS[stage], cells)]


def case_id(stage: str, group: tuple, method: str) -> str:
    level, seed, x, z = group
    return f"cbag2d-{stage}-{level}-{method}-x{x:+d}mm-z{z:+d}mm-s{seed}"


def retry_segments(fk: ArmFK, case: dict, dx_mm: int, dz_mm: int) -> list[dict]:
    """Move relative to the original commanded pose. No fruit state or reset is used."""
    require((dx_mm, dz_mm) in ACTIONS, "Action is not on the locked retry lattice")
    approach = np.asarray(case["segments"][2]["knots"])
    require(case["segments"][2]["phase"] == "approach", "Missing approach path")
    original = np.asarray(case["nominal_target_ee_world_m"]) - case["base"]
    new = original + np.array([dx_mm, 0, dz_mm]) / 1000.0
    retreat = np.array([APPROACH_M, 0.0, 0.0])
    shift = fk.path(original - retreat, new - retreat, approach[0])
    advance = fk.path(new - retreat, new, shift[-1])
    pull = fk.path(new, new - [PULL_M, 0.0, 0.0], advance[-1])
    segments = [
        segment("retry_open", approach[-1], 0.4, 1),
        segment("retry_retreat", approach[::-1], 0.8, 1),
        segment("retry_shift", shift, 0.6, 1),
        segment("retry_approach", advance, 1.5, 1),
        segment("align", advance[-1], 0.1, 1),
        segment("close", advance[-1], 0.6, -1),
        segment("pull", pull, 1.5, -1),
        segment("retain", pull[-1], 1.0, -1),
    ]
    validate_segments(fk, approach[-1], segments)
    return segments


def plan_group(spec: tuple[str, tuple]) -> dict:
    """Check each distinct path before launching any Isaac process."""
    stage, group = spec
    fk = ArmFK()
    case = make_case(fk, *group)
    if stage != "boundary":
        for dx, dz in ACTIONS:
            try:
                retry_segments(fk, case, dx, dz)
            except Exception as exc:
                raise RuntimeError(f"Invalid regrasp {group} + ({dx}, {dz}) mm") from exc
    return case


def checksum(data: object) -> str:
    raw = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def identity(stage: str, model: dict) -> dict:
    """Pin calibration, physics, code and the entire matched design in the manifest."""
    require(stage in SEEDS, "Unknown CBAG stage")
    require(model["protocol"] == MODEL_PROTOCOL and model["seeds"] == [7700, 7701], "Wrong fit")
    require(not set(model["seeds"]).intersection(SEEDS[stage]), "Calibration/evaluation overlap")
    methods = ["open_loop"] if stage == "boundary" else list(METHODS)
    sources = ("cbag2d_plan.py", "cbag2d_run.py", "cbag2d_policy.py", "cbag2d_analyze.py", "cbag2d_launch.sh")
    scan = scan_identity()
    return {
        "protocol": PROTOCOL,
        "stage": stage,
        "expected_cases": len(conditions(stage)) * len(methods),
        "methods": methods,
        "dt": DT,
        "levels": list(LEVELS),
        "seeds": list(SEEDS[stage]),
        "camera_names": list(CAMERAS),
        "settle_guard": SETTLE_GUARD,
        "collision_guard": COLLISION_GUARD,
        "max_retries": int(stage != "boundary"),
        "preflight_retry_actions_mm": [list(a) for a in ACTIONS] if stage != "boundary" else [],
        "source_sha256": {name: digest(HERE / name) for name in sources},
        "v1_dependencies_sha256": checksum(scan),
        "urdf_sha256": scan["urdf_sha256"],
        "model_sha256": checksum(model),
        "retention_label": scan["retention_label"],
    }


def build(stage: str, model: dict, workers: int) -> dict:
    """Reuse each identical initial path across policies, randomizing process order."""
    manifest = identity(stage, model)
    groups = conditions(stage)
    cases = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        planned = pool.map(plan_group, [(stage, group) for group in groups])
        for i, (group, case) in enumerate(zip(groups, planned, strict=True), 1):
            for method in manifest["methods"]:
                cases.append({
                    **case,
                    "id": case_id(stage, group, method),
                    "method": method,
                    "kind": "cbag2d_" + stage,
                })
            if i % 5 == 0 or i == len(groups):
                print(f"[CBAG PLAN] {stage} {i}/{len(groups)} groups validated", flush=True)
    np.random.default_rng(8091).shuffle(cases)
    return {**manifest, "model": model, "cases": cases, "cases_sha256": checksum(cases)}


def check_plan(path: Path) -> dict:
    p = json.loads(Path(path).read_text())
    stage = p["stage"]
    expected = identity(stage, p["model"])
    require(all(p.get(k) == v for k, v in expected.items()), "Plan, source or model changed. Use a fresh root.")
    cases = p["cases"]
    require(checksum(cases) == p["cases_sha256"], "Modified cases or trajectories")
    groups = set(conditions(stage))
    wanted = {(group, m) for group in groups for m in p["methods"]}
    require(len(cases) == len(wanted) and {(key(c), c["method"]) for c in cases} == wanted, "Unpaired plan")
    for c in cases:
        require(c["id"] == case_id(stage, key(c), c["method"]), "Wrong case ID")
        require(c["fruit_root_m"] == fruit_layout(c["seed"]).tolist(), "Wrong fruit layout")
    return p


def verify_case(path: Path, cid: str, plan: dict | None = None) -> dict:
    """Skip only internally consistent finished episodes, including recorded failures."""
    path = Path(path)
    p = check_plan(path) if plan is None else plan
    case = next((c for c in p["cases"] if c["id"] == cid), None)
    require(case is not None, "Unknown case")
    folder = path.parent / "trials" / cid
    require(not (folder / "failure.txt").exists(), f"Inspect {folder}/failure.txt")
    require((folder / "summary.json").is_file(), f"Missing summary. Inspect logs/{cid}.log")
    r = json.loads((folder / "summary.json").read_text())
    require(r["plan_sha256"] == digest(path) and r["protocol"] == PROTOCOL, "Result from a different plan")
    for field in ("id", "method", "level", "seed", "depth_error_mm", "height_from_bbox_center_mm",
                  "base", "fruit_root_m", "nominal_target_ee_world_m"):
        require(r[field] == case[field], f"{cid}: wrong {field}")
    status, held = r["status"], r["retained_grasp"]
    require(status in STATUSES, "Unknown status")
    require(r["collision_abort"] == (status == "COLLISION_ABORT"), "Bad abort flag")
    if status == "VALID":
        require(isinstance(held, bool) and held == r["physical_retention_label"], "Invalid retention label")
        require(r["closure_complete"] and r["final_closure_complete"] and r["pull_complete"], "Incomplete trial")
        require(r["decision"] is not None, "Missing decision")
    else:
        require(r["physical_retention_label"] is None, "Unexpected physical label on truncated trial")
        require(held is (False if status == "COLLISION_ABORT" else None), "Wrong truncated label")
    retry = r["retry_executed"]
    action = r["decision"]
    require(isinstance(retry, bool) and retry == bool(action and action["retry"]), "Retry mismatch")
    if action is not None:
        expected = decide(p["model"], case["method"], case["level"], r["observable_closure_features"])
        require(all(action[k] == expected[k] for k in ("retry", "dx_mm", "dz_mm")), "Decision mismatch")
    require(r["video_tag"] == outcome_tag(status, held), "Incorrect video label")
    require(r["video_files"] == video_paths(cid, status, held), "Incorrect video filenames")
    videos = [path.parent / v for v in r["video_files"].values()]
    for f in [folder / "geometry.json", folder / "trajectory.csv", *videos]:
        require(f.is_file() and f.stat().st_size > 0, f"Missing output {f}")
    # Verify time and the executed attempt for every row, even when a guard stopped the episode.
    n = 0
    with (folder / "trajectory.csv").open(newline="") as file:
        rows = csv.reader(file)
        fields = next(rows)
        t, attempt, dx, dz = [fields.index(k) for k in ("t_s", "attempt", "retry_dx_mm", "retry_dz_mm")]
        first_steps = round(sum(s["duration_s"] for s in case["segments"][:-2]) / DT)
        for n, row in enumerate(rows, 1):
            second = retry and n > first_steps
            require(abs(float(row[t]) - n * DT) < 1e-6 and int(row[attempt]) == int(second), "Bad clock or attempt")
            offsets = (action["dx_mm"], action["dz_mm"]) if second else (0, 0)
            require((float(row[dx]), float(row[dz])) == offsets, "Executed shift mismatch")
    duration = sum(s["duration_s"] for s in case["segments"]) + retry * RETRY_DURATION_S
    require(n > 0 and abs(r["elapsed_s"] - n * DT) < 1e-6, "Empty/truncated trace")
    require(n <= round(duration / DT) and (status != "VALID" or n == round(duration / DT)), "Unexpected duration")
    emitted = 1 + n // 4 + int(status != "VALID" and n % 4 != 0)
    require(r["frames_per_camera"] == emitted, "Frame count mismatch")
    return r


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=SEEDS, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-case")
    args = parser.parse_args()
    path = args.out / "plan.json"
    model = json.loads(args.model.read_text())
    if not path.exists():
        require(not args.verify_case, "Missing plan")
        require(not (args.out / "trials").exists(), "Refusing to mix existing trials with a new plan")
        write_json(path, build(args.stage, model, args.workers))
    plan = check_plan(path)
    require(plan["stage"] == args.stage and plan["model"] == model, "Different stage/model. Use a fresh root.")
    if args.verify_case:
        result = verify_case(path, args.verify_case, plan)
        print("[CBAG VERIFIED]", args.verify_case, result["status"], result["video_tag"])
    else:
        print("[CBAG PLAN READY]", path, len(plan["cases"]), "episodes")


if __name__ == "__main__":
    main()
