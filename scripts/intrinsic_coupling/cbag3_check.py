# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU-only kinematics under an identical requested 10 mm correction, independent of contact outcomes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from cbag2d_analyze import write_csv
from cbag3_motion import Motion, Unreachable
from cbag3_plan import check_plan, get_case
from plan import digest, require, write_json


def check(case: dict) -> dict:
    """Check each initial probe and three allocation rules without running the policy or simulator."""
    result = {k: case[k] for k in ("pair", "path_key", "regime", "seed", "x_mm", "z_mm", "start_bias_mm")}
    Motion(case).probe()
    result["probe_path"] = True
    for key in ("arm", "team", "always"):
        motion = Motion(case)
        try:
            _, info = motion.retry(10, 0, team=key == "team", always_move=key == "always")
        except Unreachable as exc:
            result.update(
                {key + "_reachable": False, key + "_base_mm": None, key + "_error_mm": None, key + "_reason": str(exc)}
            )
        else:
            result.update({
                key + "_reachable": True,
                key + "_base_mm": info["base_dx_mm"],
                key + "_error_mm": info["target_error_mm"],
                key + "_reason": info["reason"],
            })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    path = parser.parse_args().plan
    sha = digest(path)
    plan = check_plan(path)
    unique = {t["path_key"]: get_case(plan, t["id"]) for t in plan["trials"]}
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(check, [unique[k] for k in sorted(unique)]))
    require(digest(path) == sha, "Plan changed")
    # Preset-forward paths already have a 10 mm bias. Include them in the audit,
    # never in the denominator for a single 10 mm corrective action.
    ordinary = [r for r in rows if r["start_bias_mm"] == 0]
    summary = dict(
        stage=plan["stage"],
        plan_sha256=sha,
        scope="Kinematics only. No physics or harvest outcomes.",
        probe_paths=len(rows),
        nominal_scenes=len(ordinary),
        correction_x_mm=10,
        correction_z_mm=0,
        reachable={k: sum(r[k + "_reachable"] for r in ordinary) for k in ("arm", "team", "always")},
        selective_base_moves=sum(bool(r["team_base_mm"]) for r in ordinary),
    )
    write_csv(path.parent / "kinematics.csv", rows)
    write_json(path.parent / "kinematics.json", summary)
    print("[KINEMATICS]", summary, flush=True)


if __name__ == "__main__":
    main()
