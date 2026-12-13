# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Exploratory retention prediction from archived direct pulls. No CBAG-3 action is executed."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from branch_xz_features import normal_force, number
from cbag2d_analyze import write_csv
from cbag2d_plan import case_id, check_plan, conditions
from cbag3_policy import OBSERVABLES, observe
from cbag3_replay import FIRST_STEPS, check_retention, closure
from plan import CONTACT_N, DT, PULL_M, digest, require, write_json
from scipy.optimize import minimize
from scipy.special import expit

# Fix a common horizon by the commanded profile, never by an observed event.
_U = np.arange(1, round(1.5 / DT) + 1) * DT / 1.5
PROFILE_MM = 1000 * PULL_M * _U**3 * (10 - 15 * _U + 6 * _U**2)
TICKS = int(np.argmin(np.abs(PROFILE_MM - 3))) + 1
TAIL = round(0.05 / DT)
CHANGES = ("delta_weak_N", "delta_bilateral", "delta_width_m", "delta_fx_N", "delta_fz_N")


def prefix_features(lines: list[bytes]) -> tuple[dict, dict]:
    """Extract robot-only predictors and return pose checks separately for the report."""
    require(len(lines) == FIRST_STEPS + TICKS + 1, "Expected exactly one fixed-length prefix")
    obs = observe(closure(lines[: FIRST_STEPS + 1]))
    start, *pull = csv.DictReader(line.decode() for line in [lines[0], *lines[FIRST_STEPS:]])
    require(len(pull) == TICKS, "Incomplete pull prefix")
    for i, row in enumerate(pull, 1):
        require(row["phase"] == "pull" and int(row["attempt"]) == 0, "Wrong pull phase")
        require(abs(number(row, "t_s") - (FIRST_STEPS + i) * DT) < 1e-6, "Wrong pull timestamp")
        ref = 1000 * (number(start, "ee_ref_pos_0") - number(row, "ee_ref_pos_0"))
        require(abs(ref - PROFILE_MM[i - 1]) < 0.1, "Unexpected reference pull")
    travel = {
        "reference_x_mm": ref,
        "actual_x_mm": 1000 * (number(start, "ee_pos_0") - number(pull[-1], "ee_pos_0")),
    }
    tail = pull[-TAIL:]
    weak = normal_force(tail).min(axis=1)
    obs["delta_weak_N"] = float(np.median(weak)) - obs["net_min_force_median_N"]
    obs["delta_bilateral"] = float(np.mean(weak > CONTACT_N)) - obs["net_bilateral_fraction"]
    obs["delta_width_m"] = float(np.median([number(r, "gripper_width_m") for r in tail])) - obs["width_tail_median_m"]
    for axis, key in ((0, "fx_N"), (2, "fz_N")):
        force = [number(r, f"net_contact_{axis}") + number(r, f"net_contact_{axis + 3}") for r in tail]
        obs["delta_" + key] = float(np.median(force)) - obs[key]
    return obs, travel


def load_direct(root: Path, plan_hash: str) -> list[dict]:
    """Keep scene identifiers and recomputed endpoint labels separate from sensor features."""
    plan = check_plan(root / "plan.json")
    require(plan["stage"] == "eval", "Expected a CBAG-2D evaluation")
    cases = {c["id"]: c for c in plan["cases"]}
    rows = []
    for group in conditions("eval"):
        cid = case_id("eval", group, "open_loop")
        folder = root / "trials" / cid
        record = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        require(record["plan_sha256"] == plan_hash and record["protocol"] == plan["protocol"], f"Wrong plan: {cid}")
        require(record["status"] == "VALID" and record["pull_complete"] and not record["retry_executed"], cid)
        for key in ("id", "method", "level", "seed", "depth_error_mm", "height_from_bbox_center_mm"):
            require(record[key] == cases[cid][key], f"Scene mismatch: {cid}")
        lines = (folder / "trajectory.csv").read_bytes().splitlines(keepends=True)
        obs, travel = prefix_features(lines[: FIRST_STEPS + TICKS + 1])
        level, seed, x, z = group
        rows.append(
            dict(
                id=cid,
                level=level,
                seed=seed,
                x_mm=x,
                z_mm=z,
                **travel,
                **obs,
                retained=int(check_retention(lines, record)),
            )
        )
    return rows


def predict(train: np.ndarray, y: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Fit with training-only scaling and unit L2 penalty on slopes, no intercept penalty."""
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-10] = 1
    design = np.column_stack(((train - mean) / scale, np.ones(len(train))))

    def loss(w):
        logits = design @ w
        value = np.sum(np.logaddexp(0, logits) - logits * y) + 0.5 * w[:-1] @ w[:-1]
        gradient = design.T @ (expit(logits) - y)
        gradient[:-1] += w[:-1]
        return value, gradient

    fit = minimize(loss, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True)
    require(fit.success, "Logistic regression failed")
    return expit(((test - mean) / scale) @ fit.x[:-1] + fit.x[-1])


def folds(rows: list[dict]):
    """Exclude any training example sharing either the held-out layout or the held-out offset pair."""
    pairs = np.array([(r["x_mm"], r["z_mm"]) for r in rows])
    seeds = np.array([r["seed"] for r in rows])
    for pair in np.unique(pairs, axis=0):
        same_pair = (pairs == pair).all(axis=1)
        for seed in np.unique(seeds):
            same_seed = seeds == seed
            train = ~same_pair & ~same_seed
            test = same_pair & same_seed
            require(train.sum() == 36 and test.sum() == 2, "Unbalanced evaluation grid")
            yield train, test


def evaluate(rows: list[dict]) -> dict:
    """Cross-fit both pre-specified feature sets and count paired changes in correctness."""
    y = np.array([r["retained"] for r in rows])
    splits = list(folds(rows))
    require(len(splits) == 30 and np.all(np.sum([s[1] for s in splits], axis=0) == 1), "Missing held-out predictions")
    summary = {}
    correct = {}
    for name, keys in (("close", OBSERVABLES), ("close_plus_pull", OBSERVABLES + CHANGES)):
        x = np.array([[r[k] for k in keys] for r in rows])
        proba = np.full(len(rows), np.nan)
        for train, test in splits:
            proba[test] = predict(x[train], y[train], x[test])
        require(np.all(np.isfinite(proba)), "Invalid prediction")
        positive = proba >= 0.5
        correct[name] = positive == y
        for row, p in zip(rows, proba):
            row[name + "_p_retained"] = float(p)
        tn, fp, fn, tp = map(int, np.bincount(2 * y + positive, minlength=4))
        summary[name] = dict(
            features=keys, tn=tn, fp=fp, fn=fn, tp=tp, balanced_accuracy=0.5 * (tn / (tn + fp) + tp / (tp + fn))
        )
    summary["corrected"] = int(np.sum(correct["close_plus_pull"] & ~correct["close"]))
    summary["new_errors"] = int(np.sum(~correct["close_plus_pull"] & correct["close"]))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plan_hash = digest(args.eval / "plan.json")
    rows = load_direct(args.eval, plan_hash)
    summary = {
        "scope": (
            "Exploratory prediction of archived open-loop retention only. No test of significance or causal probe"
            " benefit."
        ),
        "plan_sha256": plan_hash,
        "n_direct": len(rows),
        "pull_ticks": TICKS,
        "pull_seconds": TICKS * DT,
        "change_tail_ticks": TAIL,
        "nominal_x_mm": float(PROFILE_MM[TICKS - 1]),
        "travel_range": {
            k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in ("reference_x_mm", "actual_x_mm")
        },
        "validation": "30 folds, excluding both held-out seed and X/Z pair from training. Train 36, test 2 distances.",
        "model": (
            "Logistic regression, training z-scores, summed log loss + 0.5 * squared slope norm, cutoff 0.5. No tuning."
        ),
        **evaluate(rows),
    }
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out / "prefix_predictions.csv", rows)
    write_json(args.out / "prefix_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
