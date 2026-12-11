"""Fit the first-closure CBAG pilot and audit its decisions by held-out layout.

Only the original branch X-Z calibration supplies positions and outcome labels.
The online interface takes three closure statistics and the base-distance group.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

METHODS = ("open_loop", "force_gate", "fixed_forward", "cbag_1d", "cbag_2d", "cbag_flight")
LEVELS = ("near", "far")
SEEDS = (7700, 7701)
GRID = tuple(product(range(-60, 1, 10), range(-45, 46, 15)))
ACTIONS = ((0, 0), (0, -15), (0, 15), (10, 0), (-10, 0), (10, -15), (10, 15), (-10, -15), (-10, 15))
PROTOCOL = "cbag2d-kernel-v1"
FEATURES = ("net_min_force_median_N", "net_balance_median", "width_tail_median_m")
# Calibration records: (level, seed, x, z) -> ((N, ratio, mm), retained, pull motor fraction).
Key = tuple[str, int, int, int]
Record = tuple[tuple[float, float, float], bool, float]


def observation(features: dict) -> tuple[float, float, float]:
    """Match the precision and units of the exported calibration table."""
    force, balance, width = (float(features[k]) for k in FEATURES)
    if not np.isfinite([force, balance, width]).all() or force < 0 or not 0 <= balance <= 1 or width < 0:
        raise ValueError("Invalid closure telemetry")
    return round(force, 5), round(balance, 4), round(1000 * width, 4)


def load_records(source: Path) -> dict[Key, Record]:
    """Read the diagnostic CSV or the native response archive without loading videos."""
    source = Path(source)
    records = {}
    if source.is_dir():
        source = source / "response_dataset.json"
    if source.suffix == ".json":
        dataset = json.loads(source.read_text())
        if dataset["protocol"] != "branch-xz-response-v1" or sorted(dataset["seeds"]) != list(SEEDS):
            raise ValueError("Expected the original branch-xz-response-v1 calibration")
        plan_path = source.parent / "plan.json"
        if plan_path.exists() and hashlib.sha256(plan_path.read_bytes()).hexdigest() != dataset["plan_sha256"]:
            raise ValueError("The response dataset belongs to a different plan")
        rows = dataset["samples"]
    else:
        with source.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    for row in rows:
        level, seed = row["level"], int(row["seed"])
        if source.suffix == ".json":
            x, z = row["depth_error_mm"], row["height_from_bbox_center_mm"]
            cid, label = row["id"], row["retained_label"]
            if row["status"] != "VALID" or type(label) is not bool or row["collision_abort"]:
                raise ValueError(f"Unlabelled calibration trial: {cid}")
            features = row["observable_features"]
        else:
            x, z = int(row["X设定_mm"]), int(row["Z设定_mm"])
            cid, label = row["trial_id"], row["结果"] == "留存"
            if row["结果"] not in {"留存", "未夹住", "碰果梗", "掉果", "留枝"}:
                raise ValueError(f"Unknown result: {cid}")
            features = {
                FEATURES[0]: row["闭合末弱侧净力中位数_N"],
                FEATURES[1]: row["闭合末平衡度中位数"],
                FEATURES[2]: float(row["闭合末夹爪开度中位数_mm"]) / 1000,
            }
        key = level, seed, x, z
        if level not in LEVELS or seed not in SEEDS or (x, z) not in GRID or key in records:
            raise ValueError(f"Unexpected or duplicate calibration key: {key}")
        if cid != f"branchxz-{level}-x{x:+d}mm-z{z:+d}mm-s{seed}":
            raise ValueError(f"Trial ID mismatch: {cid}")
        if source.suffix == ".json":
            # The summary's maximum includes initial settling. Use only the 1.5 s pull.
            trace = source.parent / "trials" / cid / "trajectory.csv"
            summary_path = trace.with_name("summary.json")
            if summary_path.exists():
                summary = json.loads(summary_path.read_text())
                if (
                    summary["plan_sha256"] != dataset["plan_sha256"]
                    or summary["id"] != cid
                    or summary["observable_closure_features"] != features
                    or summary["physical_retention_label"] != label
                ):
                    raise ValueError(f"Calibration summary mismatch: {cid}")
            with trace.open(newline="") as handle:
                peaks = [float(r["motor_max_fraction"]) for r in csv.DictReader(handle) if r["phase"] == "pull"]
            if len(peaks) != 180 or not np.isfinite(peaks).all():
                raise ValueError(f"Invalid pull trace: {cid}")
            peak_pct = max(peaks) * 100
        else:
            peak_pct = float(row["回拉电机峰值_pct"])
        if not 0 <= peak_pct <= 100.001:
            raise ValueError(f"Invalid pull motor telemetry: {cid}")
        records[key] = observation(features), label, round(peak_pct, 4) / 100
    if len(records) != len(LEVELS) * len(SEEDS) * len(GRID):
        raise ValueError("Incomplete calibration: expected 196 distinct labelled trials")
    return records


def build_model(records: dict[Key, Record], seeds: tuple[int, ...]) -> dict:
    """Equal prior over cells, Gaussian sensor kernels and Beta(0.25, 0.25) smoothing."""
    cells = {}
    for level in LEVELS:
        cells[level] = []
        for x, z in GRID:
            samples = [records[level, seed, x, z] for seed in seeds]
            p = (sum(label for _, label, _ in samples) + 0.25) / (len(samples) + 0.5)
            risk = np.mean([np.clip((peak - 0.9) / 0.1, 0, 1) for _, _, peak in samples])
            cells[level].append({
                "kernels": [list(obs) for obs, _, _ in samples],
                "retention": p,
                "motor_risk": float(risk),
            })
    return {
        "protocol": PROTOCOL,
        "seeds": list(seeds),
        "grid_mm": [list(pair) for pair in GRID],
        "features": list(FEATURES),
        "bandwidth_N_ratio_mm": [0.15, 0.1, 1.0],
        "flight_weight": 0.2,
        "retry_cost": 0.04,
        "cells": cells,
    }


def fit(source: Path) -> dict:
    """Return the frozen, JSON-serializable calibration model."""
    return build_model(load_records(source), SEEDS)


def decide(model: dict, method: str, level: str, features: dict) -> dict:
    """Decide once, before any pull, without access to the test position or outcome."""
    if method not in METHODS or level not in LEVELS or model["protocol"] != PROTOCOL:
        raise ValueError("Invalid method, level or model protocol")
    obs = observation(features)
    if method in METHODS[:3]:
        retry = method != "open_loop" and float(features[FEATURES[0]]) < 1.0
        dx = 10 if retry and method == "fixed_forward" else 0
        return {"retry": retry, "dx_mm": dx, "dz_mm": 0}

    cells = model["cells"][level]
    kernels = np.array([cell["kernels"] for cell in cells])
    residual = (kernels - obs) / model["bandwidth_N_ratio_mm"]
    log_likelihood = -0.5 * np.square(residual).sum(axis=2)
    # All indistinguishable hypotheses keep their mass, including empty closures.
    belief = np.exp(log_likelihood - log_likelihood.max()).mean(axis=1)
    belief /= belief.sum()
    retention = np.array([cell["retention"] for cell in cells]).reshape(7, 7)
    risk = np.array([cell["motor_risk"] for cell in cells]).reshape(7, 7)
    weight = model["flight_weight"] if method == "cbag_flight" else 0.0
    utility = np.pad(retention - weight * risk, 1, constant_values=0)
    support = np.pad(np.ones_like(retention), 1)
    candidates = ACTIONS[:3] if method == "cbag_1d" else ACTIONS
    scores = []
    for dx, dz in candidates:
        # Do not renormalize away uncertainty at unseen grid boundaries.
        i, j = 1 + dx // 10, 1 + dz // 15
        score = belief @ utility[i:i + 7, j:j + 7].ravel()
        mass = belief @ support[i:i + 7, j:j + 7].ravel()
        scores.append({
            "dx_mm": dx,
            "dz_mm": dz,
            "score": round(float(score) - model["retry_cost"] * bool(dx or dz), 10),
            "supported_mass": round(float(mass), 10),
        })
    best = max(scores, key=lambda s: s["score"])
    return {
        "retry": bool(best["dx_mm"] or best["dz_mm"]),
        "dx_mm": best["dx_mm"],
        "dz_mm": best["dz_mm"],
        "posterior_max": float(belief.max()),
        "posterior_effective_cells": float(1 / (belief @ belief)),
        "candidates": scores,
    }


def offline_summary(records: dict[Key, Record], decisions: list[dict] | None = None) -> dict:
    """Score only known target cells in the excluded layout. No online adaptation."""
    folds = {}
    for seed in SEEDS:
        train = tuple(s for s in SEEDS if s != seed)
        model = build_model(records, train)
        held = {k: v for k, v in records.items() if k[1] == seed}
        metrics = {}
        known = {method: {} for method in METHODS}
        for method in METHODS:
            counts = Counter(dict(n=0, retry=0, same_position_retry=0, unsupported=0, lookup_retained=0))
            for (level, _, x, z), (obs, _, _) in sorted(held.items()):
                features = dict(zip(FEATURES, (obs[0], obs[1], obs[2] / 1000)))
                action = decide(model, method, level, features)
                dx, dz = action["dx_mm"], action["dz_mm"]
                counts["n"] += 1
                counts["retry"] += int(action["retry"])
                counts["same_position_retry"] += int(action["retry"] and dx == dz == 0)
                target = held.get((level, seed, x + dx, z + dz))
                if decisions is not None:
                    decisions.append({
                        "held_out_seed": seed, "level": level, "x_mm": x, "z_mm": z,
                        "method": method, "retry": action["retry"], "dx_mm": dx, "dz_mm": dz,
                        "measured_first_pull_retained": held[level, seed, x, z][1],
                        "lookup_supported": target is not None,
                        "lookup_retained": target[1] if target is not None else None,
                    })
                if target is None:
                    counts["unsupported"] += 1
                else:
                    known[method][level, x, z] = target[1]
                    counts["lookup_retained"] += int(target[1])
            counts["supported"] = counts["n"] - counts["unsupported"]
            metrics[method] = dict(counts)
        common = set.intersection(*(set(outcomes) for outcomes in known.values()))
        folds[str(seed)] = {
            "common_supported": len(common),
            "common_lookup_retained": {
                method: sum(outcomes[k] for k in common) for method, outcomes in known.items()
            },
            "train_seeds": list(train),
            "measured_first_pull_retained": sum(label for _, label, _ in held.values()),
            "methods": metrics,
        }
    return {
        "protocol": PROTOCOL,
        "note": (
            "Exploratory leave-one-layout-out lookup only. Adjacent cells were separate initializations. "
            "Same-position retries reuse the original label. Unsupported targets have no outcome. "
            "The 1 N baseline threshold was chosen after examining the full calibration."
        ),
        "held_out": folds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Diagnostic CSV or v1 response directory")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    records = load_records(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    decisions = []
    artifacts = {
        "model.json": build_model(records, SEEDS),
        "offline_summary.json": offline_summary(records, decisions),
    }
    for name, obj in artifacts.items():
        path = args.out / name
        payload = json.dumps(obj, indent=2, allow_nan=False) + "\n"
        if path.exists() and path.read_text() != payload:
            raise FileExistsError(f"Refusing to replace {path}. Choose a fresh output directory.")
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_text(payload)
            tmp.replace(path)
        print("[CBAG]", path)
    path = args.out / "offline_actions.csv"
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)
    if path.exists() and tmp.read_bytes() != path.read_bytes():
        tmp.unlink()
        raise FileExistsError(f"Refusing to replace {path}. Choose a fresh output directory.")
    tmp.replace(path)
    print("[CBAG]", path)


if __name__ == "__main__":
    main()
