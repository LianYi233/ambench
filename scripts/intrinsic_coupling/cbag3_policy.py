# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Bounded, contact-driven action selection for the CBAG-3 pilot.

Only robot-side signals enter this interface. Pose allocation to the arm and base
happens downstream, so the paired team and arm variants share one decision rule.
All thresholds are pilot hypotheses for the branch simulator.
"""

from itertools import groupby

import numpy as np
from branch_xz_features import TAIL_STEPS, force_features, normal_force, number
from cbag2d_policy import ACTIONS, FEATURES, LEVELS
from cbag2d_policy import decide as prior_decision
from plan import CONTACT_N

METHODS = (
    "direct",
    "always_forward",
    "force_forward",
    "sign_rule",
    "cbag_2d",
    "loop",
    "blind_probe",
    "probe",
    "team_loop",
    "team_probe",
)
MAX_RETRIES = 2
MAX_PROBES = 1
PROBE_PHASES = ("probe_load", "probe_hold", "probe_return", "probe_settle")
PROBE_METHODS = ("probe", "blind_probe", "team_probe")
LOOP_METHODS = ("loop", "team_loop", *PROBE_METHODS)
SIGN_N = 0.20
OBSERVABLES = (*FEATURES, "net_bilateral_fraction", "fx_N", "fz_N")


def observe(close: list[dict]) -> dict:
    """Summarize one complete closure with the same v1 statistics and signed net forces."""
    all_features = force_features(close)
    obs = {key: all_features[key] for key in (*FEATURES, "net_bilateral_fraction")}
    for axis, key in ((0, "fx_N"), (2, "fz_N")):
        values = [number(r, f"net_contact_{axis}") + number(r, f"net_contact_{axis + 3}") for r in close[-TAIL_STEPS:]]
        obs[key] = float(np.median(values))
    return obs


def probe_features(probe_rows: list[dict], observation: dict) -> dict:
    """Compare the loaded and returned grip to its own pre-tug closure.

    The load is a closed-gripper 3 mm retraction along world X. At each plateau,
    measure contact persistence and width change. Only relative EE displacement
    checks whether the probe moved. The response is a grip proxy, not a slip label.
    """
    groups = [(phase, list(group)) for phase, group in groupby(probe_rows, key=lambda r: r["phase"])]
    if tuple(name for name, _ in groups) != PROBE_PHASES or any(len(rows) < TAIL_STEPS for _, rows in groups):
        raise ValueError("Expected a complete ordered probe")
    baseline = max(CONTACT_N, number(observation, "net_min_force_median_N"))
    width = number(observation, "width_tail_median_m")
    plateaus = {}
    for phase in ("probe_hold", "probe_settle"):
        tail = dict(groups)[phase][-TAIL_STEPS:]
        forces = normal_force(tail).min(axis=1)
        opening = float(np.median([number(r, "gripper_width_m") for r in tail]))
        plateaus[phase] = {
            "bilateral": float(np.mean(forces > CONTACT_N)),
            "force_ratio": float(np.median(forces)) / baseline,
            "width_change_mm": 1000 * (opening - width),
        }
    bilateral = min(p["bilateral"] for p in plateaus.values())
    ratio = min(p["force_ratio"] for p in plateaus.values())
    width_change = max(abs(p["width_change_mm"]) for p in plateaus.values())
    travel = None
    if "ee_pos_0" in probe_rows[0]:
        x0 = number(probe_rows[0], "ee_pos_0")
        loaded = groups[1][1][-TAIL_STEPS:]
        travel = 1000 * (x0 - float(np.median([number(r, "ee_pos_0") for r in loaded])))
    if bilateral < 0.65 or ratio < 0.45 or width_change >= 2.0:
        state = "slip"
    elif bilateral >= 0.90 and ratio >= 0.70 and width_change <= 1.0 and travel is not None and travel >= 1.5:
        state = "stable"
    else:
        state = "uncertain"
    return {"state": state, "travel_mm": travel, **plateaus}


def decide(model: dict, method: str, level: str, history: list[dict]) -> dict:
    """Decide again after each closure or probe, using only observations to date.

    A history entry contains obs, optional probe, and the executed retry action.
    The current entry has action=None. All movements are relative to this grip.
    """
    if method not in METHODS or level not in LEVELS:
        raise ValueError("Invalid method or distance")
    if not 1 <= len(history) <= MAX_RETRIES + 1 or history[-1].get("action") is not None:
        raise ValueError("Expected one pending decision within the retry budget")
    num_probes = sum(entry.get("probe") is not None for entry in history)
    if num_probes > MAX_PROBES or (num_probes and method not in PROBE_METHODS):
        raise ValueError("Unexpected probe history")
    current = history[-1]
    obs = {k: number(current["obs"], k) for k in OBSERVABLES}
    force, balance, opening = (obs[k] for k in FEATURES)
    bilateral = obs["net_bilateral_fraction"]
    if force < 0 or opening < 0 or not 0 <= balance <= 1 or not 0 <= bilateral <= 1:
        raise ValueError("Invalid grip observation")
    if method not in LOOP_METHODS:
        return _baseline(model, method, level, obs, len(history) > 1)

    # A stable closure needs no extra motion. A one-sided or nearly empty
    # closure cannot provide reliable resistance evidence during a tug.
    secure = force >= 1.4 and balance >= 0.70 and bilateral >= 0.90 and opening >= 0.041 and abs(obs["fx_N"]) <= 0.30
    testable = bilateral >= 0.80 and force >= 0.30 and opening >= 0.015
    if secure:
        return _action("pull", "strong_bilateral_hold")
    if method in PROBE_METHODS and not num_probes and testable:
        return _action("probe", "uncertain_bilateral_hold")

    state = None
    if current.get("probe") is not None and method != "blind_probe":
        state = current["probe"]["state"]
        if state not in ("stable", "slip", "uncertain"):
            raise ValueError("Unknown probe response")
        if state == "stable":
            return _action("pull", "probe_stable")

    if len(history) - 1 == MAX_RETRIES:
        if state == "slip" or not testable:
            return _action("stop", "retry_limit_unstable")
        return _action("pull", "retry_limit_contact")
    prior = prior_decision(model, "cbag_2d", level, obs)
    if not prior["retry"] and testable and state != "slip":
        return _action("pull", "prior_hold")
    return _correct(history, obs, prior, state == "slip")


def _action(kind: str, reason: str, dx: int = 0, dz: int = 0) -> dict:
    return {"kind": kind, "dx_mm": dx, "dz_mm": dz, "reason": reason}


def _baseline(model: dict, method: str, level: str, obs: dict, retried: bool) -> dict:
    """The single-correction baselines retain their original post-retry pull."""
    if retried or method == "direct":
        return _action("pull", "baseline_pull")
    if method == "always_forward":
        return _action("retry", "always_forward", 10)
    if method in ("force_forward", "sign_rule"):
        if obs["net_min_force_median_N"] >= 1.0:
            return _action("pull", "force_gate")
        if method == "sign_rule" and abs(obs["fz_N"]) >= SIGN_N:
            return _action("retry", "signed_height", dz=-15 if obs["fz_N"] > 0 else 15)
        return _action("retry", "weak_forward", 10)
    prior = prior_decision(model, "cbag_2d", level, obs)
    return _action("retry" if prior["retry"] else "pull", "cbag_2d", prior["dx_mm"], prior["dz_mm"])


def _correct(history: list[dict], obs: dict, prior: dict, slipped: bool) -> dict:
    """Constrain the v1 candidate scores using signed contact and action history.

    The prior was fitted only on the shallow side. A positive axial resultant
    is treated as evidence to back off, even if that move has poor prior support.
    The signs are hypotheses about this gripper's contact geometry.
    """
    x = z = 0
    visited = {(0, 0)}
    avoid = None
    for entry in history[:-1]:
        move = entry["action"]
        dx, dz = move["dx_mm"], move["dz_mm"]
        if move["kind"] != "retry" or (dx, dz) not in ACTIONS:
            raise ValueError("Invalid previous correction")
        x, z = x + dx, z + dz
        visited.add((x, z))
        if obs["net_min_force_median_N"] < 0.75 * number(entry["obs"], "net_min_force_median_N"):
            avoid = (dx, dz)
    fx, fz = obs["fx_N"], obs["fz_N"]
    desired_x = (-10 if fx > 0 else 10) if abs(fx) >= SIGN_N else 0
    desired_z = (-15 if fz > 0 else 15) if abs(fz) >= SIGN_N else 0
    choices = []
    for candidate in prior["candidates"]:
        dx, dz = candidate["dx_mm"], candidate["dz_mm"]
        if (x + dx, z + dz) in visited or (dx, dz) == avoid:
            continue
        if dx * desired_x < 0 or dz * desired_z < 0:
            continue
        matches = int(dx != 0 and dx == desired_x) + int(dz != 0 and dz == desired_z)
        choices.append((matches, candidate["score"], -abs(dx) - abs(dz), dx, dz))
    if not choices:
        return _action("stop", "no_unvisited_correction")
    _, _, _, dx, dz = max(choices)
    return _action("retry", "probe_slip" if slipped else "contact_update", dx, dz)
