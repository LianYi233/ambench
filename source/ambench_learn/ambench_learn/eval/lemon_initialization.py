# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Observe suspended lemons with a fixed pose command before policy control."""

from __future__ import annotations

import json
import math
import secrets
from pathlib import Path
from typing import Any

HOLD_S = 0.5
MAX_ATTEMPTS = 3
MAX_DISPLACEMENT_M = 0.05
CONTACT_N = 0.05
LAYOUT_TOLERANCE_M = 1.0e-5


def initialization_metadata() -> dict[str, Any]:
    return {
        "duration_s": HOLD_S,
        "max_attempts": MAX_ATTEMPTS,
        "max_displacement_m": MAX_DISPLACEMENT_M,
        "contact_threshold_n": CONTACT_N,
        "retry_layout_tolerance_m": LAYOUT_TOLERANCE_M,
        "retry_policy": "same_seed_and_layout_or_abort",
        "log": "initialization.jsonl",
        "charge_hold_to_policy": False,
    }


def make_hold_action(env: Any, semantics: str) -> Any:
    """Freeze the measured reset pose and reset gripper targets, ignoring old commands."""
    import torch

    from ambench_learn.data.action_semantics import BASE_JOINT_ABSOLUTE, EE_ABSOLUTE

    io = env.robot_io
    ones = env.gripper_targets.new_ones((env.num_envs,))
    closed = io.compute_gripper_targets(-ones)
    span = io.compute_gripper_targets(ones) - closed
    norm = span.square().sum(-1, keepdim=True)
    if (norm <= 1.0e-12).any():
        raise ValueError("No gripper command range for initialization hold.")
    fraction = ((env.gripper_targets - closed) * span).sum(-1, keepdim=True) / norm
    gripper = (2.0 * fraction - 1.0).clamp(-1.0, 1.0)
    links = env.robot.data.body_link_state_w
    origin = env.scene.env_origins
    if semantics == EE_ABSOLUTE:
        ee = links[:, env.ee_link_idx, :]
        action = torch.cat((ee[:, :3] - origin, io.link_to_command_quat(ee[:, 3:7]), gripper), dim=-1)
    elif semantics == BASE_JOINT_ABSOLUTE:
        base = links[:, env.base_link_idx, :]
        action = torch.cat((base[:, :3] - origin, base[:, 3:7], env.arm_targets, gripper), dim=-1)
    else:
        raise ValueError(f"Unsupported initialization hold semantics: {semantics}")
    if not torch.isfinite(action).all():
        raise RuntimeError("Non-finite initialization hold action.")
    return action


def _finite_vector(values: list[float], length: int) -> list[float] | None:
    return values if len(values) == length and all(math.isfinite(v) for v in values) else None


def _layout(env: Any, size: int) -> list[list[list[float] | None]]:
    objects = [env.lemon_object, env.container, *env.lime_objects]
    positions = [obj.data.root_pos_w[:size].tolist() for obj in objects]
    return [[_finite_vector(xyz, 3) for xyz in row] for row in zip(*positions, strict=True)]


def _robot_positions(env: Any, size: int) -> list:
    return env.robot.data.body_link_state_w[:size, [env.base_link_idx, env.ee_link_idx], :3].tolist()


def _same_layout(first: list, other: list) -> bool:
    return len(first) == len(other) and all(
        a is not None and b is not None and math.dist(a, b) <= LAYOUT_TOLERANCE_M
        for a, b in zip(first, other, strict=True)
    )


def _assess(seed: int, layout: list, samples: list[dict], duration_s: float) -> dict[str, Any]:
    start = layout[0]
    problems = []
    if None in layout or any(not s["valid"] for s in samples):
        problems.append("invalid_measurement")
    positions = [(s["t_s"], s["xyz_m"]) for s in samples if start is not None and s["xyz_m"] is not None]
    drops = [(t, start[2] - xyz[2]) for t, xyz in positions]
    first_drop = next((t for t, drop in drops if drop > MAX_DISPLACEMENT_M), None)
    displacement = max((math.dist(start, xyz) for _, xyz in positions), default=None)
    forces = [(s["t_s"], max(s["finger_n"])) for s in samples if s["finger_n"] is not None]
    first_contact = next((t for t, force in forces if force > CONTACT_N), None)
    if first_drop is not None:
        problems.append("drop")
    elif displacement is not None and displacement > MAX_DISPLACEMENT_M:
        problems.append("displacement")
    if first_contact is not None:
        problems.append("finger_contact")
    if any(s["in_bin"] for s in samples):
        problems.append("in_bin")
    if samples[-1]["terminal"] or samples[-1]["t_s"] + 1.0e-7 < duration_s:
        problems.append("interrupted_hold")
    return {
        "seed": seed,
        "passed": not problems,
        "reason": ",".join(problems) or "stable",
        "initial_xyz_m": start,
        "layout_xyz_m": layout,
        "duration_s": samples[-1]["t_s"],
        "max_drop_m": max(0.0, max(d for _, d in drops)) if drops else None,
        "first_drop_s": first_drop,
        "max_displacement_m": displacement,
        "peak_finger_n": max((f for _, f in forces), default=None),
        "first_contact_s": first_contact,
        "drop_before_contact": (
            first_drop is not None
            and (first_contact is None or first_drop < first_contact)
            and all(s["valid"] for s in samples if s["t_s"] <= first_drop)
        ),
        "hold_energy_wh": samples[-1]["energy_wh"],
    }


def observe_reset(
    env: Any, app: Any, semantics: str, seed: int, size: int, duration_s: float, trace_path: Path
) -> tuple[dict, list[dict]]:
    """Hold one unwrapped reset. Preserve pre-auto-reset diagnostics even on a terminal step."""
    dt = float(env.dt)
    if not (0 < size <= env.num_envs and dt > 0 and duration_s > 0):
        raise ValueError("Invalid initialization batch or simulation time.")
    if not app.is_running() or app.is_exiting():
        raise RuntimeError("Simulation stopped before initialization.")
    env.reset(seed=seed)
    layout = _layout(env, size)
    robot_start = _robot_positions(env, size)
    hold = make_hold_action(env, semantics)
    samples: list[list[dict]] = [[] for _ in range(size)]
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("x", encoding="utf-8") as trace:
        for step in range(1, math.ceil(duration_s / dt - 1.0e-8) + 1):
            if not app.is_running() or app.is_exiting():
                raise RuntimeError("Simulation stopped during initialization.")
            obs, _, terminated, truncated, info = env.step(hold)
            diag = info["task_diagnostics"]
            xyz = diag["lemon_pos_w"][:size].tolist()
            forces = diag["gripper_contact_force_n"][:size].tolist()
            in_bin = diag["lemon_in_bin"][:size].tolist()
            valid = diag["pose_valid"][:size].tolist()
            wh = info["battery"]["energy_used_wh"][:size].tolist()
            done = (terminated[:size] | truncated[:size]).tolist()
            robot = _robot_positions(env, size)
            for i in range(size):
                pos = _finite_vector(xyz[i], 3)
                force = _finite_vector(forces[i], 2)
                energy = wh[i] if math.isfinite(wh[i]) and wh[i] >= 0 else None
                # Returned link states may already belong to the next scene on an auto-reset.
                base = None if done[i] else _finite_vector(robot[i][0], 3)
                ee = None if done[i] else _finite_vector(robot[i][1], 3)
                sample = {
                    "env_index": i,
                    "seed": seed,
                    "t_s": step * dt,
                    "xyz_m": pos,
                    "finger_n": force,
                    "energy_wh": energy,
                    "base_xyz_m": base,
                    "ee_xyz_m": ee,
                    "in_bin": in_bin[i],
                    "terminal": done[i],
                    "valid": (
                        valid[i]
                        and pos is not None
                        and force is not None
                        and energy is not None
                        and (done[i] or (ee is not None and base is not None))
                    ),
                }
                samples[i].append(sample)
                trace.write(json.dumps(sample, allow_nan=False) + "\n")
            if any(done):
                break
    reports = [_assess(seed, layout[i], samples[i], duration_s) for i in range(size)]
    for i, report in enumerate(reports):
        for link, initial in zip(("base", "ee"), robot_start[i], strict=True):
            key = f"{link}_xyz_m"
            if _finite_vector(initial, 3) is None:
                report.update(passed=False, reason="invalid_robot_state")
                continue
            report[f"max_{link}_drift_m"] = max(
                (math.dist(initial, s[key]) for s in samples[i] if s[key] is not None), default=None
            )
    return obs, reports


def validated_reset(env: Any, app: Any, semantics: str, batch: Any, output_dir: Path) -> dict:
    """Reject unstable scenes before any policy request, video frame, or rollout record."""
    seed = batch.seed if batch.seed is not None else secrets.randbelow(2**31)
    log = output_dir / "initialization.jsonl"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        trace = output_dir / "initialization" / f"batch-{batch.start:05d}-attempt-{attempt}.jsonl"
        obs, rows = observe_reset(env, app, semantics, seed, batch.size, HOLD_S, trace)
        layouts = [r["layout_xyz_m"] for r in rows]
        if attempt == 1:
            original = layouts
        mismatch = False
        for i, row in enumerate(rows):
            if attempt > 1 and not _same_layout(original[i], layouts[i]):
                mismatch = True
                row.update(passed=False, reason="layout_changed")
        accepted = all(r["passed"] for r in rows)
        with log.open("a", encoding="utf-8") as stream:
            for i, row in enumerate(rows):
                row.update(
                    rollout_idx=batch.start + i,
                    env_index=i,
                    attempt=attempt,
                    accepted=accepted,
                    trace=str(trace.relative_to(output_dir)),
                )
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        reasons = [r["reason"] for r in rows]
        print(f"[initialization] rollout={batch.start} seed={seed} attempt={attempt} {reasons}", flush=True)
        if accepted:
            env.begin_validated_rollout()
            obs["battery"] = env.battery.snapshot()
            return obs
        if mismatch:
            break
    raise RuntimeError(f"invalid_initialization: rollout={batch.start} seed={seed} {reasons}, see {log}")
