# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Run one physically continuous CBAG-3 interaction. No resets between decisions."""

from __future__ import annotations

import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import cbag3_policy as policy
import numpy as np
from branch_xz_features import CLOSE_STEPS, collision_hit
from cbag2d_run import summarize
from cbag3_motion import Motion, Unreachable, iter_commands
from cbag3_plan import check_plan, get_case
from grip_control import CenterCorrection
from grip_geometry import JOINT_NAMES, GripGeometry
from plan import DT, ArmFK, digest, require, write_json
from scipy.spatial.transform import Rotation


def pick(plan: dict, case: dict, history: list[dict]) -> dict:
    """Method aliases change staging or motion allocation only. Smoke actions are diagnostic."""
    name = case["method"]
    if name in ("test_tug", "test_cycle"):
        require(plan["stage"] == "smoke", "Scripted diagnostics outside smoke")
        if name == "test_tug" and history[-1]["probe"] is None:
            return dict(kind="probe", dx_mm=0, dz_mm=0, reason="smoke_probe")
        if name == "test_cycle" and len(history) < 3:
            return dict(kind="retry", dx_mm=10, dz_mm=0, reason="smoke_retry")
        return dict(kind="pull", dx_mm=0, dz_mm=0, reason="smoke_finish")
    method = {"preset_forward": "direct", "team_forward": "always_forward", "always_move_probe": "probe"}.get(
        name, name
    )
    return policy.decide(plan["model"], method, case["level"], history)


def execute(
    case: dict, plan: dict, valid_init: bool, limits: np.ndarray, timeout_s: float, step: Callable, record: Callable
) -> tuple[list[dict], dict]:
    """Alternate observations and actions, stopping early on a guard or unavailable path."""
    motion = Motion(case)
    rows, history, events = [], [], []
    status = "VALID" if valid_init else "INVALID_INIT"
    reason = "complete" if valid_init else "reset_mismatch"
    guard = plan["settle_guard"]
    attempt = probes = streak = dx = dz = 0
    team = case["method"].startswith("team_")
    collision = None

    def play(parts: list[dict]) -> bool:
        nonlocal streak, collision, status, reason
        require(len(rows) * DT + sum(s["duration_s"] for s in parts) < timeout_s - DT, "Episode budget")
        for s in parts:
            q = np.asarray(s["knots"])
            if not (np.all(q >= limits[:, 0]) and np.all(q <= limits[:, 1])):
                if not rows:
                    raise RuntimeError("Initial path violates joint limits")
                status, reason = "UNREACHABLE", "soft_joint_limit"
                return False
        for phase, q, grip, base in iter_commands(parts):
            tick = len(rows) + 1
            r = step(tick, phase, q, grip, attempt, dz, base)
            r.update(retry_dx_mm=dx, retry_dz_mm=dz)
            rows.append(r)
            force = r["branch_robot_force_sum_N"]
            if phase == "settle":
                if (
                    r["fruit_root_displacement_m"] > guard["fruit_displacement_m"]
                    or r["anchor_separation_m"] > guard["anchor_separation_m"]
                    or max(force, r["force_L_N"], r["force_R_N"]) > guard["branch_robot_contact_N"]
                ):
                    status, reason = "INVALID_INIT", "initial_contact_or_motion"
            else:
                streak, hit = collision_hit(force, streak, plan["collision_guard"])
                if hit:
                    status, reason = "COLLISION_ABORT", hit
                    collision = dict(t_s=r["t_s"], phase=phase, reason=hit, force_N=force)
            record(tick, r, status != "VALID")
            if status != "VALID":
                return False
        return True

    active = play(motion.initial)
    while active:
        if len(history) == attempt:
            close = rows[-CLOSE_STEPS:]
            history.append(dict(obs=policy.observe(close), probe=None, action=None))
        decision = pick(plan, case, history)
        kind = decision["kind"]
        event = dict(
            step=len(rows), attempt=attempt, obs=history[-1]["obs"], probe=history[-1]["probe"], decision=decision
        )
        events.append(event)
        require(len(events) <= 1 + policy.MAX_PROBES + policy.MAX_RETRIES, "Decision budget")
        try:
            if kind == "pull":
                play(motion.finish())
                break
            if kind == "stop":
                status, reason = "ABSTAIN", decision["reason"]
                break
            if kind == "probe":
                require(probes < policy.MAX_PROBES, "Probe budget")
                start = len(rows)
                probe = motion.probe()
                probes += 1
                active = play(probe)
                if active:
                    history[-1]["probe"] = policy.probe_features(rows[start:], history[-1]["obs"])
                continue
            require(kind == "retry" and attempt < policy.MAX_RETRIES, "Invalid retry")
            delta_x, delta_z = decision["dx_mm"], decision["dz_mm"]
            require(delta_x in (-10, 0, 10) and delta_z in (-15, 0, 15), "Unknown correction")
            parts, allocation = motion.retry(delta_x, delta_z, team, always_move=case["method"] == "always_move_probe")
            event["allocation"] = allocation
            history[-1]["action"] = decision
            attempt += 1
            dx, dz = delta_x, delta_z
            active = play(parts)
        except Unreachable as exc:
            status, reason = "UNREACHABLE", str(exc)
            event["unreachable"] = reason
            break
    return rows, dict(
        status=status,
        reason=reason,
        events=events,
        probe_count=probes,
        collision_abort=status == "COLLISION_ABORT",
        collision_event=collision,
        last_attempt=attempt,
        retry_executed=attempt > 0,
    )


def measurements(rows: list[dict], outcome: dict, target_x: float) -> dict:
    """Keep v1 retention and measure physical base motion independently of commanded motion."""
    stats = summarize(rows, outcome, target_x)
    last = rows[-1]
    during = [r for r in rows if r["phase"].startswith("probe_")]
    stats.update(
        commanded_base_dx_mm=1000 * (last["base_ref_0"] - rows[0]["base_ref_0"]),
        measured_base_dx_mm=1000 * (last["base_pos_0"] - rows[0]["base_pos_0"]),
        max_base_error_mm=1000 * max(t["base_pos_error_m"] for t in rows),
        probe_separation_over_20mm=any(t["anchor_separation_m"] > 0.02 for t in during),
        probe_complete=any(e["probe"] is not None for e in outcome["events"]),
        n_reclosures=sum(
            1
            for i, r in enumerate(rows)
            if r["phase"] == "close"
            and r["attempt"] > 0
            and (i + 1 == len(rows) or rows[i + 1]["phase"] != "close")
            and i >= CLOSE_STEPS - 1
            and rows[i - CLOSE_STEPS + 1]["phase"] == "close"
        ),
        reapproach_max_error_mm=1000
        * max((t["base_pos_error_m"] for t in rows if t["phase"] == "retry_approach"), default=0),
    )
    return stats


def run_case(legacy: ModuleType, env: object, case: dict, plan: dict, folder: Path, plan_sha: str) -> None:
    fk, geom = ArmFK(), GripGeometry()
    fingers, offset, geo = legacy.geometry_check(env, geom)
    bounds = np.asarray(geo["fruit_collision_bounds_local_m"])
    reference = np.asarray([legacy.FRUIT_BBOX_MIN_M, legacy.FRUIT_BBOX_MAX_M])
    require(np.max(abs(bounds - reference)) < 0.001, "Lemon asset geometry changed")
    geo.update(
        layout=env.branch_layout,
        attachment=env.attachment_metadata,
        robot_contact_filters=env.branch_contact_filters,
        scene_has_wall=False,
    )
    write_json(folder / "geometry.json", geo)
    base, q0, target = (np.asarray(case[k]) for k in ("base", "q0", "fruit_root_m"))
    env.reset(seed=case["seed"])
    robot = env.robot.data
    b = legacy.array(robot.body_link_state_w[0, env.base_link_idx])
    ee = legacy.array(robot.body_link_state_w[0, env.ee_link_idx])
    q_actual = legacy.array(robot.joint_pos[0, env.arm_joint_ids])
    p, rot = fk.fk(q0)
    require(np.linalg.norm(b[:3] - base) < 0.005 and legacy.ang_deg(b[3:7], [1, 0, 0, 0]) < 1, "Reset mismatch")
    require(np.max(abs(q_actual - q0)) < 0.005, "Initial arm mismatch")
    require(
        np.linalg.norm(ee[:3] - (base + p)) < 0.01 and legacy.ang_deg(ee[3:7], rot.as_quat()[[3, 0, 1, 2]]) < 3,
        "URDF/USD frame mismatch",
    )
    require(tuple(env.cfg.robot_profile.robot.gripper.joint_names) == JOINT_NAMES, "Finger joint order")
    pads, _ = geom.actual(legacy.array(robot.body_link_state_w[0, fingers]))
    width = legacy.array(robot.joint_pos[0, env.gripper_joint_ids])
    local = geom.joint_origin + geom.local + geom.joint_axis * width[:, None]
    world = ee[:3] + Rotation.from_quat(ee[3:7][[1, 2, 3, 0]]).apply(local)
    require(np.max(np.linalg.norm(pads - world, axis=1)) < 0.003, "Measured finger pose mismatch")
    limits = legacy.array(robot.soft_joint_pos_limits[0, env.arm_joint_ids])
    correction = CenterCorrection(fk, geom, limits[:, 0], limits[:, 1], q0, "center_pose")
    fruit0 = legacy.array(env.lemon_object.data.root_pos_w[0])
    _, _, anchor0 = legacy.anchor_state(env)
    valid_init = (
        np.linalg.norm(fruit0 - target) < 0.003
        and anchor0 < 0.003
        and legacy.ang_deg(legacy.array(env.lemon_object.data.root_quat_w[0]), [1, 0, 0, 0]) < 1
    )
    part_init = {name: legacy.array(obj.data.root_pos_w[0]) for name, obj in env.branch_objects.items()}
    for part in case["layout"]["parts"]:
        require(np.linalg.norm(part_init[part["name"]] - part["center_m"]) < 0.001, "Branch reset mismatch")

    def step(tick: int, phase: str, q: np.ndarray, grip: float, attempt: int, dz: int, base: np.ndarray) -> dict:
        require(legacy.app.is_running(), "Simulator stopped")
        state = legacy.array(robot.body_link_state_w[0, env.base_link_idx])
        cmd = correction.command(q, base, state[:3], state[3:7], phase)
        action = legacy.torch.tensor(
            np.r_[base, [1, 0, 0, 0], cmd, grip], dtype=legacy.torch.float32, device=env.device
        )
        _, _, terminated, truncated, info = env.step(action.unsqueeze(0))
        require(not bool(terminated[0]) and not bool(truncated[0]), "Unexpected autoreset")
        row = legacy.read_state(env, fk, q, base, phase, tick * DT, grip, info)
        legacy.enrich(env, fk, geom, fingers, offset, row, q, cmd, base, dz, attempt, correction)
        stem, fruit, sep = legacy.anchor_state(env)
        legacy.put(row, "stem_anchor_w", stem)
        legacy.put(row, "fruit_anchor_w", fruit)
        branch = env.branch_collision_forces()
        row.update({f"contact_robot_{k}_N": v for k, v in branch.items()})
        diagnostics = {
            "anchor_separation_m": sep,
            "branch_robot_force_sum_N": float(sum(branch.values())),
            "branch_max_position_drift_m": max(
                float(np.linalg.norm(legacy.array(obj.data.root_pos_w[0]) - part_init[name]))
                for name, obj in env.branch_objects.items()
            ),
            "grip_center_fruit_x_mm": float(1000 * (row["grip_center_0"] - row["fruit_bbox_center_0"])),
            "fruit_root_displacement_m": float(np.linalg.norm(legacy.vec(row, "fruit_pos") - target)),
        }
        require(all(np.isfinite(v) for v in diagnostics.values()), "Invalid branch telemetry")
        row.update(diagnostics)
        return row

    def record(tick: int, row: dict, stopped: bool) -> None:
        if tick % legacy.SKIP == 0 or stopped:
            video.add(
                env,
                row["t_s"],
                row["phase"],
                legacy.vec(row, "fruit_pos"),
                (row["force_L_N"], row["force_R_N"]),
                row["anchor_separation_m"],
                row["branch_robot_force_sum_N"],
            )

    video = legacy.Videos(folder, case)
    try:
        video.add(env, 0.0, "reset", fruit0, anchor=anchor0)
        rows, outcome = execute(case, plan, valid_init, limits, env.cfg.episode_length_s, step, record)
    finally:
        video.close()
    trace = folder / "trajectory.csv"
    legacy.save_rows(trace, rows)
    result = {
        **{k: v for k, v in case.items() if k not in ("segments", "q0")},
        "protocol": plan["protocol"],
        "stage": plan["stage"],
        "plan_sha256": plan_sha,
        "soft_limits": limits.tolist(),
        "frames_per_camera": video.count,
        "valid_reset": bool(valid_init),
        "sim_fixed_base": bool(env.robot.is_fixed_base),
        "trace_sha256": digest(trace),
        "geometry_sha256": digest(folder / "geometry.json"),
        **measurements(rows, outcome, target[0]),
    }
    require(result["max_branch_position_drift_m"] < 0.001, "Kinematic fixture moved")
    require(not result["sim_fixed_base"], "Expected floating vehicle")
    label = (
        "retained"
        if result["retained_grasp"]
        else ("failed" if result["status"] == "VALID" else result["status"].lower())
    )
    result["video_files"] = {}
    for name in legacy.CAMERAS:
        dest = folder.parent.parent / "videos" / label / f"{case['id']}_{name}.mp4"
        dest.parent.mkdir(parents=True, exist_ok=True)
        (folder / (name + ".mp4")).replace(dest)
        require(dest.stat().st_size > 0, f"Empty video: {name}")
        result["video_files"][name] = str(dest.relative_to(folder.parent.parent))
    for e in outcome["events"]:
        print("[DECISION]", e["step"], e["decision"], e.get("allocation"), flush=True)
    write_json(folder / "summary.json", result)
    print("[CBAG3]", case["id"], result["status"], label, flush=True)


def main(legacy: ModuleType) -> None:
    path = legacy.args.plan
    sha = digest(path)
    plan = check_plan(path)
    require(sha == digest(path), "Plan changed during load")
    case = get_case(plan, legacy.args.case)
    folder = path.parent / "trials" / case["id"]
    folder.mkdir(exist_ok=True, parents=True)
    require(not (folder / "summary.json").exists(), "Refusing to overwrite a completed trial")
    (folder / "failure.txt").unlink(missing_ok=True)
    try:
        env = legacy.create_env(case)
        try:
            with legacy.torch.inference_mode():
                run_case(legacy, env, case, plan, folder, sha)
        finally:
            env.close()
    except BaseException:
        (folder / "failure.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    import branch_xz_run as runtime

    try:
        main(runtime)
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        raise
    finally:
        runtime.app.close()
