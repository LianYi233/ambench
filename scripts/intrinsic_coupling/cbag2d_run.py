#!/usr/bin/env python3
"""Execute a single pre-pull decision and at most one same-scene regrasp."""

from __future__ import annotations

import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
from scipy.spatial.transform import Rotation

from branch_xz_features import CLOSE_STEPS, collision_hit, force_features
from grip_control import CenterCorrection, contact_quality
from grip_geometry import JOINT_NAMES, GripGeometry
from plan import CONTACT_N, DT, ArmFK, digest, require, samples, write_json


def execute(
    case: dict,
    plan: dict,
    valid_init: bool,
    limits: np.ndarray,
    timeout_s: float,
    step: Callable,
    record: Callable,
    decide: Callable,
    retry_path: Callable,
) -> tuple[list[dict], dict]:
    """Run two consecutive segments of one episode, preserving time and guard state."""
    rows = []
    guard = plan["settle_guard"]
    status = "VALID" if valid_init else "INVALID_INIT"
    reason = "ok" if valid_init else "reset_pose_or_anchor_mismatch"
    streak = 0
    event = decision = None
    dx = dz = attempt = 0
    segments = case["segments"]
    require([s["phase"] for s in segments[-3:]] == ["close", "pull", "retain"], "Bad plan suffix")

    for part in (segments[:-2], segments[-2:]):
        if rows:
            # Nothing from the fruit, the branch, or the execution after closure
            # can enter the estimated state. Simulator protection is separate.
            features = force_features(rows[-CLOSE_STEPS:])
            if plan["stage"] == "boundary":
                decision = {"retry": False, "dx_mm": 0, "dz_mm": 0}
            else:
                decision = decide(plan["model"], case["method"], case["level"], features)
            dx, dz = decision["dx_mm"], decision["dz_mm"]
            require(isinstance(decision["retry"], bool), "Invalid action")
            require(dx in (-10, 0, 10) and dz in (-15, 0, 15), "Invalid offset")
            if decision["retry"]:
                attempt = 1
                part = retry_path(dx, dz)
                require(
                    [s["phase"] for s in part] == [
                        "retry_open", "retry_retreat", "retry_shift", "retry_approach",
                        "align", "close", "pull", "retain",
                    ],
                    "Invalid retry sequence",
                )
            else:
                require(dx == dz == 0, "Direct pull cannot have an offset")
            print("[CBAG DECISION]", case["id"], case["method"], attempt, dx, dz, flush=True)
        require(
            len(rows) * DT + sum(s["duration_s"] for s in part) < timeout_s - DT,
            "Episode would exceed simulator timeout",
        )
        for seg in part:
            q = np.asarray(seg["knots"])
            require(
                np.all(q >= limits[:, 0] - 1e-5) and np.all(q <= limits[:, 1] + 1e-5),
                "Sim soft limits violated",
            )
        for phase, q, grip in samples(part):
            tick = len(rows) + 1
            row = step(tick, phase, q, grip, attempt, dz)
            row.update(retry_dx_mm=dx, retry_dz_mm=dz)
            rows.append(row)
            force = row["branch_robot_force_sum_N"]
            if phase == "settle":
                if (
                    row["fruit_root_displacement_m"] > guard["fruit_displacement_m"]
                    or row["anchor_separation_m"] > guard["anchor_separation_m"]
                    or force > guard["branch_robot_contact_N"]
                    or max(row["force_L_N"], row["force_R_N"]) > CONTACT_N
                ):
                    status, reason = "INVALID_INIT", "settle_displacement_or_collision"
            else:
                streak, hit = collision_hit(force, streak, plan["collision_guard"])
                if hit:
                    status = "COLLISION_ABORT"
                    event = {
                        "t_s": row["t_s"], "phase": phase, "reason": hit,
                        "branch_force_sum_N": force, "consecutive_steps": streak,
                    }
            record(tick, row, status != "VALID")
            if status != "VALID":
                break
        if status != "VALID":
            break
    return rows, {
        "status": status,
        "initialization_reason": reason,
        "decision": decision,
        "last_attempt": attempt,
        "retry_executed": bool(attempt),
        "collision_abort": status == "COLLISION_ABORT",
        "collision_event": event,
    }


def summarize(rows: list[dict], outcome: dict, target_x: float) -> dict:
    """Separate first and final attempts, including truncated retries."""
    attempt = outcome["last_attempt"]
    first = [r for r in rows if r["attempt"] == 0 and r["phase"] == "close"]
    post = [r for r in rows if r["attempt"] == attempt and r["phase"] in ("close", "pull", "retain")]
    last = [r for r in post if r["phase"] == "close"]
    pull = [r for r in post if r["phase"] == "pull"]
    retain = [r for r in post if r["phase"] == "retain"]
    settle = [r for r in rows if r["phase"] == "settle"]
    complete = outcome["status"] == "VALID"
    initialized = outcome["status"] != "INVALID_INIT"
    first_ok, last_ok = len(first) == CLOSE_STEPS, len(last) == CLOSE_STEPS
    pulled = len(pull) == round(1.5 / DT) and len(retain) == round(1 / DT)
    require(not complete or (first_ok and last_ok and pulled), "Incomplete valid episode")
    bilateral = [r for r in post if min(r["force_L_N"], r["force_R_N"]) > CONTACT_N]
    stable = round(0.3 / DT)
    held = len(retain) >= stable and all(min(r["force_L_N"], r["force_R_N"]) > CONTACT_N for r in retain[-stable:])
    valid = any(r["valid_grasp"] for r in post)
    pullback = float(1000 * (target_x - rows[-1]["fruit_pos_0"]))
    retained = bool(complete and valid and held and pullback >= 20 and rows[-1]["anchor_separation_m"] > 0.02)
    drift = rotation = None
    if bilateral:
        position = np.array([[r[f"fruit_relative_center_{i}"] for i in range(3)] for r in bilateral])
        quats = np.array([[r[f"fruit_relative_quat_{i}"] for i in range(4)] for r in bilateral])
        orientation = Rotation.from_quat(quats)
        drift = float(1000 * np.linalg.norm(position - position[0], axis=1).max())
        rotation = float(np.degrees((orientation[0].inv() * orientation).magnitude()).max())
    motors = [r["motor_max_fraction"] for r in rows if r["motor_max_fraction"] is not None]
    observed = bool(pull) and all(
        r["motor_max_fraction"] is not None and r["motor_upper_sat_fraction"] is not None for r in pull
    )
    result = {
        **outcome,
        "elapsed_s": rows[-1]["t_s"],
        "valid_grasp": bool(valid) if initialized else None,
        "retained_grasp": retained if initialized else None,
        "physical_retention_label": retained if complete else None,
        "closure_complete": first_ok,
        "final_closure_complete": last_ok,
        "pull_complete": pulled,
        "final_bilateral": held if complete else None,
        "final_fruit_pullback_mm": pullback,
        "first_contact_quality": contact_quality(first) if first_ok else None,
        "observable_closure_features": force_features(first) if first_ok else None,
        "final_closure_features": force_features(last) if last_ok else None,
        "max_relative_translation_mm_during_bilateral": drift,
        "max_relative_rotation_deg_during_bilateral": rotation,
        "max_settle_fruit_displacement_m": max(r["fruit_root_displacement_m"] for r in settle),
        "max_settle_anchor_separation_m": max(r["anchor_separation_m"] for r in settle),
        "max_branch_robot_force_sum_N": max(r["branch_robot_force_sum_N"] for r in rows),
        "max_branch_position_drift_m": max(r["branch_max_position_drift_m"] for r in rows),
        "branch_contact_step_count": sum(r["branch_robot_force_sum_N"] > CONTACT_N for r in rows),
        "final_anchor_separation_m": rows[-1]["anchor_separation_m"],
        "attachment_separation_proxy": any(r["anchor_separation_m"] > 0.02 for r in rows),
        "joint_break_event_observed": None,
        "peak_force_L_N": max(r["force_L_N"] for r in rows),
        "peak_force_R_N": max(r["force_R_N"] for r in rows),
        "max_base_pos_error_m": max(r["base_pos_error_m"] for r in rows),
        "max_base_angle_error_deg": max(r["base_angle_error_deg"] for r in rows),
        "max_motor_fraction": max(motors, default=None),
        "motor_upper_sat_steps": sum((r["motor_upper_sat_fraction"] or 0) > 0 for r in rows),
        "pull_motor_peak_fraction": max(r["motor_max_fraction"] for r in pull) if observed else None,
        "pull_motor_upper_sat_steps": sum(r["motor_upper_sat_fraction"] > 0 for r in pull) if observed else None,
        "pull_base_angle_peak_deg": max((r["base_angle_error_deg"] for r in pull), default=None),
        "peak_peduncle_robot_force_N": max(r["contact_robot_Peduncle_N"] for r in rows),
        "peak_main_branch_robot_force_N": max(r["contact_robot_BranchMain_N"] for r in rows),
        "peak_lateral_branch_robot_force_N": max(r["contact_robot_BranchLateral_N"] for r in rows),
    }
    for label, index in (("first", 0), ("last", attempt)):
        align = [r for r in rows if r["phase"] == "align" and r["attempt"] == index]
        ref = align[-1] if len(align) == round(0.1 / DT) else {}
        for field in ("center_fruit_x_mm", "center_fruit_z_mm", "center_error_mm", "pose_error_deg"):
            result[f"{label}_close_{field}"] = ref.get(f"grip_{field}")
        if label == "first":
            result["preclosure_anchor_separation_m"] = ref.get("anchor_separation_m")
    return result


def run_case(legacy: ModuleType, env: object, case: dict, plan: dict, folder: Path, plan_sha: str) -> None:
    from cbag2d_plan import retry_segments
    from cbag2d_policy import decide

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

    def step(tick: int, phase: str, q: np.ndarray, grip: float, attempt: int, dz: int) -> dict:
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
                env, row["t_s"], row["phase"], legacy.vec(row, "fruit_pos"),
                (row["force_L_N"], row["force_R_N"]), row["anchor_separation_m"], row["branch_robot_force_sum_N"],
            )

    video = legacy.Videos(folder, case)
    try:
        video.add(env, 0.0, "reset", fruit0, anchor=anchor0)
        rows, outcome = execute(
            case, plan, valid_init, limits, env.cfg.episode_length_s, step, record, decide,
            lambda dx, dz: retry_segments(fk, case, dx, dz),
        )
    finally:
        video.close()
    legacy.save_rows(folder / "trajectory.csv", rows)
    result = {
        **{k: v for k, v in case.items() if k not in ("segments", "q0")},
        "protocol": plan["protocol"],
        "stage": plan["stage"],
        "plan_sha256": plan_sha,
        "frames_per_camera": video.count,
        "reset_fruit_error_m": float(np.linalg.norm(fruit0 - target)),
        "reset_anchor_separation_m": anchor0,
        "sim_fixed_base": bool(env.robot.is_fixed_base),
        **summarize(rows, outcome, target[0]),
    }
    require(result["max_branch_position_drift_m"] < 0.001, "Kinematic fixture moved")
    status, label = result["status"], result["retained_grasp"]
    result["video_tag"] = legacy.outcome_tag(status, label)
    result["video_files"] = legacy.video_paths(case["id"], status, label)
    for name, relative in result["video_files"].items():
        destination = folder.parent.parent / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        (folder / (name + ".mp4")).replace(destination)
        require(destination.stat().st_size > 0, f"Empty video {destination}")
    write_json(folder / "summary.json", result)
    print("[CBAG RESULT]", case["id"], status, result["video_tag"], flush=True)


def main(legacy: ModuleType) -> None:
    from cbag2d_plan import check_plan

    path = legacy.args.plan
    identity = digest(path)
    plan = check_plan(path)
    require(identity == digest(path), "Plan changed during validation")
    case = next((c for c in plan["cases"] if c["id"] == legacy.args.case), None)
    require(case is not None, "Unknown case")
    folder = path.parent / "trials" / case["id"]
    folder.mkdir(parents=True, exist_ok=True)
    require(not (folder / "summary.json").exists(), "Refusing to overwrite completed trial")
    (folder / "failure.txt").unlink(missing_ok=True)
    try:
        for status, label in (("VALID", True), ("VALID", False), ("COLLISION_ABORT", False), ("INVALID_INIT", None)):
            for relative in legacy.video_paths(case["id"], status, label).values():
                (path.parent / relative).unlink(missing_ok=True)
        for name in legacy.CAMERAS:
            (folder / (name + ".mp4")).unlink(missing_ok=True)
        env = legacy.create_env(case)
        try:
            with legacy.torch.inference_mode():
                run_case(legacy, env, case, plan, folder, identity)
        finally:
            env.close()
    except BaseException:
        (folder / "failure.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    # The archived runner owns CLI parsing, AppLauncher and the contact setup.
    # Import it only here so CPU tests never initialize Isaac or parse its CLI.
    import branch_xz_run as runtime

    try:
        main(runtime)
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        raise
    finally:
        runtime.app.close()
