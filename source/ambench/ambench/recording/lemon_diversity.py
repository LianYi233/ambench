# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Bounded, paired lemon demonstrations with measured state feedback.

Import after AppLauncher. An intervention changes a state transition after its
observation/action pair has been recorded. Its effect is read from the next
normal physics step, never from potentially stale velocity-write caches.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ambench.diversity_protocol import validate_plan
from ambench.policies.scripted.lemon_harvesting_adaptive import (
    LemonHarvestingAdaptivePolicy,
)

TRACE_FIELDS = (
    "ee_pos",
    "ee_quat",
    "base_pos",
    "base_quat",
    "base_lin_vel",
    "base_ang_vel",
    "gripper_width",
    "gripper_contact_force_n",
    "arm_joint_pos",
    "arm_joint_vel",
    "lemon_pos",
    "container_pos",
)


def _vector(value: Any) -> list[float]:
    array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    array = np.asarray(array, dtype=float).reshape(-1)
    if not np.isfinite(array).all():
        raise ValueError("Non-finite measured telemetry in supplemental collection.")
    return array.tolist()


def _fingerprint(value: Any) -> str:
    # Micrometre precision removes representational noise without hiding a new layout.
    def rounded(item: Any) -> Any:
        if isinstance(item, dict):
            return {key: rounded(data) for key, data in sorted(item.items())}
        if isinstance(item, list):
            return [rounded(data) for data in item]
        return round(item, 6) if isinstance(item, float) else item

    return hashlib.sha256(json.dumps(rounded(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def run_lemon_diversity_collection(
    env: Any,
    recorder: Any,
    plan: dict,
    output_dir: Path,
    simulation_app: Any,
    energy_log: Any,
    rate_limiter: Any = None,
) -> int:
    """Attempt every declared condition once, saving successful valid demos only.

    Failed attempts retain numeric traces, the intervention, reasons and energy.
    This function never retries a difficult condition with a different seed.
    """
    validate_plan(plan)
    env = env.unwrapped
    if env.num_envs != 1 or not math.isclose(float(env.step_dt), 1.0 / plan["step_hz"], abs_tol=1e-8):
        raise ValueError("Paired collection requires one environment and the declared 120 Hz physics/control rate.")
    if env.cfg.robot_profile.robot.robot_id != "fa_hexa" or env.battery is None or energy_log is None:
        raise ValueError("Paired collection requires FA-Hexa with battery accounting.")
    if recorder.save_failed_episodes:
        raise ValueError("Failed demonstrations must not be mixed into the training LeRobot dataset.")
    if not getattr(env, "_enable_gripper_contacts", False):
        raise ValueError("Paired collection requires AMBENCH_GRIPPER_CONTACTS=1.")
    if not getattr(env, "_strict_success", False):
        raise ValueError("Paired collection requires AMBENCH_STRICT_SUCCESS=1 for all conditions.")
    if getattr(env, "base_link_idx", None) != 0:
        raise ValueError("The observed FA-Hexa base must be the articulation root body (index 0).")
    if not callable(getattr(env.robot, "write_root_link_velocity_to_sim", None)):
        raise RuntimeError(
            "This Isaac Lab version lacks write_root_link_velocity_to_sim; no COM-velocity fallback is used."
        )

    output_dir = Path(output_dir)
    (output_dir / "diversity_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    protocol = {
        "schema_version": 1,
        "step_dt_s": float(env.step_dt),
        "strict_task_success": True,
        "intervention": "Single additive world root-link velocity impulse during a recorded state transition.",
        "observation": "Its response is measured after the next normal physics step; no synthetic observation patch.",
        "energy": "The external impulse is not charged to the battery; subsequent robot actuation is logged.",
        "selection": "One attempt per planned case; only successful, valid conditions enter LeRobot.",
        "failed_attempts": "Numeric feedback/telemetry and energy are retained; failed videos are not training data.",
        "policy": "State-gated original geometric waypoints; not a learned or optimal whole-body controller.",
    }
    (output_dir / "diversity_runtime.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    group_signatures: dict[str, tuple[str, str]] = {}
    saved_count = 0
    env_ids = torch.tensor([0], dtype=torch.long, device=env.device)

    with (output_dir / "diversity_trials.jsonl").open("x", encoding="utf-8") as trials_file, (
        output_dir / "feedback_steps.jsonl"
    ).open("x", encoding="utf-8") as steps_file, torch.inference_mode():
        for case in plan["trials"]:
            if not simulation_app.is_running() or env.sim.is_stopped():
                break
            trial_id = case["trial_id"]
            row: dict[str, Any] = {
                **case,
                "completed": False,
                "success": False,
                "task_success": False,
                "saved_episode_index": None,
                "termination_reason": "not_started",
                "scene_signature": "",
                "waypoint_signature": "",
                "intervention": {"applied": False},
                "events": {"close_s": None, "reopen_s": None},
                "held_steps": 0,
                "decision_steps": 0,
                "executed_steps": 0,
                "video_path": None,
                "battery": None,
            }
            energy_started = False
            started = False
            error: BaseException | None = None
            print(f"[DIVERSITY] trial={trial_id} group={case['group_id']} condition={case['condition']}", flush=True)
            try:
                # Every case is explicitly reset, even after DirectRLEnv auto-reset.
                obs, _ = env.reset(seed=case["pair_seed"])
                recorder.reset([0])
                energy_log.start(trial_id, 0, env.battery.snapshot())
                energy_started = True
                started = True
                initial = obs["policy"][0]
                missing = [key for key in TRACE_FIELDS if key not in initial]
                if missing:
                    raise ValueError(f"Missing supplemental telemetry: {missing}")
                root_link = env.robot.data.root_link_state_w[0]
                world_base = initial["base_pos"] + env.scene.env_origins[0]
                if not torch.allclose(root_link[:3], world_base, atol=1e-5, rtol=0):
                    raise ValueError("The observed base link must be the articulation root link for this protocol.")
                row["initial_state"] = {key: _vector(initial[key]) for key in TRACE_FIELDS}
                scene = {
                    key: _vector(initial[key])
                    for key in (
                        "ee_pos",
                        "ee_quat",
                        "base_pos",
                        "base_quat",
                        "gripper_width",
                        "arm_joint_pos",
                        "lemon_pos",
                        "container_pos",
                    )
                }
                scene["lime_positions"] = [
                    _vector(lime.data.root_pos_w[0] - env.scene.env_origins[0]) for lime in env.lime_objects
                ]
                row["initial_scene"] = scene
                row["scene_signature"] = _fingerprint(scene)

                # Layout rejection sampling cannot consume the trajectory RNG stream.
                random.seed(case["trajectory_seed"])
                np.random.seed(case["trajectory_seed"])
                torch.manual_seed(case["trajectory_seed"])
                policy = LemonHarvestingAdaptivePolicy(env=env, inject_noise=False)
                row["expert_config"] = policy.config_dict()
                policy.generate_trajectory(obs, 0)
                policy.trajectory_generated = True
                waypoints = [
                    {"t": int(w.t), "xyz": _vector(w.xyz), "quat": _vector(w.quat), "gripper": float(w.gripper)}
                    for w in policy.waypoints
                ]
                row["waypoints"] = waypoints
                row["waypoint_signature"] = _fingerprint(waypoints)
                signatures = (row["scene_signature"], row["waypoint_signature"])
                expected = group_signatures.setdefault(case["group_id"], signatures)
                if signatures != expected:
                    raise ValueError("A paired case reset to different geometry or waypoints; refusing to collect it.")
                previous_gripper = 1.0
                pending_observation = False
                max_steps = int(math.ceil(float(env.cfg.episode_length_s) / float(env.step_dt))) + 1

                while row["executed_steps"] < max_steps:
                    if not simulation_app.is_running() or env.sim.is_stopped():
                        row["termination_reason"] = "simulation_stopped"
                        break
                    actions = policy.advance(obs, 0)
                    diagnostics = dict(policy.diagnostics)
                    current = obs["policy"][0]
                    trace = {
                        **diagnostics,
                        "trial_id": trial_id,
                        "recorded_frame_index": row["executed_steps"] if not policy.failed else None,
                        "command_executed": not policy.failed,
                        "observation": {key: _vector(current[key]) for key in TRACE_FIELDS},
                    }
                    steps_file.write(json.dumps(trace, allow_nan=False) + "\n")
                    if policy.failed:
                        row["completed"] = True
                        row["termination_reason"] = str(policy.failure_reason)
                        break
                    row["held_steps"] += int(bool(diagnostics.get("held", False)))
                    row["decision_steps"] += int(
                        bool(diagnostics.get("held", False)) and not bool(diagnostics.get("stable", True))
                    )
                    time_s = row["executed_steps"] * float(env.step_dt)
                    gripper = float(actions[0, -1].item())
                    if row["events"]["close_s"] is None and previous_gripper >= 0 and gripper < 0:
                        row["events"]["close_s"] = time_s
                    if row["events"]["close_s"] is not None and previous_gripper <= 0 and gripper > 0:
                        row["events"]["reopen_s"] = time_s
                    previous_gripper = gripper

                    # Camera, state and action all describe the same pre-transition sample.
                    recorder.add_step(obs["policy"], actions)
                    trigger = case["trigger_virtual_step"]
                    if (
                        trigger is not None
                        and not row["intervention"]["applied"]
                        and (int(diagnostics["virtual_before"]) == trigger)
                    ):
                        before = env.robot.data.root_link_state_w[0, 7:13].clone()
                        delta = torch.tensor(
                            case["world_delta_velocity_m_s"] + case["world_delta_angular_velocity_rad_s"],
                            device=env.device,
                            dtype=before.dtype,
                        )
                        written = before + delta
                        env.robot.write_root_link_velocity_to_sim(written.unsqueeze(0), env_ids=env_ids)
                        row["intervention"] = {
                            "applied": True,
                            "virtual_step": trigger,
                            "call_index": row["executed_steps"],
                            "time_s": time_s,
                            "before_linear_velocity_m_s": _vector(before[:3]),
                            "before_angular_velocity_rad_s": _vector(before[3:]),
                            "written_linear_velocity_m_s": _vector(written[:3]),
                            "written_angular_velocity_rad_s": _vector(written[3:]),
                            "observed_next_linear_velocity_m_s": None,
                            "observed_next_angular_velocity_rad_s": None,
                            "observed_next_time_s": None,
                        }
                        pending_observation = True
                        print(
                            f"  [PULSE] virtual_step={trigger} delta_velocity={case['world_delta_velocity_m_s']}",
                            flush=True,
                        )
                    obs, _, terminated, truncated, info = env.step(actions)
                    row["executed_steps"] += 1
                    energy_log.sample(trial_id, info["battery"])
                    done = bool(terminated[0].item()) or bool(truncated[0].item())
                    if pending_observation and not done:
                        measured = obs["policy"][0]
                        row["intervention"].update({
                            "observed_next_linear_velocity_m_s": _vector(measured["base_lin_vel"]),
                            "observed_next_angular_velocity_rad_s": _vector(measured["base_ang_vel"]),
                            "observed_next_time_s": row["executed_steps"] * float(env.step_dt),
                        })
                        pending_observation = False
                    if done:
                        row["completed"] = True
                        row["task_success"] = bool(terminated[0].item())
                        row["success_criteria"] = {
                            name: bool(values[0].item()) for name, values in info.get("success_criteria", {}).items()
                        }
                        pulse_valid = trigger is None or (
                            row["intervention"]["applied"]
                            and row["intervention"].get("observed_next_time_s") is not None
                        )
                        strict_success = row["task_success"] and all(
                            row["success_criteria"].get(key, False)
                            for key in ("lemon_grasped_and_detached", "lemon_delivered_released")
                        )
                        gates_valid = set(policy.summary()["released_gates"]) == {
                            "approach",
                            "close",
                            "pull",
                            "release",
                        }
                        events_valid = all(value is not None for value in row["events"].values())
                        row["success"] = strict_success and pulse_valid and gates_valid and events_valid
                        row["termination_reason"] = (
                            "success"
                            if row["success"]
                            else "feedback_or_intervention_unverified" if strict_success else "timeout"
                        )
                        # Returned obs may already be the auto-reset next trial: do not record it.
                        break
                    if rate_limiter is not None:
                        rate_limiter.sleep(env)
                    if row["executed_steps"] % 600 == 0:
                        steps_file.flush()
                        print(
                            "  [DIVERSITY]"
                            f" steps={row['executed_steps']} virtual={policy.nominal_step} held={row['held_steps']}",
                            flush=True,
                        )
                else:
                    row["completed"] = True
                    row["termination_reason"] = "bounded_step_limit"

                row["expert_summary"] = policy.summary()

                if row["success"]:
                    recorder.finish_episode(0, success=True)
                    if recorder.successful_episode_count != saved_count + 1:
                        raise RuntimeError("A successful trial did not create exactly one saved LeRobot episode.")
                    row["saved_episode_index"] = saved_count
                    row["video_path"] = f"videos/scripted-ee_camera-env0-eps{saved_count}.mp4"
                    saved_count += 1
                else:
                    recorder.finish_episode(0, success=False)
            except (KeyboardInterrupt, Exception) as exc:
                error = exc
                row["success"] = False
                row["completed"] = False
                row["termination_reason"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "runtime_error"
                row["error"] = f"{type(exc).__name__}: {exc}"
                recorder.reset([0])
            finally:
                if energy_started:
                    row["battery"] = energy_log.finish(
                        trial_id,
                        success=row["success"],
                        termination_reason=row["termination_reason"],
                        completed=row["completed"],
                        saved_episode_index=row["saved_episode_index"],
                    )
                row["started"] = started
                trials_file.write(json.dumps(row, allow_nan=False) + "\n")
                trials_file.flush()
                steps_file.flush()
                print(
                    "  [RESULT]"
                    f" success={row['success']} reason={row['termination_reason']} saved={row['saved_episode_index']}",
                    flush=True,
                )
            if error is not None:
                raise error
            if not row["completed"]:
                break
    return saved_count
