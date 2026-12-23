# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Evaluate served OpenPI AM bench policies on Isaac Lab tasks."""

from __future__ import annotations

"""Launch Isaac Sim Simulator first."""

import argparse
import collections
import itertools
import os
import socket
from urllib.parse import urlparse

from isaaclab.app import AppLauncher

from ambench.energy_logging import EnergyLog, add_battery_args, configure_battery
from ambench_learn.eval.common import (
    EvalBatch,
    add_common_eval_args,
    build_common_eval_metadata,
    configure_env_cfg,
    make_scene_camera_cfg,
    resolve_eval_output_dir,
    run_evaluation_batches,
    validate_common_eval_args,
    validate_video_camera_names,
    wrap_video,
)
from ambench_learn.eval.lemon_initialization import initialization_metadata, validated_reset
from ambench_learn.eval.protocol import (
    TaskDiagnosticsLog,
    add_energy_protocol_args,
    classify_step_outcome,
    mark_unfinished_rollouts,
    validate_energy_protocol_args,
)
from ambench_learn.eval.run import EvalRun

# add argparse arguments
parser = argparse.ArgumentParser(description="Evaluate OpenPI policies zero-shot on Isaac Lab environments.")
add_common_eval_args(parser)
add_battery_args(parser)
add_energy_protocol_args(parser)
parser.add_argument(
    "--ee-only",
    action="store_true",
    help="Only send end-effector camera to OpenPI.",
)

parser.add_argument(
    "--force-aware",
    action="store_true",
    help="Send the two measured lemon contact-force magnitudes to a force-aware policy.",
)
parser.add_argument(
    "--flight-aware",
    action="store_true",
    help="Append measured UAV pose and velocities to the policy state.",
)
parser.add_argument(
    "--wholebody",
    action="store_true",
    help="Use the 25D lemon policy and directly execute 12D base, arm and gripper targets.",
)
parser.add_argument(
    "--wholebody-d",
    choices=("D0", "D1", "D2"),
    help="Opt into full paired v2 evaluation via wholebody.sh compare-d.",
)
parser.add_argument(
    "--ik-w",
    choices=("W0", "W1", "W2", "W3", "W4"),
    help="Paired EE-Flight IK weight comparison via scripts/flight_aware/ik_w.sh.",
)
parser.add_argument(
    "--controlled-delivery",
    action="store_true",
    help="Require an intentional opening and a measured release at the bin for an isolated IK W trial.",
)
parser.add_argument(
    "--expected-checkpoint",
    type=str,
    default=None,
    help="Fail before environment creation if the connected policy advertises a different checkpoint path.",
)
parser.add_argument("--prompt", type=str, default=None, help="Language instruction prompt (required).")
parser.add_argument(
    "--host",
    type=str,
    default="localhost",
    help="Host running the remote OpenPI policy server.",
)
parser.add_argument(
    "--port",
    type=int,
    default=8000,
    help="Port used by the remote OpenPI policy server.",
)
parser.add_argument(
    "--n-action-steps",
    type=int,
    default=8,
    help="Number of low-rate policy actions to execute before replanning.",
)
parser.add_argument(
    "--policy-target-hz",
    type=int,
    default=None,
    help="Policy action rate. If set below env rate, each low-rate action is expanded to env-rate actions.",
)
parser.add_argument(
    "--policy-id",
    type=str,
    default=None,
    help="Optional human-readable identifier for the policy served at --host/--port.",
)
parser.add_argument(
    "--connect-timeout-s",
    type=float,
    default=10.0,
    help="Maximum time to wait for the policy server TCP connection before starting Isaac Sim.",
)
parser.add_argument(
    "--tracking-stride",
    type=int,
    default=1,
    help="Record controller tracking every N simulator steps; criteria and battery accounting still run every step.",
)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()
try:
    validate_common_eval_args(args_cli)
    validate_energy_protocol_args(args_cli, os.environ)
except ValueError as error:
    parser.error(str(error))
if not args_cli.prompt:
    parser.error("--prompt is required.")
if args_cli.controlled_delivery and not (
    args_cli.ik_w
    and args_cli.num_rollouts == 1
    and args_cli.seed in (2290, *range(2300, 2305), *range(2400, 2430))
    and args_cli.release_force_threshold_n == 0.05
    and args_cli.delivery_confirm_s == 0.3
    and args_cli.battery_capacity_wh == 100
    and args_cli.battery_initial_soc == 1
):
    parser.error("--controlled-delivery requires the single-scene W protocol. Use ik_w.sh controlled.")
if args_cli.ik_w and not (
    not args_cli.wholebody
    and not args_cli.wholebody_d
    and args_cli.task == "LemonHarvesting-Am-FAHexa-Abs-PID-Direct-v0"
    and args_cli.ee_only
    and args_cli.flight_aware
    and not args_cli.force_aware
    and args_cli.evaluation_protocol == "energy_budget"
    and args_cli.expected_checkpoint
    and args_cli.num_envs == 1
    and (args_cli.controlled_delivery or (args_cli.seed, args_cli.num_rollouts) in ((2290, 1), (2300, 5), (2400, 30)))
    and not args_cli.disturbance
    and args_cli.n_action_steps == 25
    and args_cli.policy_target_hz == 20
):
    parser.error("--ik-w requires the paired EE-Flight energy protocol. Use ik_w.sh compare.")
if args_cli.wholebody_d and not (
    args_cli.wholebody
    and args_cli.expected_checkpoint
    and args_cli.num_envs == 1
    and args_cli.seed is not None
    and args_cli.seed >= 0
    and args_cli.n_action_steps == 25
    and args_cli.policy_target_hz == 20
):
    parser.error("--wholebody-d needs one seeded WholeBody env, checkpoint, 25 targets and 20 Hz.")
if args_cli.wholebody:
    if args_cli.task != "LemonHarvesting-Am-FAHexa-Abs-PID-Direct-v0":
        parser.error("--wholebody requires LemonHarvesting-Am-FAHexa-Abs-PID-Direct-v0.")
    if not (args_cli.ee_only and args_cli.flight_aware) or args_cli.force_aware:
        parser.error("--wholebody requires --ee-only --flight-aware and does not use --force-aware.")
    if args_cli.evaluation_protocol != "energy_budget":
        parser.error("--wholebody requires --evaluation-protocol energy_budget with reset validation.")
if args_cli.force_aware and os.environ.get("AMBENCH_GRIPPER_CONTACTS") != "1":
    parser.error("--force-aware requires AMBENCH_GRIPPER_CONTACTS=1.")
if args_cli.n_action_steps < 1:
    parser.error(f"--n-action-steps must be >= 1, got {args_cli.n_action_steps}")
if args_cli.policy_target_hz is not None and args_cli.policy_target_hz < 1:
    parser.error(f"--policy-target-hz must be >= 1, got {args_cli.policy_target_hz}")
if args_cli.connect_timeout_s <= 0:
    parser.error(f"--connect-timeout-s must be > 0, got {args_cli.connect_timeout_s}")
if args_cli.tracking_stride < 1:
    parser.error("--tracking-stride must be at least 1.")

# Fail before launching Isaac Sim when the configured policy server cannot be reached.
parsed_host = urlparse(args_cli.host if "://" in args_cli.host else f"//{args_cli.host}")
socket_host = parsed_host.hostname or args_cli.host
socket_port = parsed_host.port or args_cli.port
try:
    with socket.create_connection((socket_host, socket_port), timeout=args_cli.connect_timeout_s) as probe:
        if args_cli.wholebody_d or args_cli.ik_w:
            # A bare TCP close would cause a misleading WebSocket handshake error in the server log.
            probe.sendall(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            with probe.makefile("rb") as response:
                if response.readline(256).split()[1:2] != [b"200"]:
                    parser.error("This comparison requires a healthy paired server.")
except OSError as error:
    parser.error(f"Could not connect to OpenPI server at {socket_host}:{socket_port}: {error}")

# Launch the simulator.
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli, multi_gpu=False)
simulation_app = app_launcher.app

"""Rest everything follows."""

from typing import Any

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
import numpy as np
import torch
from isaaclab_tasks.utils import parse_env_cfg
from openpi_client import websocket_client_policy

import ambench.tasks  # noqa: F401
from ambench.evaluation import SuccessCriteriaTracker
from ambench.recording import RecordVideo
from ambench_learn.data.action_resampling import compute_stride
from ambench_learn.data.action_semantics import BASE_JOINT_ABSOLUTE, BASE_JOINT_ABSOLUTE_DIM
from ambench_learn.data.action_semantics import (
    resolve_eval_action_semantics as _resolve_eval_action_semantics,
)
from ambench_learn.policies.pi.eval_utils import (
    build_openpi_example,
    default_action_for_env,
    expand_policy_actions,
    validate_openpi_state_metadata,
)

if args_cli.wholebody_d:
    # Experiment modules are provided by the compare-d launcher only.
    import wb_d
if args_cli.ik_w:
    import ik_w

# set numpy print options
np.set_printoptions(precision=4, suppress=True, floatmode="fixed")


def _run_rollout_batch(
    args: argparse.Namespace,
    client: Any,
    env: Any,
    eval_run: EvalRun,
    batch: EvalBatch,
    action_semantics: str,
    max_timesteps: int | None,
    energy_log: EnergyLog | None = None,
    task_diagnostics_log: TaskDiagnosticsLog | None = None,
) -> bool:
    num_envs = env.unwrapped.num_envs
    env_indices = list(range(num_envs))
    tracked_env_indices = list(range(batch.size))
    if args.evaluation_protocol == "energy_budget":
        if task_diagnostics_log is None:
            raise RuntimeError("Energy rollouts require an initialization log destination.")
        raw_obs = validated_reset(
            env.unwrapped, simulation_app, action_semantics, batch, task_diagnostics_log.path.parent
        )
        if isinstance(env, RecordVideo):
            env.start_recording_episode()
    elif batch.seed is None:
        raw_obs, _ = env.reset()
    else:
        raw_obs, _ = env.reset(seed=batch.seed)

    # Begin paired motion and IK logging only after the neutral initialization check.
    d_trial = wb_d.Trial(args.wholebody_d, batch.seed, raw_obs) if args.wholebody_d else None

    w_trial = (
        ik_w.Trial(
            args.ik_w,
            batch.seed,
            raw_obs,
            env.unwrapped,
            task_diagnostics_log.path.parent,
            controlled=args.controlled_delivery,
        )
        if args.ik_w
        else None
    )
    paired_trial = w_trial or d_trial

    # AMBENCH_VIDEO_SUCCESS_LABEL
    video_episode_ids = list(env.episode_ids) if isinstance(env, RecordVideo) else None

    action_plans: list[collections.deque[torch.Tensor]] = [collections.deque() for _ in env_indices]
    success = [False for _ in env_indices]
    done = [env_index not in tracked_env_indices for env_index in env_indices]
    executed_steps = [0 for _ in env_indices]
    termination_reasons = [
        ("not_evaluated" if done[env_index] else ("running" if max_timesteps is None else "timeout"))
        for env_index in env_indices
    ]
    success_criteria = [SuccessCriteriaTracker(env_index=env_index) for env_index in env_indices]
    latest_tracking: list[dict[str, Any] | None] = [None for _ in env_indices]
    latest_diagnostics: list[dict[str, Any] | None] = [None for _ in env_indices]
    for env_index in tracked_env_indices:
        eval_run.start_rollout(rollout_idx=batch.start + env_index, batch_env_index=env_index)
        if energy_log is not None:
            energy_log.start(batch.start + env_index, env_index, env.unwrapped.battery.snapshot())

    stop_evaluation = False
    steps = itertools.count() if max_timesteps is None else range(max_timesteps)
    rollout_error: Exception | KeyboardInterrupt | None = None
    try:
        for step in steps:
            if not simulation_app.is_running() or simulation_app.is_exiting():
                stop_evaluation = True
                mark_unfinished_rollouts(termination_reasons, done, "app_stopped")
                break
            if all(done):
                break

            # Refill per-environment plans as needed and assemble the next action batch.
            action_rows = []
            for env_index in env_indices:
                if done[env_index]:
                    action_row = default_action_for_env(
                        env,
                        action_semantics=action_semantics,
                        env_index=env_index,
                    )
                else:
                    if not action_plans[env_index]:
                        example = build_openpi_example(
                            raw_obs,
                            env,
                            env_index=env_index,
                            action_semantics=action_semantics,
                            prompt=args.prompt,
                            force_aware=args.force_aware,
                            flight_aware=args.flight_aware,
                            wholebody=args.wholebody,
                        )
                        if args.ee_only:
                            example.pop("am_bench/base_image", None)
                        output = (
                            paired_trial.infer(client, example, step)
                            if paired_trial is not None
                            else client.infer(example)
                        )
                        actions = np.asarray(output["actions"], dtype=np.float32).copy()
                        action_plans[env_index] = expand_policy_actions(
                            actions,
                            env,
                            action_semantics=action_semantics,
                            n_action_steps=int(args.n_action_steps),
                            action_execution_stride=int(args.action_execution_stride),
                            env_index=env_index,
                        )
                        if d_trial is not None:
                            action_plans[env_index] = d_trial.apply(actions, action_plans[env_index])
                    action_row = action_plans[env_index].popleft()
                action_rows.append(action_row.reshape(env.action_space.shape[-1]))
            actions_env = torch.stack(action_rows, dim=0).to(device=env.unwrapped.device, dtype=torch.float32)

            # Invalid policy output must not poison the physical state or energy of
            # the other vector environments. This trial ends at its last valid step.
            invalid_actions = ~torch.isfinite(actions_env).flatten(start_dim=1).all(dim=1)
            for env_index in tracked_env_indices:
                if not done[env_index] and bool(invalid_actions[env_index].item()):
                    done[env_index] = True
                    termination_reasons[env_index] = "nonfinite_action"
                    actions_env[env_index] = default_action_for_env(
                        env,
                        action_semantics=action_semantics,
                        env_index=env_index,
                    ).reshape(env.action_space.shape[-1])
            if all(done):
                break

            raw_obs, reward, terminated, truncated, info = (
                w_trial.step(env, actions_env, raw_obs, step) if w_trial is not None else env.step(actions_env)
            )
            stepped_env_indices = [env_index for env_index in tracked_env_indices if not done[env_index]]
            if energy_log is not None:
                for env_index in stepped_env_indices:
                    # info is captured before Isaac Lab's internal terminal reset.
                    energy_log.sample(batch.start + env_index, info["battery"])

            # Update per-environment tracking and completion state.
            for env_index in tracked_env_indices:
                if done[env_index]:
                    continue

                executed_steps[env_index] += 1
                success_criteria[env_index].update(info)
                episode_done = bool(terminated[env_index].item()) or bool(truncated[env_index].item())
                task_success = bool(info["task_success"][env_index].item()) if "task_success" in info else None
                battery_depleted = (
                    bool(info["battery_depleted"][env_index].item()) if "battery_depleted" in info else None
                )
                if task_diagnostics_log is not None:
                    latest_diagnostics[env_index] = task_diagnostics_log.sample(
                        rollout_idx=batch.start + env_index,
                        env_index=env_index,
                        timestep=executed_steps[env_index],
                        time_s=float(info["battery"]["elapsed_s"][env_index].item()),
                        snapshot=info["task_diagnostics"],
                        terminal=episode_done,
                        task_success=bool(task_success),
                        battery_depleted=bool(battery_depleted),
                    )
                    if paired_trial is not None:
                        paired_trial.sample(raw_obs, latest_diagnostics[env_index], info["battery"])
                if (
                    eval_run.tracking_enabled
                    and not episode_done
                    and (executed_steps[env_index] == 1 or executed_steps[env_index] % args.tracking_stride == 0)
                ):
                    latest_tracking[env_index] = eval_run.record_timestep(
                        env=env,
                        raw_obs=raw_obs,
                        rollout_idx=batch.start + env_index,
                        timestep=executed_steps[env_index],
                        env_index=env_index,
                        batch_env_index=env_index,
                    )

                step_success, step_done, reason = classify_step_outcome(
                    terminated=bool(terminated[env_index].item()),
                    truncated=bool(truncated[env_index].item()),
                    task_success=task_success,
                    battery_depleted=battery_depleted,
                    energy_budget=args.evaluation_protocol == "energy_budget",
                )
                if step_done:
                    success[env_index] = step_success
                    done[env_index] = True
                    termination_reasons[env_index] = reason

            representative_env = next(
                (env_index for env_index in tracked_env_indices if latest_tracking[env_index] is not None),
                tracked_env_indices[0],
            )
            mean_reward = sum(float(reward[env_index].item()) for env_index in stepped_env_indices) / len(
                stepped_env_indices
            )
            eval_run.print_progress(
                rollout_batch=batch.label(),
                step=step + 1,
                active=(
                    sum(not done[index] for index in tracked_env_indices),
                    batch.size,
                ),
                reward=mean_reward,
                tracking_record=latest_tracking[representative_env],
                tracking_env_index=representative_env,
                progress_every=args.progress_every,
            )

    except (Exception, KeyboardInterrupt) as error:
        rollout_error = error
        reason = "interrupted" if isinstance(error, KeyboardInterrupt) else "evaluation_error"
        mark_unfinished_rollouts(termination_reasons, done, reason)

    # Finalize every rollout represented by this vectorized batch.
    for env_index in tracked_env_indices:
        rollout_idx = batch.start + env_index
        extra = success_criteria[env_index].to_record()
        if d_trial is not None:
            extra["wholebody_d"] = d_trial.summary()
        if w_trial is not None:
            extra["ik_w"] = w_trial.summary()
            if w_trial.delivery is not None:
                extra["controlled_delivery"] = w_trial.delivery.summary()
        extra["completed"] = termination_reasons[env_index] not in (
            "app_stopped",
            "interrupted",
            "evaluation_error",
            "running",
        )
        if task_diagnostics_log is not None:
            extra["task_diagnostics_log"] = str(task_diagnostics_log.path)
            extra["last_task_diagnostics"] = latest_diagnostics[env_index]
            last = latest_diagnostics[env_index]
            extra["terminal_task_diagnostics"] = last if last is not None and last["terminal"] else None
        if energy_log is not None:
            extra["battery"] = energy_log.finish(
                rollout_idx,
                success=success[env_index],
                termination_reason=termination_reasons[env_index],
                completed=extra["completed"],
            )
        rollout_record = eval_run.finish_rollout(
            rollout_idx,
            batch_env_index=env_index,
            success=success[env_index],
            executed_steps=executed_steps[env_index],
            subtask_completion=success_criteria[env_index].completion_fraction,
            termination_reason=termination_reasons[env_index],
            extra=extra,
        )

        if video_episode_ids is not None:
            env.label_episode(
                env_id=env_index,
                episode_idx=video_episode_ids[env_index],
                success=bool(rollout_record["success"]),
            )
        eval_run.print_rollout_finished(rollout_record, total=args.num_rollouts)
        if energy_log is not None:
            battery = extra["battery"]
            print(
                f"  Energy: {battery['energy_used_j']:.1f} J; battery: {battery['remaining_wh']:.3f} Wh"
                f" ({battery['soc_percent']:.2f}%)"
            )
    if rollout_error is not None:
        raise rollout_error
    return stop_evaluation


def main() -> None:
    args = args_cli
    client = websocket_client_policy.WebsocketClientPolicy(host=socket_host, port=socket_port)
    server_metadata = client.get_server_metadata()
    if args.expected_checkpoint is not None:
        advertised = str(server_metadata.get("checkpoint", "")).rstrip("/")
        if advertised != args.expected_checkpoint.rstrip("/"):
            raise ValueError(f"Wrong policy checkpoint: {advertised!r}; expected {args.expected_checkpoint!r}")
    validate_openpi_state_metadata(
        server_metadata, force_aware=args.force_aware, flight_aware=args.flight_aware, wholebody=args.wholebody
    )
    if args.wholebody_d:
        wb_d.validate_server(server_metadata, args.expected_checkpoint)
    if args.ik_w:
        ik_w.validate_server(server_metadata, args.expected_checkpoint)
    run_dir = resolve_eval_output_dir(policy="PI", task=args.task, output_dir=args.output_dir)

    scene_camera_cfg = (
        make_scene_camera_cfg() if args.save_video and "scene_camera" in args.video_camera_names else None
    )
    env_cfg = configure_env_cfg(
        parse_env_cfg=parse_env_cfg,
        task=args.task,
        device=args.device,
        num_envs=args.num_envs,
        seed=args.seed,
        episode_length_s=args.episode_length_s,
        disturbance=args.disturbance,
        scene_camera_cfg=scene_camera_cfg,
    )
    if args.wholebody:
        from ambench.tasks.base.robot_profiles import FA_HEXA_BASE_JOINT_ABS_PID

        # Keep the task, cameras, PID and reset distribution. The policy supplies
        # the targets directly, so there is no IK solver to initialize or run.
        control = FA_HEXA_BASE_JOINT_ABS_PID.control.replace(ik=None)
        env_cfg.robot_profile = env_cfg.robot_profile.replace(control=control)
        env_cfg.action_space = control.action_dim(len(env_cfg.robot_profile.robot.arm_joint_names))
        if env_cfg.action_space != BASE_JOINT_ABSOLUTE_DIM:
            raise ValueError("Whole-body control requires the four-joint FA-Hexa arm.")
    configure_battery(env_cfg, args)
    env_cfg.evaluation_protocol = args.evaluation_protocol
    if args.evaluation_protocol == "energy_budget":
        env_cfg.lemon_success_mode = "released_in_bin"
        env_cfg.delivery_confirm_s = args.delivery_confirm_s
        env_cfg.release_force_threshold_n = args.release_force_threshold_n
    env = gym.make(args.task, cfg=env_cfg).unwrapped
    env_fps = round(1.0 / float(env.unwrapped.dt))
    args.action_execution_stride = 1
    if args.policy_target_hz is not None:
        args.action_execution_stride = compute_stride(env_fps, int(args.policy_target_hz))
    if (args.wholebody_d or args.ik_w) and (not np.isclose(env.dt, 1 / 120) or args.action_execution_stride != 6):
        raise ValueError("Paired comparisons require a 120 Hz simulator and stride 6.")
    action_semantics = _resolve_eval_action_semantics(env)
    if args.wholebody and (
        action_semantics != BASE_JOINT_ABSOLUTE or env.action_space.shape[-1] != BASE_JOINT_ABSOLUTE_DIM
    ):
        raise ValueError("Whole-body evaluation requires 12D absolute base and joint commands.")
    video_camera_names = validate_video_camera_names(env, args.video_camera_names) if args.save_video else []

    # Record the resolved policy and execution settings with the evaluation.
    eval_overrides = {
        key: value
        for key, value in {
            "n_action_steps": args.n_action_steps,
            "policy_target_hz": args.policy_target_hz,
            "action_execution_stride": args.action_execution_stride,
        }.items()
        if value is not None
    }
    battery_model = env.battery.config_dict() if env.battery is not None else None
    if battery_model is not None and args.evaluation_protocol == "energy_budget":
        battery_model.update({
            "evaluation_protocol": "energy_budget",
            "episode_termination": "first_confirmed_success_or_depletion",
            "success_at_depletion": "failure",
            "depletion_behavior": "environment_terminates_on_depletion",
        })
    protocol_metadata = {
        "name": args.evaluation_protocol,
        "episode_time_limit_s": None if args.evaluation_protocol == "energy_budget" else env.cfg.episode_length_s,
    }
    if args.evaluation_protocol == "energy_budget":
        protocol_metadata.update({
            "success": "verified_pickup_then_lemon_inside_bin_and_released",
            "delivery_confirm_s": args.delivery_confirm_s,
            "release_force_threshold_n": args.release_force_threshold_n,
            "gripper_width_requirement": None,
            "grasp_history_requirement": True,
            "initialization_check": initialization_metadata(),
            "pickup_rule": "outside_bin_bilateral_after_co_motion_v2",
            "geometry": dict(env.cfg.delivery_geometry),
            "score": "remaining_fraction_of_initial_usable_energy_on_success_else_zero",
            "depletion_tie": "failure",
        })
    if args.controlled_delivery:
        protocol_metadata.update(success="controlled_delivery_v3", controlled_delivery=ik_w.PROTOCOL)
    eval_run = EvalRun(
        output_dir=run_dir,
        policy="PI",
        task=args.task,
        policy_source=f"ws://{socket_host}:{socket_port}",
        requested_rollouts=args.num_rollouts,
        num_envs=args.num_envs,
        action_semantics=action_semantics,
        action_representation=server_metadata.get("action_representation"),
        metadata={
            **build_common_eval_metadata(args, output_dir=run_dir),
            "Policy ID": args.policy_id,
            "Prompt": args.prompt,
            "Force-aware": args.force_aware,
            "Flight-aware": args.flight_aware,
            "Whole-body": args.wholebody,
            "WholeBody D": (
                {"variant": args.wholebody_d, "controller": wb_d.CONTROLLERS[args.wholebody_d]}
                if args.wholebody_d
                else None
            ),
            **({"IK W": {"variant": args.ik_w, "rule": ik_w.RULES[args.ik_w]}} if args.ik_w else {}),
            "Battery model": battery_model,
            "Evaluation protocol": protocol_metadata,
            "Tracking sampling": {
                "stride": args.tracking_stride,
                "rate_hz": env_fps / args.tracking_stride,
                "criteria_and_battery_rate_hz": env_fps,
            },
            "Server metadata": server_metadata,
            "Eval overrides": eval_overrides or None,
        },
    )
    eval_run.print_startup()
    env, video_folder = wrap_video(
        env,
        enabled=args.save_video,
        output_dir=run_dir,
        camera_names=video_camera_names,
        name_prefix="pi-eval",
        record_video_cls=RecordVideo,
        streaming=args.evaluation_protocol == "energy_budget",
    )
    max_timesteps = None if args.evaluation_protocol == "energy_budget" else env.unwrapped.max_episode_length
    energy_log = EnergyLog(run_dir, model=battery_model) if args.battery else None
    task_diagnostics_log = (
        TaskDiagnosticsLog(run_dir / "task_diagnostics.jsonl") if args.evaluation_protocol == "energy_budget" else None
    )

    def run_batch(batch: EvalBatch) -> bool:
        return _run_rollout_batch(
            args,
            client,
            env,
            eval_run,
            batch,
            action_semantics,
            max_timesteps,
            energy_log,
            task_diagnostics_log,
        )

    try:
        run_evaluation_batches(
            eval_run=eval_run,
            env=env,
            simulation_app=simulation_app,
            requested_rollouts=args.num_rollouts,
            num_envs=env.unwrapped.num_envs,
            run_batch=run_batch,
            base_seed=args.seed,
            video_folder=video_folder,
        )
    finally:
        if energy_log is not None:
            energy_log.close()
        if task_diagnostics_log is not None:
            task_diagnostics_log.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
