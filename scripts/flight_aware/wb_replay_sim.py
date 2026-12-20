# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compare three pre-contact seconds of expert commands under the same WholeBody PID."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from prepare_joint_data import file_digest, read_jsonl
from wb_replay import (
    DEFAULT_ROOT,
    HZ,
    STRIDE,
    load_commands,
    load_manifest,
    smooth_positions,
    verify_labels,
)

STEPS = 3 * HZ
VARIANTS = ("A0", "A0_delay", "A1", "A2")
FIELDS = (
    "base_pos",
    "base_quat",
    "base_lin_vel",
    "base_ang_vel",
    "arm_joint_pos",
    "arm_joint_vel",
    "ee_pos",
    "ee_quat",
    "ee_lin_vel",
    "gripper_width",
    "lemon_pos",
    "gripper_contact_force_n",
)


def stable_cases(manifest: dict, count: int, session: Path | None = None) -> list[tuple[dict, dict]]:
    """Match saved successes by original trial ID. Only stable trials have no external pulse."""
    role = "supplement36"
    path = (session or Path(manifest["raw_session_paths"][role])) / "diversity_trials.jsonl"
    pool = next(p for p in manifest["source_pools"] if p["source_id"] == role)
    if file_digest(path) != pool["source_files"][path.name]:
        raise ValueError(f"Trial log differs from the training export: {path}")
    trials = read_jsonl(path)
    by_id = {t["trial_id"]: t for t in trials}
    rows = [r for r in manifest["episode_mapping"] if r["source_id"] == role and r["condition"] == "stable"]
    if len(by_id) != len(trials) or not 1 <= count <= len(rows):
        raise ValueError(f"Require unique trials and --count in 1..{len(rows)}")
    result = []
    for row in rows[:count]:
        trial = by_id[row["trial_id"]]
        if (
            not trial["success"]
            or trial["intervention"]["applied"]
            or trial["saved_episode_index"] != row["source_episode_index"]
            or any(trial[k] != row[k] for k in ("condition", "pair_seed", "scene_signature"))
        ):
            raise ValueError(f"Incorrect supplemental trial mapping: {row['trial_id']}")
        result.append((row, trial["initial_scene"]))
    return result


def plans(raw: np.ndarray, linear: np.ndarray) -> dict[str, np.ndarray]:
    """Give A0_delay the same first six steps as the policy, then follow native samples 1..354."""
    if raw[:STEPS].shape != (STEPS, 12) or linear.shape != (STEPS, 12):
        raise ValueError("Expected three seconds of 12D targets.")
    delayed = np.concatenate((linear[:STRIDE], raw[1 : STEPS - STRIDE + 1]))
    return {"A0": raw[:STEPS], "A0_delay": delayed, "A1": linear, "A2": smooth_positions(linear)}


def metrics(power: np.ndarray, delta_v: np.ndarray) -> dict:
    """Use the same phase convention as the 120 Hz power logs. delta_v is a norm per physics step."""
    first = np.arange(len(power)) % STRIDE == 0
    return {
        "rotor_first_w": power[first].mean(),
        "rotor_rest_w": power[~first].mean(),
        "rotor_mean_w": power.mean(),
        "dv_first_m_s": delta_v[first].mean(),
        "dv_rest_m_s": delta_v[~first].mean(),
        "dv_p95_m_s": np.percentile(delta_v, 95),
    }


def _state(obs: dict) -> dict[str, np.ndarray]:
    return {k: obs["policy"][0][k].detach().cpu().numpy().copy() for k in FIELDS}


def _check_start(env: Any, output: Path, scene: dict, state: dict, reference: dict | None) -> None:
    """Check the pre-hold scene against collection and compare post-hold states between variants."""
    log = read_jsonl(output / "initialization.jsonl")[-1]
    origin = env.scene.env_origins[0].cpu().numpy()
    expected = [scene["lemon_pos"], scene["container_pos"], *scene["lime_positions"]]
    layout = np.asarray(log["layout_xyz_m"]) - origin
    if (
        not log["accepted"]
        or layout.shape != np.shape(expected)
        or not np.allclose(layout, expected, rtol=0, atol=1e-5)
    ):
        raise RuntimeError(f"Seed {log['seed']} did not reproduce the recorded fruit and bin layout.")
    hold = env.actions[0].cpu().numpy()
    target = [*scene["base_pos"], *scene["base_quat"], *scene["arm_joint_pos"]]
    if np.dot(hold[3:7], target[3:7]) < 0:
        target[3:7] = [-x for x in target[3:7]]
    if not np.allclose(hold[:11], target, rtol=0, atol=1e-5):
        raise RuntimeError("Initial hold differs from the recorded robot pose.")
    state["hold"] = hold.copy()
    for key, value in state.items():
        tol = 5e-3 if key.endswith("_vel") else 5e-4
        if reference is not None and key.endswith("_quat") and np.dot(value, reference[key]) < 0:
            value = -value
        if not np.isfinite(value).all() or (
            reference is not None and not np.allclose(value, reference[key], rtol=0, atol=tol)
        ):
            raise RuntimeError(f"Unmatched post-hold state: {key}")


def _run(
    env: Any,
    app: Any,
    start: dict,
    commands: np.ndarray | Callable[[int, dict | None], np.ndarray],
    tag: dict,
    writer: csv.DictWriter,
) -> dict:
    """Use the same step checks and telemetry for a frozen trace or a live block provider.

    At step zero the provider owns the validated reset observation. Later calls
    receive the observation returned by the end of the previous block.
    """
    import torch

    previous = start
    previous_j = float(env.battery.snapshot()["rotor_energy_j"][0])
    power, dv = np.empty(STEPS), np.empty(STEPS)
    other_deltas = {key: np.empty(STEPS) for key in ("base_ang_vel", "arm_joint_vel", "ee_lin_vel")}
    tracking = np.empty(STEPS)
    obs = None
    end = 0
    for i in range(STEPS):
        if not app.is_running() or app.is_exiting() or env.sim.is_stopped():
            raise RuntimeError("Simulation stopped during the pre-contact comparison.")
        if i == end:
            block = commands(i, obs) if callable(commands) else commands
            if block.ndim != 2 or block.shape[1] != 12 or not 0 < len(block) <= STEPS - i:
                raise ValueError(f"Invalid action block at step {i}: {block.shape}")
            if not np.isfinite(block).all() or (not callable(commands) and len(block) != STEPS):
                raise ValueError("Expected finite commands and a complete frozen trace")
            offset, end = i, i + len(block)
            actions = torch.as_tensor(block, dtype=torch.float32, device=env.device)
        action = actions[i - offset]
        command = block[i - offset]
        obs, _, terminated, truncated, info = env.step(action[None])
        diag = info["task_diagnostics"]
        if bool((terminated | truncated)[0]) or not bool(diag["pose_valid"][0]):
            raise RuntimeError(f"Invalid or terminal step {i + 1}: {tag}")
        state = _state(obs)
        energy = float(info["battery"]["rotor_energy_j"][0])
        power[i] = (energy - previous_j) * HZ
        dv[i] = np.linalg.norm(state["base_lin_vel"] - previous["base_lin_vel"])
        tracking[i] = np.linalg.norm(state["base_pos"] - command[:3])
        for key, delta in other_deltas.items():
            delta[i] = np.linalg.norm(state[key] - previous[key])
        previous, previous_j = state, energy
        values = {"cmd": command, **state}
        if not np.isfinite(power[i]) or power[i] < 0 or not np.isfinite(np.concatenate(list(values.values()))).all():
            raise RuntimeError(f"Invalid telemetry at step {i + 1}: {tag}")
        record = dict(tag, step=i + 1, time_s=(i + 1) / HZ, phase=i % STRIDE + 1, rotor_w=power[i], dv_m_s=dv[i])
        record.update({f"{key}_{j}": x for key, vector in values.items() for j, x in enumerate(vector)})
        if not writer.fieldnames:
            writer.fieldnames = list(record)
            writer.writeheader()
        writer.writerow(record)
        if float(diag["gripper_contact_force_n"][0].max()) > 0.05:
            raise RuntimeError(f"Unexpected contact at step {i + 1}: {tag}")
    return {
        **tag,
        **metrics(power, dv),
        "base_tracking_p95_mm": 1000 * np.percentile(tracking, 95),
        "base_angular_dv_p95_rad_s": np.percentile(other_deltas["base_ang_vel"], 95),
        "joint_dv_p95_rad_s": np.percentile(other_deltas["arm_joint_vel"], 95),
        "ee_dv_p95_m_s": np.percentile(other_deltas["ee_lin_vel"], 95),
    }


def _compare(env: Any, app: Any, cases: list, output: Path) -> None:
    import torch

    from ambench_learn.data.action_semantics import (
        BASE_JOINT_ABSOLUTE,
        resolve_eval_action_semantics,
    )
    from ambench_learn.eval.common import EvalBatch
    from ambench_learn.eval.lemon_initialization import validated_reset
    from ambench_learn.policies.pi.eval_utils import expand_policy_actions

    semantics = resolve_eval_action_semantics(env)
    if semantics != BASE_JOINT_ABSOLUTE or env.action_space.shape[-1] != 12 or not np.isclose(env.dt, 1 / HZ):
        raise RuntimeError("Expected 120 Hz WholeBody control.")
    summaries = []
    with (output / "trace.csv").open("x", newline="") as stream, torch.inference_mode():
        writer = csv.DictWriter(stream, fieldnames=[])
        for row, scene, raw in cases:
            reference = None
            for variant in VARIANTS:
                tag = dict(episode=row["output_episode_index"], seed=row["pair_seed"], variant=variant)
                batch = EvalBatch(start=len(summaries), stop=len(summaries) + 1, seed=tag["seed"])
                start = _state(validated_reset(env, app, semantics, batch, output))
                _check_start(env, output, scene, start, reference)
                if reference is None:
                    reference = start
                    expanded = expand_policy_actions(
                        raw[:STEPS:STRIDE],
                        env,
                        action_semantics=semantics,
                        n_action_steps=STEPS // STRIDE,
                        action_execution_stride=STRIDE,
                    )
                    # Freeze inputs across all four runs. No model inference or per-chunk replanning.
                    commands = plans(raw, torch.stack(list(expanded)).cpu().numpy())
                stats = _run(env, app, start, commands[variant], tag, writer)
                stream.flush()
                summaries.append(stats)
                print(
                    f"{tag} rotor first/rest={stats['rotor_first_w']:.1f}/{stats['rotor_rest_w']:.1f} W "
                    f"dv p95={stats['dv_p95_m_s'] * 1000:.2f} mm/s",
                    flush=True,
                )
    with (output / "summary.csv").open("x", newline="") as stream:
        summary = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        summary.writeheader()
        summary.writerows(summaries)
    print("各场景中位数。旋翼功率单位 W，速度变化单位 mm/s，关节角速度变化单位 rad/s，跟踪偏差单位 mm。")
    print("组别 | 首步功率 | 其余步功率 | 平均功率 | 机体Δv P95 | 末端Δv P95 | 关节Δv P95 | 基座跟踪P95")
    for variant in VARIANTS:
        group = [r for r in summaries if r["variant"] == variant]
        m = {key: np.median([r[key] for r in group]) for key in group[0] if key != "variant"}
        print(
            f"{variant} | {m['rotor_first_w']:.1f} | {m['rotor_rest_w']:.1f} | {m['rotor_mean_w']:.1f}"
            f" | {m['dv_p95_m_s']*1000:.2f} | {m['ee_dv_p95_m_s']*1000:.2f}"
            f" | {m['joint_dv_p95_rad_s']:.4f} | {m['base_tracking_p95_mm']:.2f}"
        )


def _environment(device: str) -> Any:
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg

    import ambench.tasks  # noqa: F401
    from ambench.tasks.base.robot_profiles import FA_HEXA_BASE_JOINT_ABS_PID
    from ambench_learn.eval.common import configure_env_cfg, make_scene_camera_cfg

    task = "LemonHarvesting-Am-FAHexa-Abs-PID-Direct-v0"
    cfg = configure_env_cfg(
        parse_env_cfg=parse_env_cfg,
        task=task,
        device=device,
        num_envs=1,
        seed=2000,
        scene_camera_cfg=make_scene_camera_cfg(),
    )
    control = FA_HEXA_BASE_JOINT_ABS_PID.control.replace(ik=None)
    cfg.robot_profile = cfg.robot_profile.replace(control=control)
    cfg.action_space = control.action_dim(len(cfg.robot_profile.robot.arm_joint_names))
    cfg.battery.enabled, cfg.battery.capacity_wh, cfg.battery.initial_soc = True, 100.0, 1.0
    cfg.evaluation_protocol, cfg.lemon_success_mode = "energy_budget", "released_in_bin"
    cfg.delivery_confirm_s, cfg.release_force_threshold_n = 0.30, 0.05
    return gym.make(task, cfg=cfg).unwrapped


def main() -> None:
    os.environ.update(
        JAX_PLATFORMS="cpu",
        AMBENCH_GRIPPER_CONTACTS="1",
        AMBENCH_LEMON_CONTACT_MODEL="compliant",
        AMBENCH_LEMON_CONTACT_STIFFNESS="2000",
        AMBENCH_LEMON_CONTACT_DAMPING="10",
    )
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--supplement-session", type=Path)
    parser.add_argument("--count", type=int, default=3)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    selected = stable_cases(load_manifest(args.root), args.count, args.supplement_session)
    cases = [(r, scene, load_commands(args.root, r)) for r, scene in selected]
    for row, _, raw in cases:
        verify_labels(args.root, row, raw)
    results = Path(__file__).resolve().parents[2] / "results"
    results.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="wb-replay-sim-", dir=results))
    print(f"RESULT_DIR={output}", flush=True)
    args.enable_cameras = True
    launcher = AppLauncher(args, multi_gpu=False)
    app, env = launcher.app, None
    try:
        env = _environment(args.device)
        _compare(env, app, cases, output)
        print(f"REPLAY_SIM_OK={len(cases) * len(VARIANTS)} RESULT_DIR={output}", flush=True)
    except Exception as exc:
        print(f"REPLAY_SIM_FAILED={exc} RESULT_DIR={output}", flush=True)
        raise
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            app.close()


if __name__ == "__main__":
    main()
