#!/usr/bin/env python3
# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""One Isaac Lab process for check_lemon_seeds.py. No policy server is needed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", required=True, nargs="+", type=int)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = True
    launcher = AppLauncher(args, multi_gpu=False)
    app = launcher.app
    env = None
    try:
        import gymnasium as gym
        import isaaclab_tasks  # noqa: F401
        from isaaclab_tasks.utils import parse_env_cfg

        import ambench.tasks  # noqa: F401
        from ambench_learn.data.action_semantics import resolve_eval_action_semantics
        from ambench_learn.eval.common import configure_env_cfg, make_scene_camera_cfg
        from ambench_learn.eval.lemon_initialization import observe_reset

        task = "LemonHarvesting-Am-FAHexa-Abs-PID-Direct-v0"
        cfg = configure_env_cfg(
            parse_env_cfg=parse_env_cfg,
            task=task,
            device=args.device,
            num_envs=1,
            seed=2000,  # Same construction seed as the archived 30-rollout evaluation.
            scene_camera_cfg=make_scene_camera_cfg(),
        )
        cfg.battery.enabled = True
        cfg.battery.capacity_wh = 100.0
        cfg.battery.initial_soc = 1.0
        cfg.evaluation_protocol = "energy_budget"
        cfg.lemon_success_mode = "released_in_bin"
        cfg.delivery_confirm_s = 0.30
        cfg.release_force_threshold_n = 0.05
        env = gym.make(task, cfg=cfg).unwrapped
        semantics = resolve_eval_action_semantics(env)
        with args.output.open("x", encoding="utf-8") as stream:
            for i, seed in enumerate(args.seeds):
                trace = args.output.with_name(f"{args.output.stem}-{i:03d}-seed{seed}-trace.jsonl")
                _, (row,) = observe_reset(env, app, semantics, seed, 1, 1.0, trace)
                row.update(trace=trace.name, sequence_index=i)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                print(f"seed={seed} {row['reason']} max_drop_m={row['max_drop_m']}", flush=True)
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            app.close()


if __name__ == "__main__":
    main()
