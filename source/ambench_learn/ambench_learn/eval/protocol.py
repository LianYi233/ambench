# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Validation and terminal-state handling for energy-budget evaluation.

This module is independent of Isaac Lab and Torch so protocol mistakes can be
rejected before simulator startup and covered by CPU regression tests.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def add_energy_protocol_args(parser: argparse.ArgumentParser) -> None:
    """Add the opt-in lemon delivery and battery-budget protocol."""
    parser.add_argument(
        "--evaluation-protocol",
        choices=("legacy", "energy_budget"),
        default="legacy",
        help="energy_budget stops at confirmed delivery or battery depletion, without an episode time limit.",
    )
    parser.add_argument(
        "--delivery-confirm-s",
        type=float,
        default=0.3,
        help="Continuous time that the lemon must be inside the bin and released in energy_budget mode.",
    )
    parser.add_argument(
        "--release-force-threshold-n",
        type=float,
        default=0.05,
        help="Maximum measured lemon contact force on each finger for the release criterion.",
    )


def validate_energy_protocol_args(args: argparse.Namespace, environ: Mapping[str, str]) -> None:
    """Reject unsupported or ambiguous energy-budget configurations."""
    if args.evaluation_protocol != "energy_budget":
        return
    if not args.battery:
        raise ValueError("--evaluation-protocol energy_budget requires --battery.")
    if args.episode_length_s is not None:
        raise ValueError("energy_budget has no episode time limit; omit --episode-length-s.")
    if not args.task.startswith("LemonHarvesting-"):
        raise ValueError("The energy_budget delivery protocol currently supports LemonHarvesting tasks only.")
    if environ.get("AMBENCH_GRIPPER_CONTACTS") != "1":
        raise ValueError("energy_budget requires AMBENCH_GRIPPER_CONTACTS=1 for measured release detection.")
    if not math.isfinite(args.delivery_confirm_s) or args.delivery_confirm_s <= 0:
        raise ValueError("--delivery-confirm-s must be finite and positive.")
    if not math.isfinite(args.release_force_threshold_n) or args.release_force_threshold_n < 0:
        raise ValueError("--release-force-threshold-n must be finite and nonnegative.")
    for field in ("battery_initial_soc", "battery_idle_power_w"):
        value = getattr(args, field)
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"--{field.replace('_', '-')} must be finite and positive in energy_budget mode.")
    if args.battery_initial_soc is not None and args.battery_initial_soc > 1:
        raise ValueError("--battery-initial-soc must be at most 1.")


def classify_step_outcome(
    *,
    terminated: bool,
    truncated: bool,
    task_success: bool | None,
    battery_depleted: bool | None,
    energy_budget: bool,
) -> tuple[bool, bool, str | None]:
    """Return success, done, and reason without treating depletion as success.

    Depletion wins a same-step tie. A time truncation or missing terminal
    metadata in energy mode is a configuration error, not a scored timeout.
    """
    if not energy_budget:
        if terminated:
            return True, True, "success"
        return (False, True, "timeout") if truncated else (False, False, None)
    if task_success is None or battery_depleted is None:
        raise ValueError("Energy-budget evaluation requires task_success and battery_depleted in step info.")
    if truncated:
        raise RuntimeError("Energy-budget environment unexpectedly truncated the episode.")
    if terminated != (task_success or battery_depleted):
        raise RuntimeError("Energy-budget termination disagrees with task_success/battery_depleted.")
    if battery_depleted:
        return False, True, "battery_depleted"
    if task_success:
        return True, True, "success"
    return False, False, None


def mark_unfinished_rollouts(reasons: list[str], done: list[bool], reason: str) -> None:
    """Record an interruption without overwriting trials that already finished."""
    for env_index, finished in enumerate(done):
        if not finished:
            reasons[env_index] = reason


class TaskDiagnosticsLog:
    """Stream pre-auto-reset task evidence without retaining whole rollouts."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("x", encoding="utf-8")

    def sample(
        self,
        *,
        rollout_idx: int,
        env_index: int,
        timestep: int,
        time_s: float,
        snapshot: Mapping[str, Any],
        terminal: bool,
        task_success: bool,
        battery_depleted: bool,
    ) -> dict[str, Any]:
        """Copy one environment's snapshot, including the terminal simulator step."""
        diagnostics = {}
        for key, values in snapshot.items():
            value = values[env_index]
            if hasattr(value, "detach"):
                value = value.detach().cpu()
            if hasattr(value, "tolist"):
                value = value.tolist()
            diagnostics[key] = value
        record = {
            "rollout_idx": int(rollout_idx),
            "env_index": int(env_index),
            "timestep": int(timestep),
            "time_s": float(time_s),
            "terminal": bool(terminal),
            "task_success": bool(task_success),
            "battery_depleted": bool(battery_depleted),
            **diagnostics,
        }
        self._file.write(json.dumps(record, allow_nan=False) + "\n")
        self._file.flush()
        return record

    def close(self) -> None:
        self._file.close()
