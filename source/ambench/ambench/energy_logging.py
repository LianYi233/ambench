# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared battery CLI and durable per-action/per-trial energy diagnostics.

The simulator supplies pre-auto-reset snapshots in ``info['battery']``. Never
use the returned observation for terminal energy: it can belong to a new trial.
This module has no Isaac Lab or Torch dependency and is safe before AppLauncher.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

ENERGY_METRICS = (
    "rotor_power_w",
    "arm_power_w",
    "idle_power_w",
    "power_w",
    "rotor_energy_j",
    "arm_energy_j",
    "idle_energy_j",
    "energy_used_j",
    "energy_used_wh",
    "remaining_wh",
    "soc",
    "elapsed_s",
    "depleted",
)


def _positive(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("Expected a finite, positive value.")
    return result


def add_battery_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--battery", action="store_true", help="Enable diagnostic simulated battery accounting.")
    for name, help_text in (
        ("capacity-wh", "Assumed usable capacity in Wh."),
        ("rotor-radius-m", "Rotor radius in metres; default comes from the robot profile."),
        ("rotor-efficiency", "Assumed effective rotor efficiency in (0, 1]."),
        ("arm-efficiency", "Assumed efficiency for positive joint mechanical work in (0, 1]."),
    ):
        parser.add_argument("--battery-" + name, type=_positive, default=None, help=help_text)
    parser.add_argument("--battery-initial-soc", type=float, default=None, help="Initial charge fraction in [0, 1].")
    parser.add_argument("--battery-idle-power-w", type=float, default=None, help="Assumed constant electronics power.")
    parser.add_argument("--battery-no-arm-work", action="store_true", help="Exclude the arm mechanical-work proxy.")


def configure_battery(env_cfg: Any, args: argparse.Namespace) -> None:
    """Resolve CLI overrides without altering controllers, observations or actions."""
    env_cfg.battery.enabled = bool(args.battery)
    for field in ("capacity_wh", "rotor_radius_m", "rotor_efficiency", "arm_efficiency", "initial_soc", "idle_power_w"):
        value = getattr(args, "battery_" + field)
        if value is not None:
            if not args.battery:
                raise ValueError("Battery overrides require --battery.")
            setattr(env_cfg.battery, field, value)
    if args.battery_no_arm_work:
        if not args.battery:
            raise ValueError("--battery-no-arm-work requires --battery.")
        env_cfg.battery.include_arm_work = False


def _scalar_snapshot(snapshot: dict[str, Any], env_index: int) -> dict[str, Any]:
    result = {}
    for key in ENERGY_METRICS:
        value = snapshot[key][env_index]
        value = value.item() if hasattr(value, "item") else value
        if not math.isfinite(float(value)):
            raise ValueError(f"Non-finite battery metric {key} for environment {env_index}.")
        result[key] = bool(value) if key == "depleted" else float(value)
    return result


class EnergyLog:
    """Stream action samples and retain successes, failures, and interruptions.

    Trial identifiers are caller-owned; do not reuse them after auto-reset.
    Closing an unfinished run records partial trials as incomplete, rather
    than silently treating them as failed attempts or successful demonstrations.
    """

    def __init__(self, output_dir: str | Path, *, model: dict[str, Any]) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.active: dict[int, dict[str, Any]] = {}
        self.records: list[dict[str, Any]] = []
        self._seen: set[int] = set()
        self._closed = False
        self._steps_file = (self.output_dir / "energy_steps.csv").open("x", newline="", encoding="utf-8")
        self._steps = csv.DictWriter(self._steps_file, fieldnames=("trial_id", "env_index", "step", *ENERGY_METRICS))
        self._steps.writeheader()
        self._trials_file = (self.output_dir / "energy_trials.jsonl").open("x", encoding="utf-8")
        (self.output_dir / "energy_model.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")

    def start(self, trial_id: int, env_index: int, snapshot: dict[str, Any]) -> None:
        if self._closed or trial_id in self._seen:
            raise ValueError(f"Cannot start reused or closed trial {trial_id}.")
        current = _scalar_snapshot(snapshot, env_index)
        # An unnoticed simulator reset would otherwise make energy appear free.
        if abs(current["elapsed_s"]) > 1e-6 or abs(current["energy_used_j"]) > 1e-6:
            raise ValueError("Energy trials must start at the reset boundary.")
        self._seen.add(trial_id)
        self.active[trial_id] = {
            "env_index": env_index,
            "step": 0,
            "last": current,
            "peak_power_w": 0.0,
            "initial_energy_wh": current["remaining_wh"],
        }
        self._write(trial_id)

    def _write(self, trial_id: int) -> None:
        trial = self.active[trial_id]
        self._steps.writerow(
            {"trial_id": trial_id, "env_index": trial["env_index"], "step": trial["step"], **trial["last"]}
        )
        self._steps_file.flush()

    def sample(self, trial_id: int, snapshot: dict[str, Any]) -> None:
        trial = self.active[trial_id]
        current = _scalar_snapshot(snapshot, trial["env_index"])
        if current["elapsed_s"] <= trial["last"]["elapsed_s"]:
            raise ValueError(
                "Battery time did not advance; use info['battery'] before auto-reset, not the reset observation."
            )
        if current["energy_used_j"] + 1e-6 < trial["last"]["energy_used_j"]:
            raise ValueError("Cumulative energy decreased within a trial.")
        trial["last"] = current
        trial["step"] += 1
        trial["peak_power_w"] = max(trial["peak_power_w"], current["power_w"])
        self._write(trial_id)

    def finish(
        self,
        trial_id: int,
        *,
        success: bool,
        termination_reason: str,
        completed: bool = True,
        saved_episode_index: int | None = None,
    ) -> dict[str, Any]:
        trial = self.active.pop(trial_id)
        current = dict(trial["last"])
        current["soc_percent"] = 100.0 * current["soc"]
        current["mean_power_w"] = current["energy_used_j"] / current["elapsed_s"] if current["elapsed_s"] else 0.0
        current["peak_sampled_power_w"] = trial["peak_power_w"]
        current["initial_energy_wh"] = trial["initial_energy_wh"]
        remaining_fraction = (
            min(1.0, max(0.0, current["remaining_wh"] / trial["initial_energy_wh"]))
            if trial["initial_energy_wh"] > 0.0
            else None
        )
        current["remaining_energy_fraction"] = remaining_fraction
        # Failures retain their real terminal SOC while receiving zero score.
        # Incomplete trials are excluded from the completed-trial aggregate.
        current["energy_score"] = remaining_fraction if success and remaining_fraction is not None else 0.0
        current["first_success_time_s"] = current["elapsed_s"] if success else None
        record = {
            "trial_id": trial_id,
            "env_index": trial["env_index"],
            "executed_steps": trial["step"],
            "success": bool(success),
            "completed": bool(completed),
            "termination_reason": termination_reason,
            "saved_episode_index": saved_episode_index,
            "energy_score": current["energy_score"],
            "battery": current,
        }
        self.records.append(record)
        self._trials_file.write(json.dumps(record, allow_nan=False) + "\n")
        self._trials_file.flush()
        return current

    def close(self) -> None:
        if self._closed:
            return
        for trial_id in list(self.active):
            self.finish(trial_id, success=False, termination_reason="interrupted", completed=False)
        self._steps_file.close()
        self._trials_file.close()
        complete = [record for record in self.records if record["completed"]]
        successful = [record for record in complete if record["success"]]
        failed = [record for record in complete if not record["success"]]

        def mean_energy(records):
            return sum(record["battery"]["energy_used_j"] for record in records) / len(records) if records else None

        total_energy = sum(record["battery"]["energy_used_j"] for record in complete)
        success_fractions = [
            record["battery"]["remaining_energy_fraction"]
            for record in successful
            if record["battery"]["remaining_energy_fraction"] is not None
        ]
        summary = {
            "model": self.model,
            "completed_trials": len(complete),
            "successful_trials": len(successful),
            "failed_trials": len(failed),
            "incomplete_trials": len(self.records) - len(complete),
            "success_rate": len(successful) / len(complete) if complete else None,
            "mean_energy_score": (
                sum(record["energy_score"] for record in complete) / len(complete) if complete else None
            ),
            "mean_success_remaining_energy_fraction": (
                sum(success_fractions) / len(success_fractions) if success_fractions else None
            ),
            "mean_first_success_time_s": (
                sum(record["battery"]["first_success_time_s"] for record in successful) / len(successful)
                if successful
                else None
            ),
            "mean_energy_all_completed_j": mean_energy(complete),
            "mean_energy_successful_j": mean_energy(successful),
            "mean_energy_failed_j": mean_energy(failed),
            "total_energy_completed_j": total_energy,
            "total_energy_per_success_j": total_energy / len(successful) if successful else None,
            "total_energy_logged_j": sum(record["battery"]["energy_used_j"] for record in self.records),
            "depleted_completed_trials": sum(record["battery"]["depleted"] for record in complete),
            "interpretation": (
                "Simulated energy surrogate; simulated time excludes policy-server waiting latency. "
                "total_energy_per_success_j includes energy of unsuccessful completed attempts. "
                "energy_score is remaining initial usable energy at success, otherwise zero; "
                "incomplete trials are excluded and reported separately."
            ),
        }
        (self.output_dir / "energy_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        self._closed = True
