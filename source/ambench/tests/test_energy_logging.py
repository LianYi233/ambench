# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Prevent silent energy resets, lost failed attempts and vector-env leakage."""

import argparse
import csv
import json
from types import SimpleNamespace

import pytest
import torch

from ambench.energy_logging import EnergyLog, add_battery_args, configure_battery
from ambench.robots.battery import BatteryCfg, BatteryMonitor


def monitor(num_envs=2):
    return BatteryMonitor(
        BatteryCfg(enabled=True, include_arm_work=False), num_envs=num_envs, device="cpu", rotor_radius_m=0.152
    )


def test_terminal_snapshot_survives_reset_and_retains_failed_attempts(tmp_path):
    battery = monitor()
    log = EnergyLog(tmp_path, model=battery.config_dict())
    log.start(10, 0, battery.snapshot())
    log.start(11, 1, battery.snapshot())
    thrust = torch.tensor([[1.0] * 6, [2.0] * 6])
    battery.update(thrust, 0.1)
    terminal = battery.snapshot()
    # Mimic Isaac Lab's auto-reset BEFORE the caller reads info.
    battery.reset([0])
    log.sample(10, terminal)
    log.sample(11, terminal)
    first = log.finish(10, success=True, termination_reason="success")
    assert first["energy_used_j"] > 0
    log.start(12, 0, battery.snapshot())
    battery.update(thrust, 0.1)
    log.sample(11, battery.snapshot())
    log.sample(12, battery.snapshot())
    failed = log.finish(11, success=False, termination_reason="timeout")
    log.close()  # trial 12 is interrupted, not a completed failed attempt.
    summary = json.loads((tmp_path / "energy_summary.json").read_text())
    rows = list(csv.DictReader((tmp_path / "energy_steps.csv").open()))
    assert summary["completed_trials"] == 2
    assert summary["incomplete_trials"] == 1
    assert summary["success_rate"] == 0.5
    assert summary["mean_energy_failed_j"] == pytest.approx(failed["energy_used_j"])
    assert summary["total_energy_per_success_j"] == pytest.approx(first["energy_used_j"] + failed["energy_used_j"])
    assert summary["total_energy_logged_j"] > summary["total_energy_completed_j"]
    assert len([row for row in rows if row["trial_id"] == "10"]) == 2
    assert first["elapsed_s"] == pytest.approx(0.1)
    assert first["remaining_wh"] < 100
    assert failed["elapsed_s"] == pytest.approx(0.2)


def test_post_reset_observation_is_rejected(tmp_path):
    battery = monitor(1)
    log = EnergyLog(tmp_path, model=battery.config_dict())
    log.start(0, 0, battery.snapshot())
    battery.update(torch.ones(1, 6), 0.1)
    log.sample(0, battery.snapshot())
    battery.reset()
    with pytest.raises(ValueError, match="auto-reset"):
        log.sample(0, battery.snapshot())
    log.close()


def test_no_success_has_no_misleading_zero_energy_per_success(tmp_path):
    battery = monitor(1)
    log = EnergyLog(tmp_path, model=battery.config_dict())
    log.start(0, 0, battery.snapshot())
    battery.update(torch.ones(1, 6), 0.1)
    log.sample(0, battery.snapshot())
    log.finish(0, success=False, termination_reason="timeout")
    log.close()
    summary = json.loads((tmp_path / "energy_summary.json").read_text())
    assert summary["mean_energy_successful_j"] is None
    assert summary["total_energy_per_success_j"] is None
    assert summary["total_energy_completed_j"] > 0


def test_battery_cli_is_opt_in_and_resolves_overrides():
    parser = argparse.ArgumentParser()
    add_battery_args(parser)
    env_cfg = SimpleNamespace(battery=BatteryCfg())
    configure_battery(env_cfg, parser.parse_args([]))
    assert env_cfg.battery.enabled is False
    configure_battery(
        env_cfg, parser.parse_args(["--battery", "--battery-capacity-wh", "60", "--battery-initial-soc", "0.5"])
    )
    battery = BatteryMonitor(env_cfg.battery, num_envs=1, device="cpu", rotor_radius_m=0.152)
    assert battery.snapshot()["remaining_wh"].item() == 30
    with pytest.raises(ValueError, match="require --battery"):
        configure_battery(env_cfg, parser.parse_args(["--battery-capacity-wh", "60"]))


def test_overrides_cannot_bypass_model_validation():
    parser = argparse.ArgumentParser()
    add_battery_args(parser)
    env_cfg = SimpleNamespace(battery=BatteryCfg())
    configure_battery(env_cfg, parser.parse_args(["--battery", "--battery-rotor-efficiency", "1.2"]))
    with pytest.raises(ValueError, match="rotor_efficiency"):
        BatteryMonitor(env_cfg.battery, num_envs=1, device="cpu", rotor_radius_m=0.152)
