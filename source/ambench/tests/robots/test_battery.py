# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks for the battery energy and reset contract."""

from __future__ import annotations

import json
import math

import pytest
import torch

from ambench.robots.battery import BatteryCfg, BatteryMonitor


def _monitor(num_envs: int = 1, **overrides: object) -> BatteryMonitor:
    values = {
        "enabled": True,
        "rotor_radius_m": 0.2,
        "include_arm_work": False,
        "idle_power_w": 0.0,
    }
    values.update(overrides)
    return BatteryMonitor(BatteryCfg(**values), num_envs=num_envs, device="cpu")


def test_hover_power_and_energy_use_each_rotor_load() -> None:
    monitor = _monitor(rotor_efficiency=1.0, air_density_kg_m3=1.0)
    thrust = torch.full((1, 4), 2.0)

    monitor.update(thrust, 0.5)
    result = monitor.snapshot()

    # Induced velocity follows T=2*rho*A*v_i^2; each rotor needs T*v_i.
    induced_velocity = math.sqrt(2.0 / (2.0 * math.pi * 0.2**2))
    expected_power = 4 * 2.0 * induced_velocity
    assert result["rotor_power_w"].item() == pytest.approx(expected_power)
    assert result["energy_used_j"].item() == pytest.approx(expected_power * 0.5)
    assert result["energy_used_wh"].item() == pytest.approx(expected_power * 0.5 / 3600)
    assert result["remaining_wh"].item() == pytest.approx(100 - expected_power * 0.5 / 3600)

    # Same net thrust with uneven loads costs more; net-wrench magnitude alone
    # would miss the expenditure caused by control allocation and moments.
    uneven = _monitor(rotor_efficiency=1.0, air_density_kg_m3=1.0)
    uneven.update(torch.tensor([[4.0, 4.0, 0.0, 0.0]]), 0.5)
    assert uneven.snapshot()["power_w"].item() > result["power_w"].item()


def test_equal_simulated_time_has_equal_energy_across_decimation() -> None:
    fine = _monitor(idle_power_w=10.0)
    coarse = _monitor(idle_power_w=10.0)
    thrust = torch.tensor([[1.0, 4.0, 1.0, 4.0]])

    for _ in range(120):
        fine.update(thrust, 1 / 120)
    for _ in range(30):
        coarse.update(thrust, 1 / 30)

    assert fine.snapshot()["elapsed_s"].item() == pytest.approx(1.0)
    torch.testing.assert_close(fine.snapshot()["energy_used_j"], coarse.snapshot()["energy_used_j"])
    assert fine.snapshot()["idle_energy_j"].item() == pytest.approx(10.0)


def test_positive_joint_work_does_not_credit_braking_as_regeneration() -> None:
    monitor = _monitor(include_arm_work=True, arm_efficiency=0.5, idle_power_w=3.0)

    monitor.update(
        torch.zeros((1, 4)),
        2.0,
        arm_joint_torque=torch.tensor([[2.0, -5.0, 7.0]]),
        arm_joint_velocity=torch.tensor([[3.0, 2.0, 0.0]]),
    )
    result = monitor.snapshot()

    assert result["rotor_power_w"].item() == 0.0
    assert result["arm_power_w"].item() == pytest.approx(12.0)
    assert result["arm_energy_j"].item() == pytest.approx(24.0)
    assert result["idle_energy_j"].item() == pytest.approx(6.0)
    assert result["energy_used_j"].item() == pytest.approx(30.0)
    assert result["power_w"].item() == pytest.approx(15.0)


def test_partial_reset_preserves_other_env_and_terminal_snapshot() -> None:
    monitor = _monitor(num_envs=2, initial_soc=0.6, idle_power_w=5.0)
    monitor.update(torch.tensor([[1.0, 1.0], [4.0, 4.0]]), 1.0)
    terminal = monitor.snapshot()
    terminal_energy = terminal["energy_used_j"].clone()

    monitor.reset([0])
    reset_state = monitor.snapshot()

    torch.testing.assert_close(terminal["energy_used_j"], terminal_energy)
    assert reset_state["energy_used_j"][0].item() == 0.0
    assert reset_state["soc"][0].item() == pytest.approx(0.6)
    assert reset_state["elapsed_s"][0].item() == 0.0
    assert reset_state["energy_used_j"][1].item() == pytest.approx(terminal_energy[1].item())
    assert reset_state["elapsed_s"][1].item() == pytest.approx(1.0)
    terminal["rotor_power_w"].zero_()
    assert monitor.snapshot()["rotor_power_w"][1].item() > 0.0

    monitor.reset([])
    torch.testing.assert_close(monitor.snapshot()["energy_used_j"], reset_state["energy_used_j"])
    monitor.reset()
    assert torch.count_nonzero(monitor.snapshot()["energy_used_j"]) == 0


def test_depletion_is_reported_without_losing_demand_accounting() -> None:
    monitor = _monitor(capacity_wh=1.0, initial_soc=0.5, idle_power_w=900.0)
    monitor.update(torch.zeros((1, 4)), 2.0)
    depleted = monitor.snapshot()
    assert depleted["remaining_wh"].item() == 0.0
    assert depleted["soc"].item() == 0.0
    assert depleted["depleted"].item()

    monitor.update(torch.zeros((1, 4)), 1.0)
    assert monitor.snapshot()["energy_used_j"].item() == pytest.approx(2700.0)
    assert monitor.snapshot()["remaining_wh"].item() == 0.0


def test_radius_resolution_and_json_metadata() -> None:
    cfg = BatteryCfg(enabled=True)
    monitor = BatteryMonitor(cfg, num_envs=1, device="cpu", rotor_radius_m=0.152)
    metadata = json.loads(json.dumps(monitor.config_dict(), allow_nan=False))
    assert metadata["rotor_radius_m"] == pytest.approx(0.152)
    assert cfg.rotor_radius_m is None
    assert metadata["model"] == "actuator_disk_hover_v1"
    assert not BatteryCfg().enabled
    with pytest.raises(ValueError, match="radius"):
        BatteryMonitor(cfg, num_envs=1, device="cpu")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"capacity_wh": 0.0},
        {"initial_soc": 1.1},
        {"rotor_radius_m": -0.1},
        {"air_density_kg_m3": float("nan")},
        {"rotor_efficiency": 0.0},
        {"arm_efficiency": 2.0},
        {"idle_power_w": float("inf")},
    ],
)
def test_invalid_model_assumptions_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        BatteryCfg(**kwargs)


def test_invalid_update_does_not_partially_change_energy() -> None:
    monitor = _monitor(include_arm_work=True)
    with pytest.raises(ValueError, match="torque and velocity"):
        monitor.update(torch.ones((1, 4)), 0.1)
    with pytest.raises(ValueError, match="shape"):
        monitor.update(torch.ones(4), 0.1)
    with pytest.raises(ValueError, match="dt"):
        monitor.update(torch.ones((1, 4)), -0.1)
    with pytest.raises(IndexError, match="outside"):
        monitor.reset([-1])
    assert monitor.snapshot()["energy_used_j"].item() == 0.0
    assert monitor.snapshot()["elapsed_s"].item() == 0.0

    monitor.update(
        torch.ones((1, 4)),
        0.1,
        arm_joint_torque=torch.zeros((1, 0)),
        arm_joint_velocity=torch.zeros((1, 0)),
    )
    assert monitor.snapshot()["arm_energy_j"].item() == 0.0
