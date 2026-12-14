# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Optional per-environment energy accounting, independent of Isaac Sim.

Rotor power uses the actuator-disk hover relation
``P = sum(abs(T_i)**1.5) / (sqrt(2*rho*pi*R**2) * efficiency)``.
The effective efficiency represents unmodelled rotor and electrical losses.
This is a comparative simulation surrogate, not a calibrated battery or motor
model. It does not model voltage sag, rotor profile power, forward-flight inflow,
thermal losses, or regenerative braking. See Hoffmann et al., AIAA 2007-6461,
https://ai.stanford.edu/~gabeh/papers/Quadrotor_Dynamics_GNC07.pdf.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace

import torch


@dataclass
class BatteryCfg:
    """Accounting assumptions; defaults are not measured hardware parameters.

    ``rotor_radius_m=None`` uses the active robot's configured propeller radius.
    ``rotor_efficiency`` is ideal induced power divided by electrical power,
    rather than motor efficiency alone. Arm power is positive mechanical joint
    work divided by ``arm_efficiency``; holding-current and gearbox losses are
    not resolved. ``idle_power_w`` is a constant electronics/overhead term.

    Each environment reset starts a new battery at ``initial_soc``. Depletion
    is reported but does not change forces, actions, rewards, or termination.
    Energy demand continues to accumulate after the remaining charge hits zero.
    """

    enabled: bool = False
    capacity_wh: float = 100.0
    initial_soc: float = 1.0
    rotor_radius_m: float | None = None
    air_density_kg_m3: float = 1.225
    rotor_efficiency: float = 0.70
    idle_power_w: float = 10.0
    include_arm_work: bool = True
    arm_efficiency: float = 0.70

    def __post_init__(self) -> None:
        positive_fields = {
            "capacity_wh": self.capacity_wh,
            "air_density_kg_m3": self.air_density_kg_m3,
        }
        if self.rotor_radius_m is not None:
            positive_fields["rotor_radius_m"] = self.rotor_radius_m
        for name, value in positive_fields.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        for name in ("rotor_efficiency", "arm_efficiency"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1].")
        if not math.isfinite(self.initial_soc) or not 0.0 <= self.initial_soc <= 1.0:
            raise ValueError("initial_soc must be in [0, 1].")
        if not math.isfinite(self.idle_power_w) or self.idle_power_w < 0.0:
            raise ValueError("idle_power_w must be finite and nonnegative.")


class BatteryMonitor:
    """Integrate power at physics frequency without changing robot dynamics.

    The caller supplies the allocated rotor thrust after clipping and actuator
    dynamics, before environmental force corrections. Joint torque and velocity
    are sampled after writing actuator targets and before the physics interval;
    their product is a beginning-of-interval work approximation. Isaac Lab's
    implicit actuator torque is an estimate, not a motor-current measurement.

    Snapshots contain independent tensors of shape ``(num_envs,)``. Keeping a
    snapshot before reset preserves terminal accounting for that episode.
    Accumulators use float64 to avoid drift over long physics-step sequences.
    """

    def __init__(
        self,
        cfg: BatteryCfg,
        *,
        num_envs: int,
        device: str | torch.device,
        rotor_radius_m: float | None = None,
    ) -> None:
        if num_envs <= 0:
            raise ValueError("num_envs must be positive.")
        radius = cfg.rotor_radius_m if cfg.rotor_radius_m is not None else rotor_radius_m
        if radius is None:
            raise ValueError("Battery accounting requires a configured rotor radius.")
        # Revalidate a possibly edited configuration and store the resolved radius.
        self.cfg = replace(cfg, rotor_radius_m=radius)
        self.num_envs = num_envs
        self.device = torch.device(device)
        area = math.pi * radius**2
        self._rotor_power_factor = 1.0 / (
            math.sqrt(2.0 * self.cfg.air_density_kg_m3 * area) * self.cfg.rotor_efficiency
        )
        self._power_w = torch.zeros((num_envs, 3), device=self.device, dtype=torch.float64)
        self._energy_j = torch.zeros_like(self._power_w)
        self._elapsed_s = torch.zeros(num_envs, device=self.device, dtype=torch.float64)

    def config_dict(self) -> dict[str, bool | float | str | None]:
        """Return JSON-serializable resolved parameters and model semantics."""
        return {
            **asdict(self.cfg),
            "model": "actuator_disk_hover_v1",
            "integration": "physics_dt_beginning_of_interval",
            "arm_power_model": "positive_arm_and_gripper_joint_work",
            "depletion_behavior": "telemetry_only_energy_demand_continues",
        }

    @torch.no_grad()
    def update(
        self,
        motor_thrusts: torch.Tensor,
        dt: float,
        *,
        arm_joint_torque: torch.Tensor | None = None,
        arm_joint_velocity: torch.Tensor | None = None,
    ) -> None:
        """Account for one physics interval from per-rotor thrusts in newtons.

        Joint arrays use Nm and rad/s for revolute joints, N and m/s for
        prismatic joints. Positive work is summed per joint before summation,
        so a braking joint cannot cancel consumption in a driving joint.
        If arm work is enabled, supply both joint tensors; use empty tensors
        of shape ``(num_envs, 0)`` for platforms with no arm or gripper joints.
        """
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive.")
        if motor_thrusts.ndim != 2 or motor_thrusts.shape[0] != self.num_envs or motor_thrusts.shape[1] == 0:
            raise ValueError("motor_thrusts must have shape (num_envs, num_rotors), with at least one rotor.")
        thrusts = motor_thrusts.detach().to(device=self.device, dtype=torch.float64)
        rotor_power = thrusts.abs().pow(1.5).sum(dim=-1) * self._rotor_power_factor
        arm_power = torch.zeros_like(rotor_power)
        if self.cfg.include_arm_work:
            if arm_joint_torque is None or arm_joint_velocity is None:
                raise ValueError("Arm energy accounting requires both torque and velocity; disable it if unavailable.")
            if (
                arm_joint_torque.ndim != 2
                or arm_joint_torque.shape[0] != self.num_envs
                or arm_joint_velocity.shape != arm_joint_torque.shape
            ):
                raise ValueError("Joint torque and velocity must have identical shape (num_envs, num_joints).")
            torque = arm_joint_torque.detach().to(device=self.device, dtype=torch.float64)
            velocity = arm_joint_velocity.detach().to(device=self.device, dtype=torch.float64)
            arm_power = (torque * velocity).clamp_min(0.0).sum(dim=-1) / self.cfg.arm_efficiency

        self._power_w[:, 0] = rotor_power
        self._power_w[:, 1] = arm_power
        self._power_w[:, 2] = self.cfg.idle_power_w
        self._energy_j.add_(self._power_w, alpha=dt)
        self._elapsed_s.add_(dt)

    def snapshot(self) -> dict[str, torch.Tensor]:
        """Return independent batched power, energy, and remaining-charge data.

        ``power_w`` is the most recent physics sample, not an action average.
        ``energy_used_j`` is integrated demand; use differences between snapshots
        to measure an action or operation. Remaining Wh and SOC are clamped at
        zero while demand keeps accumulating if actuation continues after empty.
        """
        total_energy_j = self._energy_j.sum(dim=-1)
        used_wh = total_energy_j / 3600.0
        remaining_wh = (self.cfg.capacity_wh * self.cfg.initial_soc - used_wh).clamp_min(0.0)
        return {
            "rotor_power_w": self._power_w[:, 0].clone(),
            "arm_power_w": self._power_w[:, 1].clone(),
            "idle_power_w": self._power_w[:, 2].clone(),
            "power_w": self._power_w.sum(dim=-1),
            "rotor_energy_j": self._energy_j[:, 0].clone(),
            "arm_energy_j": self._energy_j[:, 1].clone(),
            "idle_energy_j": self._energy_j[:, 2].clone(),
            "energy_used_j": total_energy_j,
            "energy_used_wh": used_wh,
            "remaining_wh": remaining_wh,
            "soc": remaining_wh / self.cfg.capacity_wh,
            "elapsed_s": self._elapsed_s.clone(),
            "depleted": remaining_wh <= 0.0,
        }

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """Start fresh batteries for only the selected environments."""
        if env_ids is None:
            self._power_w.zero_()
            self._energy_j.zero_()
            self._elapsed_s.zero_()
            return
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if ids.ndim != 1:
            raise ValueError("env_ids must be one-dimensional.")
        if torch.any(ids < 0) or torch.any(ids >= self.num_envs):
            raise IndexError("Battery reset index is outside the environment batch.")
        self._power_w[ids] = 0.0
        self._energy_j[ids] = 0.0
        self._elapsed_s[ids] = 0.0
