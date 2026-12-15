# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Lemon expert that conditions waypoint transitions on measured flight state."""

from __future__ import annotations

import math

import isaaclab.utils.math as math_utils
import torch

from .adaptive_lemon_clock import AdaptiveGateConfig, AdaptiveLemonClock, GateTelemetry
from .lemon_harvesting import LemonHarvestingPolicy


class LemonHarvestingAdaptivePolicy(LemonHarvestingPolicy):
    """Preserve the successful waypoint geometry while reacting to telemetry.

    The policy never receives a disturbance condition or injection schedule.
    Only current tracking, flight motion and bilateral contact control the
    waits. The existing IK/PID stack still allocates base and arm motion.
    """

    def __init__(self, env, inject_noise: bool = False, *, gate_config: AdaptiveGateConfig | None = None):
        if inject_noise:
            raise ValueError("Adaptive paired collection requires inject_noise=False.")
        super().__init__(env, inject_noise=False)
        self.clock = AdaptiveLemonClock(
            float(self.env.step_dt),
            config=gate_config,
            gates=(
                (self.hover_near_lemon_rand_time, "approach", False),
                (self.hover_near_lemon_time, "close", False),
                (self.grasp_time, "pull", True),
                (self.above_container_time, "release", True),
            ),
        )
        self.diagnostics: dict = {}

    @property
    def nominal_step(self) -> int:
        """Return the next virtual waypoint sample, not the last action index."""
        return self.clock.trajectory_step

    @property
    def trajectory_step(self) -> int:
        return self.clock.trajectory_step

    @property
    def failed(self) -> bool:
        return self.clock.failed

    @property
    def failure_reason(self) -> str | None:
        return self.clock.failure_reason

    def config_dict(self) -> dict:
        return self.clock.config_dict()

    def summary(self) -> dict:
        """Return feedback counters; policy calls include an unexecuted failure."""
        return self.clock.summary()

    def reset(self) -> None:
        super().reset()
        self.clock.reset()
        self.diagnostics = {}

    def advance(self, obs: dict, env_id: int) -> torch.Tensor:
        """Return an 8D absolute EE action and synchronized feedback diagnostics."""
        if not self.trajectory_generated:
            self.generate_trajectory(obs, env_id)
            self.trajectory_generated = True
        measured = obs["policy"][env_id]
        widths = {"ee_pos": 3, "ee_quat": 4, "base_lin_vel": 3, "base_ang_vel": 3, "gripper_contact_force_n": 2}
        missing = [name for name in widths if name not in measured]
        if missing:
            raise ValueError(f"Adaptive lemon expert requires measured fields: {missing}.")
        for name, width in widths.items():
            if not torch.is_tensor(measured[name]) or tuple(measured[name].shape) != (width,):
                raise ValueError(f"Adaptive lemon expert requires {name} as a ({width},) measured tensor.")
        if not bool(torch.isfinite(torch.cat([measured[name] for name in widths])).all().item()):
            raise ValueError("Adaptive lemon expert received nonfinite telemetry.")
        target_pos, target_quat, gripper_cmd = self._get_target_pose(self.clock.trajectory_step)
        target_quat = math_utils.quat_unique(self._apply_initial_orientation_offset(target_quat))
        measured_quat = measured["ee_quat"]
        measured_quat_norm = torch.linalg.vector_norm(measured_quat)
        target_quat_norm = torch.linalg.vector_norm(target_quat)
        if measured_quat_norm.item() <= 1e-8 or target_quat_norm.item() <= 1e-8:
            raise ValueError("Adaptive lemon expert received a zero orientation quaternion.")
        quaternion_dot = torch.sum((measured_quat / measured_quat_norm) * (target_quat / target_quat_norm))
        orientation_error = math.degrees(2.0 * math.acos(min(1.0, abs(float(quaternion_dot.item())))))
        contacts = measured["gripper_contact_force_n"].reshape(-1)
        if contacts.numel() != 2:
            raise ValueError("Adaptive lemon expert requires separate left/right contact magnitudes.")
        telemetry = GateTelemetry(
            base_speed_m_s=float(torch.linalg.vector_norm(measured["base_lin_vel"]).item()),
            base_angular_speed_deg_s=math.degrees(float(torch.linalg.vector_norm(measured["base_ang_vel"]).item())),
            ee_position_error_m=float(torch.linalg.vector_norm(target_pos - measured["ee_pos"]).item()),
            ee_orientation_error_deg=orientation_error,
            left_contact_force_n=float(contacts[0].item()),
            right_contact_force_n=float(contacts[1].item()),
        )
        self.diagnostics = self.clock.advance(telemetry)
        action = torch.cat([target_pos, target_quat, target_pos.new_tensor([gripper_cmd])])
        self.diagnostics["actual_action"] = action.detach().cpu().tolist()

        # These are descriptive references to the original schedule, not
        # alternative closed-loop rollouts or claims of causal optimality.
        references = {
            "ungated_next": self.diagnostics["virtual_before"] + 1,
            "time_schedule": self.step_count,
        }
        for prefix, index in references.items():
            reference_pos, reference_quat, reference_gripper = self._get_target_pose(index)
            reference_quat = math_utils.quat_unique(self._apply_initial_orientation_offset(reference_quat))
            reference = torch.cat([reference_pos, reference_quat, reference_pos.new_tensor([reference_gripper])])
            self.diagnostics[prefix + "_action"] = reference.detach().cpu().tolist()
            self.diagnostics[prefix + "_position_delta_m"] = float(
                torch.linalg.vector_norm(target_pos - reference_pos).item()
            )
            self.diagnostics[prefix + "_gripper_delta"] = abs(float(gripper_cmd - reference_gripper))
        self.step_count += 1
        return action.unsqueeze(0)
