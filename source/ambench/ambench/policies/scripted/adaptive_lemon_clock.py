# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Telemetry-driven timing gates for the existing lemon waypoint trajectory.

This module deliberately has no simulator, Torch, trial-condition, or random
schedule dependency. The geometry and the low-level controller are unchanged;
measured stability/contact determine when the expert leaves a waypoint.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class AdaptiveGateConfig:
    """Provisional limits for a collection pilot, not calibrated flight bounds.

    Motion/error limits are entry thresholds. Once a stable interval begins,
    hysteresis permits values up to ``hysteresis_ratio`` times those limits.
    Both contact magnitudes must always exceed ``contact_force_n`` at the pull
    and release gates; contact thresholds do not use the motion hysteresis
    multiplier.
    """

    base_speed_m_s: float = 0.08
    base_angular_speed_deg_s: float = 5.0
    ee_position_error_m: float = 0.02
    ee_orientation_error_deg: float = 3.0
    contact_force_n: float = 0.3
    stable_dwell_s: float = 0.12
    max_gate_wait_s: float = 3.0
    hysteresis_ratio: float = 1.25

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a finite positive number.")
        if self.hysteresis_ratio < 1.0:
            raise ValueError("hysteresis_ratio must be at least one.")
        if self.max_gate_wait_s <= self.stable_dwell_s:
            raise ValueError("max_gate_wait_s must exceed stable_dwell_s.")


@dataclass(frozen=True)
class GateTelemetry:
    """Measured nonnegative scalars for one synchronized pre-action state."""

    base_speed_m_s: float
    base_angular_speed_deg_s: float
    ee_position_error_m: float
    ee_orientation_error_deg: float
    left_contact_force_n: float
    right_contact_force_n: float

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be a finite nonnegative measurement.")


class AdaptiveLemonClock:
    """Advance the original trajectory clock only after feedback gates pass.

    ``trajectory_step`` is the next sample to command. ``advance`` evaluates
    telemetry against that sample, returns its diagnostics, then advances or
    holds the clock for the following call. A failed gate remains frozen until
    reset; callers must end the failed collection attempt explicitly.
    """

    def __init__(
        self,
        step_dt_s: float,
        config: AdaptiveGateConfig | None = None,
        gates: tuple[tuple[int, str, bool], ...] = (
            (550, "approach", False),
            (600, "close", False),
            (650, "pull", True),
            (1570, "release", True),
        ),
    ) -> None:
        if isinstance(step_dt_s, bool) or not math.isfinite(step_dt_s) or step_dt_s <= 0:
            raise ValueError("step_dt_s must be finite and positive.")
        self.step_dt_s = float(step_dt_s)
        self.config = config if config is not None else AdaptiveGateConfig()
        if not gates:
            raise ValueError("At least one feedback gate is required.")
        previous_step = -1
        names: set[str] = set()
        for step, name, requires_contact in gates:
            if isinstance(step, bool) or not isinstance(step, int) or step <= previous_step:
                raise ValueError("Gate steps must be nonnegative, unique and increasing integers.")
            if not isinstance(name, str) or not name or name in names:
                raise ValueError("Gate names must be unique nonempty strings.")
            if not isinstance(requires_contact, bool):
                raise ValueError("The contact requirement must be a boolean.")
            previous_step = step
            names.add(name)
        self.gates = {step: (name, requires_contact) for step, name, requires_contact in gates}
        self.reset()

    def reset(self) -> None:
        """Clear virtual time, dwell history and any terminal gate failure."""
        self.trajectory_step = 0
        self.policy_calls = 0
        self.failed = False
        self.failure_reason: str | None = None
        self.released_gates: list[str] = []
        self.held_steps_by_gate = {name: 0 for name, _ in self.gates.values()}
        self.blocked_steps_by_gate = {name: 0 for name, _ in self.gates.values()}
        self._active_gate: str | None = None
        self._gate_steps = 0
        self._stable_steps = 0
        self._stable_latched = False

    def config_dict(self) -> dict:
        """Return JSON-compatible timing, units and threshold definitions."""
        return {
            "step_dt_s": self.step_dt_s,
            "gate_thresholds": asdict(self.config),
            "gates": [
                {"trajectory_step": step, "name": name, "requires_bilateral_contact": contact}
                for step, (name, contact) in self.gates.items()
            ],
            "scope": "Feedback-gated timing of the original EE waypoint geometry; not a whole-body policy.",
        }

    def summary(self) -> dict:
        """Summarize policy calls and holds, not physical steps or task success."""
        return {
            "policy_calls": self.policy_calls,
            "trajectory_step": self.trajectory_step,
            "held_steps_by_gate": dict(self.held_steps_by_gate),
            "blocked_steps_by_gate": dict(self.blocked_steps_by_gate),
            "released_gates": list(self.released_gates),
            "failed": self.failed,
            "failure_reason": self.failure_reason,
        }

    def advance(self, telemetry: GateTelemetry) -> dict:
        """Consume current measurements and return the commanded-step record.

        Args:
            telemetry: Scalars computed against the current virtual target,
                from the same observation that will be paired with the action.

        Returns:
            A JSON-compatible diagnostic record. ``virtual_before`` denotes
            the target commanded now; ``virtual_after`` is the next target.
            ``held`` means feedback prevented the next virtual time increment.
        """
        if not isinstance(telemetry, GateTelemetry):
            raise TypeError("telemetry must be a GateTelemetry measurement.")
        before = self.trajectory_step
        gate_name, requires_contact = self.gates.get(before, (None, False))
        held, stable, released = False, False, False
        reasons = ["tracking"]
        if self.failed:
            held = True
            reasons = ["failed"]
        elif gate_name is None:
            self.trajectory_step += 1
        else:
            if self._active_gate != gate_name:
                self._active_gate = gate_name
                self._gate_steps = 0
                self._stable_steps = 0
                self._stable_latched = False
            self._gate_steps += 1
            multiplier = self.config.hysteresis_ratio if self._stable_latched else 1.0
            checks = (
                ("base_speed_m_s", "wait_base_speed"),
                ("base_angular_speed_deg_s", "wait_base_angular_speed"),
                ("ee_position_error_m", "wait_ee_position"),
                ("ee_orientation_error_deg", "wait_ee_orientation"),
            )
            reasons = [
                reason
                for field, reason in checks
                if getattr(telemetry, field) > getattr(self.config, field) * multiplier
            ]
            if requires_contact and min(telemetry.left_contact_force_n, telemetry.right_contact_force_n) < (
                self.config.contact_force_n
            ):
                reasons.append("wait_contacts")
            stable = not reasons
            if stable:
                self._stable_latched = True
                self._stable_steps += 1
            else:
                self._stable_latched = False
                self._stable_steps = 0
                self.blocked_steps_by_gate[gate_name] += 1
            stable_elapsed_s = max(0, self._stable_steps - 1) * self.step_dt_s
            gate_elapsed_s = max(0, self._gate_steps - 1) * self.step_dt_s
            if stable and stable_elapsed_s + 1e-12 >= self.config.stable_dwell_s:
                released = True
                reasons = ["gate_released"]
                self.released_gates.append(gate_name)
                self.trajectory_step += 1
            else:
                held = True
                if stable:
                    reasons = ["stability_dwell"]
                if gate_elapsed_s + 1e-12 >= self.config.max_gate_wait_s:
                    self.failed = True
                    self.failure_reason = f"{gate_name}_gate_timeout"
                    reasons.append("gate_timeout")
        if held and gate_name is not None:
            self.held_steps_by_gate[gate_name] += 1
        record = {
            "call_index": self.policy_calls,
            "time_s": self.policy_calls * self.step_dt_s,
            "virtual_before": before,
            "virtual_after": self.trajectory_step,
            "gate_name": gate_name,
            "requires_bilateral_contact": requires_contact,
            "held": held,
            "stable": stable,
            "gate_released": released,
            "reason": "|".join(reasons),
            "reasons": reasons,
            "gate_elapsed_s": max(0, self._gate_steps - 1) * self.step_dt_s if gate_name is not None else 0.0,
            "stable_elapsed_s": max(0, self._stable_steps - 1) * self.step_dt_s if gate_name is not None else 0.0,
            "failed": self.failed,
            "failure_reason": self.failure_reason,
            "gate_thresholds": asdict(self.config),
            **asdict(telemetry),
        }
        self.policy_calls += 1
        return record
