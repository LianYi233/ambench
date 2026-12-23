# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Causal controlled-delivery evidence for a single admitted 120 Hz lemon trial.

The same state machine runs before simulator auto-reset and on archived physical
samples. It only sees evidence up to the current step. Budget ties and whether
a missing/incomplete trajectory can be scored are the caller's responsibility.
"""

from __future__ import annotations

import math
from collections import deque
from statistics import median

# Keep the physical evidence required to replay a decision in the compact result archive.
SAMPLE_FIELDS = (
    "pose_valid",
    "pickup_verified",
    "lemon_in_bin",
    "lemon_released",
    "delivery_confirmed",
    "gripper_contact_force_n",
    "gripper_width_m",
    "lemon_center_container",
    "container_goal_min_m",
    "container_goal_max_m",
    "gripper_command",
)

PROTOCOL = {
    "name": "controlled_delivery_v3",
    "hz": 120,
    "contact_threshold_n": 0.05,
    "hold_s": 0.20,
    "dropout_steps": 1,
    "single_finger_transition_s": 0.05,
    "zone_tolerance_m": 0.002,
    "max_release_above_rim_m": 0.25,
    "min_command_rise": 0.20,
    "min_width_rise_m": 0.002,
    "width_response_s": 0.05,
    "confirm_s": 0.30,
    "max_release_to_confirmation_s": 1.0,
}
_HZ = PROTOCOL["hz"]
_HOLD = round(_HZ * PROTOCOL["hold_s"])
_TRANSITION = round(_HZ * PROTOCOL["single_finger_transition_s"])
_RESPONSE = round(_HZ * PROTOCOL["width_response_s"])
_CONFIRM = round(_HZ * PROTOCOL["confirm_s"])
_DEADLINE = round(_HZ * PROTOCOL["max_release_to_confirmation_s"])


class ControlledDelivery:
    """Require sustained carry, a local opening command and a matching physical release."""

    def __init__(self) -> None:
        self.step = 0
        self.first_pickup_s = self.first_hold_s = self.first_v2_s = self.confirmed_s = None
        self.attempts = self.release_count = 0
        self.last_release: dict | None = None
        self.first_rejection: dict | None = None
        self.status = "no_pickup"
        self.reason = "no_verified_pickup"
        # Each hold sample is (step, command, measured width, in release zone).
        self._hold: deque[tuple[int, float, float, bool]] = deque(maxlen=_HOLD + 1)
        self._last_contact_in_zone = False
        self._armed = False
        self._pending: dict | None = None
        self._active = False
        self._in_bin_steps = 0

    def _reject(self, status: str, reason: str) -> None:
        if self.first_rejection is None:
            self.first_rejection = {
                "time_s": self.step / _HZ,
                "status": status,
                "reason": reason,
            }
        self.status, self.reason = status, reason
        self._hold.clear()
        self._pending = None
        self._active = self._armed = False
        self._in_bin_steps = 0

    def update(self, row: dict, command: float) -> bool:
        """Consume one pre-reset sample and its applied gripper command, in order."""
        if self.confirmed_s is not None:
            raise ValueError("Trial has already reached controlled delivery.")
        step = row["timestep"]
        if (
            type(step) is not int
            or step != self.step + 1
            or not math.isclose(row["time_s"], step / _HZ, rel_tol=1e-6, abs_tol=1e-6)
        ):
            raise ValueError("Expected consecutive 120 Hz delivery evidence starting at step one.")
        flags = (
            "pose_valid",
            "pickup_verified",
            "lemon_in_bin",
            "lemon_released",
            "delivery_confirmed",
        )
        if any(type(row[key]) is not bool for key in flags):
            raise ValueError("Expected boolean delivery diagnostics.")
        forces, width = row["gripper_contact_force_n"], row["gripper_width_m"]
        center, lo, hi = (
            row["lemon_center_container"],
            row["container_goal_min_m"],
            row["container_goal_max_m"],
        )
        if (
            len(forces) != 2
            or any(len(v) != 3 for v in (center, lo, hi))
            or not all(
                type(x) in (float, int) and math.isfinite(x) for x in (*forces, width, command, *center, *lo, *hi)
            )
            or min(forces) < 0
            or any(a >= b for a, b in zip(lo, hi, strict=True))
        ):
            raise ValueError("Invalid contact, opening or geometry evidence.")
        # Match the actuator saturation. A threshold comparison in the simulator
        # uses float32, so only reject a material discrepancy at the threshold.
        command = max(-1.0, min(1.0, float(command)))
        threshold = PROTOCOL["contact_threshold_n"]
        released = row["lemon_released"]
        if released != (max(forces) <= threshold) and abs(max(forces) - threshold) > 1e-7:
            raise ValueError("Release flag disagrees with finger forces.")
        self.step = step
        t = row["time_s"]
        if row["delivery_confirmed"] and self.first_v2_s is None:
            self.first_v2_s = t
        if not row["pickup_verified"]:
            if self.first_pickup_s is not None:
                raise ValueError("Latched pickup evidence disappeared within a trial.")
            return False
        if self.first_pickup_s is None:
            self.first_pickup_s = t
            self.status, self.reason = (
                "no_sustained_hold",
                "insufficient_bilateral_contact",
            )
        if not row["pose_valid"]:
            self._reject("release_unverified", "invalid_fruit_pose")
            return False

        pad = PROTOCOL["zone_tolerance_m"]
        zone = (
            all(lo[i] - pad <= center[i] <= hi[i] + pad for i in (0, 1))
            and lo[2] - pad <= center[2] <= hi[2] + PROTOCOL["max_release_above_rim_m"]
        )
        # A fresh outside-bin hold can recover a dropped fruit. The v2 pickup
        # flag is latched, so it cannot by itself restore delivery eligibility.
        if self._active and not released:
            self._reject("delivery_unconfirmed", "contact_after_release")
        if not self._active:
            if not released:
                self._last_contact_in_zone = zone
            if not released and min(forces) > threshold:
                self._in_bin_steps = 0
                if not self._armed and row["lemon_in_bin"]:
                    self._hold.clear()
                    return False
                self._pending = None
                self._hold.append((step, command, width, zone))
                # Even short gaps can accumulate. Never compare the opening
                # with a stale command after repeated one-finger contacts.
                if self._armed and step - self._hold[0][0] > _HOLD + _TRANSITION:
                    self._reject("early_slip", "lost_bilateral_contact")
                    return False
                if len(self._hold) > _HOLD and not self._armed:
                    self._armed = True
                    self.attempts += 1
                    if self.first_hold_s is None:
                        self.first_hold_s = t
                    self.status, self.reason = "carrying", "awaiting_separation"
                return False
            if not self._armed:
                self._hold.clear()
                return False
            last_step, _, _, last_zone = self._hold[-1]
            if not released:
                self._pending = None
                self._in_bin_steps = 0
                if step - last_step > _TRANSITION:
                    self._reject("early_slip", "lost_bilateral_contact")
                return False
            if self._pending is None:
                # Freeze command and position at first separation. Later policy
                # actions cannot convert an already dropped fruit into a release.
                baseline = list(self._hold)[: _HOLD // 2]
                self._pending = {
                    "time_s": t,
                    "step": step,
                    "in_zone": last_zone and self._last_contact_in_zone and zone,
                    "center_m": list(center),
                    "command_rise": command - median(x[1] for x in baseline),
                    "baseline_width_m": median(x[2] for x in baseline),
                    "width_rise_m": 0.0,
                    "opening_confirmed": False,
                }
            event = self._pending
            event["width_rise_m"] = max(event["width_rise_m"], width - event["baseline_width_m"])
            self._in_bin_steps = self._in_bin_steps + 1 if row["lemon_in_bin"] else 0
            if step - event["step"] < PROTOCOL["dropout_steps"]:
                return False
            self.release_count += 1
            self.last_release = event
            self._pending = None
            self._hold.clear()
            self._armed = False
            if not event["in_zone"]:
                self._reject("early_slip", "separated_outside_release_zone")
                return False
            if event["command_rise"] < PROTOCOL["min_command_rise"]:
                self._reject("release_unverified", "no_prior_opening_command")
                return False
            self._active = True
            self.status, self.reason = (
                "delivery_unconfirmed",
                "awaiting_opening_and_delivery",
            )
        else:
            self._in_bin_steps = self._in_bin_steps + 1 if row["lemon_in_bin"] else 0

        event = self.last_release
        age = step - event["step"]
        if age <= _RESPONSE:
            event["width_rise_m"] = max(event["width_rise_m"], width - event["baseline_width_m"])
            event["opening_confirmed"] = event["width_rise_m"] >= PROTOCOL["min_width_rise_m"]
        if not event["opening_confirmed"] and age >= _RESPONSE:
            self._reject("release_unverified", "no_measured_opening")
        elif age > _DEADLINE:
            self._reject("delivery_unconfirmed", "release_window_expired")
        elif event["opening_confirmed"] and self._in_bin_steps > _CONFIRM and row["delivery_confirmed"]:
            self.confirmed_s = t
            self.status, self.reason = (
                "controlled_delivery",
                "verified_opening_and_delivery",
            )
            return True
        return False

    def summary(self) -> dict:
        """Return bounded evidence even if the fruit is never delivered."""
        status = self.status
        if self.first_v2_s is not None and status == "early_slip":
            status = "accidental_in_bin"
        return {
            "controlled": self.confirmed_s is not None,
            "status": status,
            "reason": self.reason,
            "first_pickup_s": self.first_pickup_s,
            "first_hold_s": self.first_hold_s,
            "first_v2_s": self.first_v2_s,
            "release_s": self.last_release["time_s"] if self.last_release else None,
            "confirmed_s": self.confirmed_s,
            "attempts": self.attempts,
            "release_count": self.release_count,
            "last_release": self.last_release,
            "first_rejection": self.first_rejection,
        }
