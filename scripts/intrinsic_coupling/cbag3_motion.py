# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Contact probes and reach-aware allocation of a commanded tool displacement.

At a retry, the UAV can advance while the open arm counter-moves at the
retreated waypoint. Both trial arms then approach the same world target.
Only joint and base commands enter the workspace check.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from branch_xz_plan import make_case
from correction_v3 import MAX_DELTA_RAD
from plan import (
    APPROACH_M,
    DISTANCES,
    DT,
    PULL_M,
    ArmFK,
    require,
    samples,
    segment,
    validate_segments,
)

LONG_DISTANCE_M = 1.095
PROBE_M = 0.003
BASE_ADVANCE_M = 0.05
BASE_MOVE_S = 1.2
BASE_SETTLE_S = 0.4
PROBE_DURATION_S = 1.0
RETRY_DURATION_S = 4.0 + BASE_MOVE_S + BASE_SETTLE_S


class Unreachable(RuntimeError):
    """The requested action cannot be staged, closed and pulled within the arm limits."""


def long_case(seed: int, x: int, z: int) -> dict:
    """Build an extended-reach case with the same far-group observation and original trajectory builder."""
    # make_case resolves its initial standoff by name in the legacy distance table.
    # Use a distinct temporary key in the planning process and always restore the table.
    key = "cbag3_long"
    require(key not in DISTANCES, "Concurrent long-case initialization")
    DISTANCES[key] = LONG_DISTANCE_M
    try:
        case = make_case(ArmFK(), key, seed, x, z)
    finally:
        del DISTANCES[key]
    case["level"] = "far"
    case["start_distance_m"] = LONG_DISTANCE_M
    return case


def iter_commands(
    segments: list[dict], base: np.ndarray | list[float] | None = None
) -> Iterator[tuple[str, np.ndarray, float, np.ndarray]]:
    """Pair the original joint samples with synchronized minimum-jerk base references in metres."""
    current = np.asarray(base, dtype=float) if base is not None else None
    for part in segments:
        start = np.asarray(part.get("base_start_m", current), dtype=float)
        end = np.asarray(part.get("base_end_m", start), dtype=float)
        require(start.shape == end.shape == (3,) and np.isfinite([start, end]).all(), "Invalid base reference")
        require(current is None or np.linalg.norm(start - current) < 1e-8, "Discontinuous base reference")
        steps = round(part["duration_s"] / DT)
        for tick, (phase, q, grip) in enumerate(samples([part]), 1):
            u = tick / steps
            progress = u**3 * (10 + u * (-15 + 6 * u))
            yield phase, q, grip, start + progress * (end - start)
        current = end


class Motion:
    """Plan from the current closed pose. A successful retry advances the command state."""

    def __init__(self, case: dict):
        self.fk = ArmFK()
        self.base = np.asarray(case["base"], dtype=float).copy()
        self.initial = [self._at_base(part, self.base) for part in case["segments"][:-2]]
        self._final = [self._at_base(part, self.base) for part in case["segments"][-2:]]
        require([s["phase"] for s in self.initial[-3:]] == ["approach", "align", "close"], "Bad approach")
        require([s["phase"] for s in self._final] == ["pull", "retain"], "Bad finish")
        self._approach = np.asarray(self.initial[-3]["knots"])
        self.target = self.base + self.fk.fk(self._approach[-1])[0]

    def probe(self) -> list[dict]:
        """Load, hold and unload with closed fingers, returning to exactly the prior joint reference."""
        q = self._approach[-1]
        position = self.fk.fk(q)[0]
        try:
            path = self.fk.path(position, position - [PROBE_M, 0.0, 0.0], q)
            path[0] = q
            parts = [
                segment("probe_load", path, 0.3, -1),
                segment("probe_hold", path[-1], 0.2, -1),
                segment("probe_return", path[::-1], 0.3, -1),
                segment("probe_settle", q, 0.2, -1),
            ]
            validate_segments(self.fk, q, parts)
        except RuntimeError as exc:
            raise Unreachable(f"Probe path unavailable: {exc}") from exc
        return [self._at_base(part, self.base) for part in parts]

    def finish(self) -> list[dict]:
        """Return the prevalidated pull and hold from this closure."""
        return self._final

    def retry(self, dx: int, dz: int, team: bool, *, always_move: bool = False) -> tuple[list[dict], dict]:
        """Plan a relative X-Z change in mm. Commit the new pose only after validating the pull."""
        require(np.isfinite([dx, dz]).all(), "Invalid relative command")
        target = self.target + np.array([dx, 0, dz]) / 1000.0
        advance_m = 0.0
        reason = "arm_only"
        reserve = None
        # Reserve the shoulder and elbow travel that CenterCorrection can request.
        # This is a local workspace test, independent of the cause of the regrasp.
        if always_move:
            advance_m, reason = BASE_ADVANCE_M, "fixed_base_step"
        elif team:
            try:
                candidate = self.fk.ik(target - self.base, self._approach[-1])
                reserve = float(np.min((self.fk.hi - candidate)[:2]))
                reason = "arm_in_workspace"
                if reserve < MAX_DELTA_RAD:
                    advance_m, reason = BASE_ADVANCE_M, "extension_margin"
            except RuntimeError:
                advance_m, reason = BASE_ADVANCE_M, "arm_ik_failed"

        displacement = np.array([advance_m, 0.0, 0.0])
        base = self.base + displacement
        standoff = self.fk.fk(self._approach[0])[0]
        goal = target - base
        pre = goal - [APPROACH_M, 0.0, 0.0]
        try:
            # Counter-move only after releasing and retreating. The same interpolation
            # law for joints and base keeps the wrist near the world standoff point.
            hold = self._approach[0:1].copy()
            if advance_m:
                hold = self.fk.path(standoff, standoff - displacement, self._approach[0])
            shift = self.fk.path(standoff - displacement, pre, hold[-1])
            approach = self.fk.path(pre, goal, shift[-1])
            pull = self.fk.path(goal, goal - [PULL_M, 0.0, 0.0], approach[-1])
            q = self._approach[-1]
            parts = [
                self._at_base(segment("retry_open", q, 0.4, 1), self.base),
                self._at_base(segment("retry_retreat", self._approach[::-1], 0.8, 1), self.base),
                self._at_base(segment("retry_base", hold, BASE_MOVE_S, 1), self.base, base),
                self._at_base(segment("retry_settle", hold[-1], BASE_SETTLE_S, 1), base),
                self._at_base(segment("retry_shift", shift, 0.6, 1), base),
                self._at_base(segment("retry_approach", approach, 1.5, 1), base),
                self._at_base(segment("align", approach[-1], 0.1, 1), base),
                self._at_base(segment("close", approach[-1], 0.6, -1), base),
            ]
            finish = [
                self._at_base(segment("pull", pull, 1.5, -1), base),
                self._at_base(segment("retain", pull[-1], 1.0, -1), base),
            ]
            speed = validate_segments(self.fk, q, parts + finish)
            error = np.linalg.norm(self.fk.fk(approach[-1])[0] - goal)
            require(error < 0.001, "World target residual above 1 mm")
        except RuntimeError as exc:
            raise Unreachable(f"Retry path unavailable: {exc}") from exc

        self.base, self.target = base, target
        self._approach, self._final = approach, finish
        return parts, {
            "base_dx_mm": round(1000 * advance_m),
            "reason": reason,
            "stationary_reserve_rad": reserve,
            "allocated_reserve_rad": float(np.min((self.fk.hi - approach[-1])[:2])),
            "target_error_mm": float(1000 * error),
            "max_joint_speed_rad_s": float(speed),
        }

    @staticmethod
    def _at_base(part: dict, start: np.ndarray, end: np.ndarray | None = None) -> dict:
        return {**part, "base_start_m": start.tolist(), "base_end_m": (start if end is None else end).tolist()}
