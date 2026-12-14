# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Observation-only extension of AM-Bench's existing 8D EE policy interface."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import numpy as np

from ambench.flight_state import FLIGHT_STATE_DIM, assemble_flight_state

EE_STATE_DIM = 8
FORCE_FIELD = "gripper_contact_force_n"
FORCE_KEY = "am_bench/" + FORCE_FIELD
VARIANTS = {
    "ee": (False, False),
    "force": (True, False),
    "ee-flight": (False, True),
    "force-flight": (True, True),
}


def variant_state_dim(variant: str) -> int:
    """Return the unpadded state dimension for a named matched baseline."""
    force_aware, flight_aware = VARIANTS[variant]
    return EE_STATE_DIM + 2 * force_aware + FLIGHT_STATE_DIM * flight_aware


@dataclasses.dataclass(frozen=True)
class FlightAwareInputs:
    """Retain the upstream EE anchor/cache and append measured sensor state.

    The base transform still owns image processing and action coordinates.
    In the EE-local-relative representation its first seven state entries
    are the identity EE pose; this wrapper preserves that original behavior.
    """

    base_inputs: Callable[[dict], dict]
    force_aware: bool = False
    flight_aware: bool = True

    def __call__(self, data: dict) -> dict:
        extras = []
        if self.force_aware:
            if FORCE_KEY not in data:
                raise KeyError(f"Force-aware policy requires measured {FORCE_KEY}.")
            force = np.asarray(data[FORCE_KEY], dtype=np.float32)
            if force.shape != (2,) or not np.isfinite(force).all() or (force < 0).any():
                raise ValueError("Finger contact forces need finite, nonnegative shape (2,).")
            extras.append(force)
        if self.flight_aware:
            extras.append(assemble_flight_state(data, prefix="am_bench/"))

        result = self.base_inputs(data)
        state = np.asarray(result["state"], dtype=np.float32)
        if state.shape != (EE_STATE_DIM,):
            raise ValueError(f"Expected the original 8D EE state, got {state.shape}.")
        result["state"] = np.concatenate([state, *extras]).astype(np.float32, copy=False)
        return result
