# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Resolve optional lemon contact material modes without importing Isaac Sim."""

import math
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class LemonContactModel:
    mode: str
    stiffness: float
    damping: float

    @property
    def override_material(self) -> bool:
        return self.mode != "rigid"


def resolve_lemon_contact_model(env: Mapping[str, str]) -> LemonContactModel:
    """Original rigid is unchanged; matched rigid copies its material with compliance disabled."""
    mode = env.get("AMBENCH_LEMON_CONTACT_MODEL", "rigid").strip().lower()
    if mode not in {"rigid", "matched_rigid", "compliant"}:
        raise ValueError(f"Unsupported AMBENCH_LEMON_CONTACT_MODEL: {mode!r}")
    if mode != "compliant":
        return LemonContactModel(mode, 0.0, 0.0)
    stiffness = float(env.get("AMBENCH_LEMON_CONTACT_STIFFNESS", "2000"))
    damping = float(env.get("AMBENCH_LEMON_CONTACT_DAMPING", "10"))
    if not math.isfinite(stiffness) or stiffness <= 0:
        raise ValueError("Compliant contact stiffness must be positive and finite.")
    if not math.isfinite(damping) or damping < 0:
        raise ValueError("Compliant contact damping must be nonnegative and finite.")
    return LemonContactModel(mode, stiffness, damping)
