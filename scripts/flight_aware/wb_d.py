# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Per-episode WholeBody planning for paired, full-length v2 evaluations."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import wb_c_noise as paired
from prepare_joint_data import require
from wb_b import check_server
from wb_b_plans import CHUNK, HZ, STRIDE
from wb_c_plans import make_block
from wb_d_motion import Motion

CONTROLLERS = {"D0": "C0", "D1": "C1", "D2": "C3"}


def validate_server(metadata: dict, expected_checkpoint: str) -> None:
    """Require the same paired service, checkpoint, dataset and sampling seed as C."""
    check_server(metadata, expected_checkpoint)
    require(metadata.get("paired_noise_protocol") == paired.PROTOCOL, "Expected the serve-c paired service on 8006")


class PairedTrial:
    """Hold only this rollout's previous plan, motion statistics and request audit."""

    def __init__(self, variant: str, seed: int, initial_obs: dict):
        self.variant = variant
        self.seed = seed
        self.motion = Motion(initial_obs)
        self.noise: list[str] = []
        self.initial_state: dict[str, list] = {}
        self.first_image = ""
        self.events: dict[str, dict[str, float]] = {}

    def infer(self, client: Any, example: dict, step: int) -> dict:
        """Pair by scene and request number, even when other variants finish earlier."""
        chunk = len(self.noise)
        require(step == chunk * CHUNK * STRIDE, f"Unexpected replan at step {step}")
        if chunk == 0:
            self.initial_state = {
                key.removeprefix("am_bench/"): value.tolist()
                for key, value in example.items()
                if key.startswith("am_bench/") and not key.endswith("_image")
            }
            self.first_image = paired.digest(example["am_bench/ee_image"])
        noise = paired.draw_noise(self.seed, chunk)
        expected = paired.digest(noise)
        result = client.infer({**example, paired.NOISE_KEY: noise})
        require(result.get(paired.ACK_KEY) == expected, f"Missing or wrong noise acknowledgement at step {step}")
        self.noise.append(expected)
        return result

    def sample(self, obs: dict, diagnostics: dict, battery: dict) -> None:
        """Save matched milestones from pre-reset energy even if the trial later depletes."""
        self.motion.sample(obs, diagnostics)
        for name, reached in (
            ("first_3s", diagnostics["timestep"] == 3 * HZ),
            ("first_contact", self.motion.first_contact_s is not None),
            ("first_pickup", self.motion.first_pickup_s is not None),
        ):
            if reached and name not in self.events:
                self.events[name] = {
                    key: float(battery[key][0]) for key in ("elapsed_s", "rotor_energy_j", "energy_used_j")
                }

    def summary(self) -> dict:
        return {
            "variant": self.variant,
            "seed": self.seed,
            "initial_state": self.initial_state,
            "image_sha256": self.first_image,
            "noise_sha256": self.noise,
            "milestones": self.events,
            **self.motion.summary(),
        }


class Trial(PairedTrial):
    """Apply the WholeBody D interpolation treatments on a paired rollout."""

    def __init__(self, variant: str, seed: int, initial_obs: dict):
        super().__init__(variant, seed, initial_obs)
        self.previous: np.ndarray | None = None
        self.corrections: list[float] = []

    def summary(self) -> dict:
        return {**super().summary(), "first_xyz_correction_mm": self.corrections}

    def apply(self, actions: np.ndarray, original: deque) -> deque:
        """Apply the C controller after canonical action expansion and before env.step."""
        import torch

        require(actions.shape == (50, 12) and np.isfinite(actions).all(), "Invalid 50 x 12 predictions")
        require((np.linalg.norm(actions[:, 3:7], axis=1) > 1e-6).all(), "Invalid policy quaternion")
        linear = torch.stack(list(original))
        ref = linear.detach().cpu().numpy()
        block = make_block(CONTROLLERS[self.variant], actions, ref, self.previous)
        require(np.isfinite(block).all() and np.array_equal(block[:, 3:], ref[:, 3:]), "Invalid execution block")
        self.corrections.append(float(np.linalg.norm(block[STRIDE - 1, :3] - actions[0, :3]) * 1000))
        self.previous = actions.copy()
        if self.variant == "D0":
            return original
        return deque(torch.from_numpy(block).to(device=linear.device).unbind())
