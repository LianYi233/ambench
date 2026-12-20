# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Use common random numbers across closed-loop comparisons, independent of request order."""

from __future__ import annotations

import hashlib
import inspect
from typing import Any

import numpy as np

PROTOCOL = "wb_c_explicit_noise_v1"
NOISE_SHAPE = (50, 32)
NOISE_KEY = "_wb_c_noise"
ACK_KEY = "_wb_c_noise_sha256"


def draw_noise(seed: int, chunk: int, serve_seed: int = 2000) -> np.ndarray:
    """Pair by scene and call index. The 32 channels include model padding."""
    rng = np.random.Generator(np.random.PCG64([serve_seed, seed, chunk]))
    return rng.standard_normal(NOISE_SHAPE, dtype=np.float32)


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


class PairedPolicy:
    """Expose the existing PyTorch OpenPI noise argument on a dedicated service."""

    def __init__(self, policy: Any):
        if "noise" not in inspect.signature(policy.infer).parameters:
            raise ValueError("C evaluation requires an OpenPI Policy.infer(obs, *, noise=...) implementation.")
        self.policy = policy

    def infer(self, example: dict) -> dict:
        # Do not send the noise key to observation transforms or mutate an unpacked array.
        obs = dict(example)
        noise = obs.pop(NOISE_KEY, None)
        if (
            not isinstance(noise, np.ndarray)
            or noise.shape != NOISE_SHAPE
            or noise.dtype != np.float32
            or not np.isfinite(noise).all()
        ):
            raise ValueError("C evaluation requires finite float32 sampling noise of shape (50, 32).")
        ack = digest(noise)
        output = self.policy.infer(obs, noise=noise.copy())
        return {**output, ACK_KEY: ack}
