# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""W0–W4. Change only the two motion penalties of the EE-Flight floating-base IK."""

from __future__ import annotations

import csv
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import wb_c_noise as paired
from controlled_delivery import PROTOCOL as PROTOCOL
from controlled_delivery import SAMPLE_FIELDS, ControlledDelivery
from prepare_joint_data import require
from wb_b_plans import CHUNK, HZ, STRIDE
from wb_d import PairedTrial

RULES = {
    "W0": "original",
    "W1": "favor_base",
    "W2": "favor_arm",
    "W3": "planned_phase",
    "W4": "planned_phase_and_feedback",
}
FIXED = {"W0": 0.0, "W1": -1.0, "W2": 1.0}
CHECKPOINT = "/pi05_am_bench_lemon_ee_flight/joint116-2gpu-fullft-10000-seed0/10000"
BASE = "smoothness_base_pos"
ARM = "smoothness_joints"


def validate_server(metadata: dict, expected_checkpoint: str) -> None:
    """Reject the ordinary (unpaired) EE server and the 12D WholeBody service."""
    checkpoint = expected_checkpoint.rstrip("/")
    require(checkpoint.endswith(CHECKPOINT), "Expected the joint116 2-GPU EE-Flight checkpoint at step 10000")
    expected = dict(
        checkpoint=checkpoint,
        dataset_id="am_bench/lemon_flight116",
        input_variant="ee-flight",
        action_representation="ee_local_relative",
        flight_aware=True,
        force_aware=False,
        state_dim=21,
        physical_action_dim=8,
        paired_noise_protocol=paired.PROTOCOL,
        serve_seed=2000,
    )
    for key, value in expected.items():
        require(metadata.get(key) == value, f"Expected {key}={value!r}, got {metadata.get(key)!r}")


def smoothness(r: float) -> tuple[float, float]:
    """Return solver weights, not displacement fractions."""
    require(-1 <= r <= 1, "Invalid allocation")
    return 6.0 * math.exp(r), 0.1 * math.exp(-r)


def joint_margin(q: np.ndarray, limits: np.ndarray) -> float:
    """Smallest distance to a soft joint limit as a fraction of that joint's range."""
    lo, hi = limits.T
    return max(0.0, float(np.min(np.minimum(q - lo, hi - q) / (hi - lo))))


def choose_target(variant: str, phase: str, speed: float, margin: float) -> float:
    """W3 uses the policy's intended phase. W4 adds measured speed and joint reserve."""
    if variant in FIXED:
        return FIXED[variant]
    require(variant in RULES and phase in ("travel", "precision", "gripper"), "Unknown W rule or phase")
    target = -0.6 if phase == "travel" else 0.6
    if variant == "W4":
        # Penalize further base motion at speed. Relax this preference near a joint limit.
        fast = np.clip((speed - 0.10) / 0.35, 0.0, 1.0)
        near_limit = np.clip((0.20 - margin) / 0.17, 0.0, 1.0)
        target += 1.2 * (fast - near_limit)
    return float(np.clip(target, -1.0, 1.0))


def planned_phase(actions: np.ndarray, index: int, previous_grip: float | None) -> str:
    """Look ahead 300 ms in this prediction only, including the unused tail at a replan."""
    preview = actions[index : index + 7]
    grip = preview[:, 7]
    if previous_grip is not None:
        grip = np.append(previous_grip, grip)
    if grip.min() < 0 <= grip.max():
        return "gripper"
    travel = np.linalg.norm(np.diff(preview[:, :3], axis=0), axis=1).sum()
    return "travel" if travel >= 0.03 else "precision"


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def _pose(state: dict) -> np.ndarray:
    """Copy positions before env.step mutates simulator buffers."""
    values = (state["base_pos"], state["arm_joint_pos"])
    if hasattr(values[0], "detach"):
        import torch

        pose = _array(torch.cat(values))
    else:
        pose = np.concatenate(values)
    require(pose.shape == (7,) and np.isfinite(pose).all(), "Invalid base or arm measurements")
    return pose


class Trial(PairedTrial):
    """One admitted rollout. Never expose fruit pose, contacts or success flags to the allocator."""

    def __init__(self, variant: str, seed: int, obs: dict, env: Any, output: Path, *, controlled: bool = False):
        super().__init__(variant, seed, obs)
        require(variant in RULES and env.num_envs == 1, "W requires a single FA-Hexa environment")
        self.ik = env.control_pipeline.ik_controller
        require(self.ik is not None, "W requires online Pyroki IK")
        config = self.ik.config
        weights = config.cost_weights or {}
        require(
            weights.get(BASE) == 6.0
            and weights.get(ARM, 0.1) == 0.1
            and not any(config.fix_base_position)
            and all(config.fix_base_orientation),
            "Expected default FA-Hexa lemon IK settings",
        )
        self.limits = _array(env.robot.data.soft_joint_pos_limits[0, env.robot_io.arm_joint_ids, :])
        require(
            self.limits.shape == (4, 2)
            and np.isfinite(self.limits).all()
            and (self.limits[:, 0] < self.limits[:, 1]).all(),
            "Missing or invalid arm limits",
        )
        self.initial_joints = _pose(obs["policy"][0])[3:].tolist()
        self.previous: np.ndarray | None = None
        self.previous_grip: float | None = None
        self.actions: np.ndarray | None = None
        self.r = FIXED.get(variant, 0.0)
        self.increment = 0.0
        self.applied: list[tuple[float, float, float]] = []
        self.travel = np.zeros(2)
        self.prefix = np.zeros(2)
        self.trace_path = output / "ik_weights.csv"
        self.trace: list[dict] = []
        self.delivery = ControlledDelivery() if controlled else None

    def infer(self, client: Any, example: dict, step: int) -> dict:
        """Audit the extra arm observation without changing the policy's 21D input."""
        result = super().infer(client, example, step)
        if self.delivery is not None and step == 0:
            np.save(self.trace_path.parent / "initial_ee.npy", example["am_bench/ee_image"], allow_pickle=False)
        self.initial_state["arm_joint_pos"] = self.initial_joints
        actions = np.asarray(result["actions"], dtype=np.float32)
        require(actions.shape == (50, 8) and np.isfinite(actions).all(), "Expected finite 50 x 8 EE actions")
        require((np.linalg.norm(actions[:, 3:7], axis=1) > 1e-6).all(), "Invalid EE quaternion")
        self.actions = actions.copy()
        return result

    def step(self, env: Any, commands: Any, obs: dict, step: int) -> tuple:
        """Apply a scoped weight override for one physical step, including error/auto-reset paths."""
        require(self.actions is not None and step == len(self.applied), "Unexpected IK step")
        state = obs["policy"][0]
        pose = _pose(state)
        if self.previous is not None:
            delta = pose - self.previous
            self.travel += [np.linalg.norm(delta[:3]), np.linalg.norm(delta[3:])]
            if step <= 3 * HZ:
                self.prefix[:] = self.travel
        self.previous = pose
        if step % STRIDE == 0:
            index = (step // STRIDE) % CHUNK
            phase = planned_phase(self.actions, index, self.previous_grip)
            self.previous_grip = float(self.actions[index, 7])
            speed = float(np.linalg.norm(_array(state["base_lin_vel"])))
            require(math.isfinite(speed), "Invalid base speed")
            margin = joint_margin(pose[3:], self.limits)
            target = choose_target(self.variant, phase, speed, margin)
            # Low-pass at 20 Hz, then ramp at 120 Hz. Fixed controls start at their exact value.
            self.increment = float(np.clip(0.25 * (target - self.r), -0.15, 0.15)) / STRIDE
        self.r = max(-1.0, min(1.0, self.r + self.increment))
        base, joint = smoothness(self.r)
        original = self.ik.config
        failures = self.ik.failure_count
        delivery = self.delivery
        if delivery is not None:
            task = env.unwrapped
            require(not hasattr(task, "controlled_delivery_check"), "Unexpected nested delivery check")
            # The command after plan interpolation and actuator saturation. Do
            # not infer a release from an unused future target in the chunk.
            grip = commands[:, -1].clip(-1.0, 1.0)

            def check(diagnostics: dict) -> bool:
                diagnostics["gripper_command"] = grip
                row = {key: diagnostics[key][0].tolist() for key in SAMPLE_FIELDS}
                row.update(timestep=step + 1, time_s=(step + 1) / HZ)
                return delivery.update(row, row["gripper_command"])

            task.controlled_delivery_check = check
        try:
            if self.variant != "W0":
                weights = {**original.cost_weights, BASE: base, ARM: joint}
                self.ik.config = replace(original, cost_weights=weights)
            result = env.step(commands)
        finally:
            self.ik.config = original
            if delivery is not None:
                del task.controlled_delivery_check
        if delivery is not None:
            require(
                delivery.step == step + 1, "Missing pre-reset delivery sample. Check the Isaac environment install."
            )
        require(self.ik.failure_count == failures, "IK solver fell back to a stale target during W evaluation")
        if step % STRIDE == 0:
            self.trace.append(
                dict(
                    seed=self.seed,
                    variant=self.variant,
                    start_step=step,
                    phase=phase,
                    speed_m_s=speed,
                    joint_margin=margin,
                    gripper_cmd=self.previous_grip,
                    target_r=target,
                )
            )
        self.trace[-1].update(
            end_step=step + 1,
            r=self.r,
            base_weight=base,
            joint_weight=joint,
            base_path_m=float(self.travel[0]),
            arm_path_rad=float(self.travel[1]),
        )
        self.applied.append((self.r, base, joint))
        return result

    def summary(self) -> dict:
        if self.trace:
            header = not self.trace_path.exists()
            with self.trace_path.open("a", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(self.trace[0]))
                if header:
                    writer.writeheader()
                writer.writerows(self.trace)
        allocation = {"steps": len(self.applied)}
        if self.applied:
            r, base, joint = np.asarray(self.applied).T
            allocation.update(
                min_r=float(r.min()),
                max_r=float(r.max()),
                mean_r=float(r.mean()),
                first_3s_mean_r=float(r[: 3 * HZ].mean()),
                mean_base_weight=float(base.mean()),
                mean_joint_weight=float(joint.mean()),
                base_path_m=float(self.travel[0]),
                arm_path_rad=float(self.travel[1]),
                first_3s_base_path_m=float(self.prefix[0]),
                first_3s_arm_path_rad=float(self.prefix[1]),
            )
        return {**super().summary(), "allocation": allocation}
