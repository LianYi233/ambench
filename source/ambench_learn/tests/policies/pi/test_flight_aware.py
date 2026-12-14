# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from ambench.flight_state import (
    FLIGHT_STATE_DIMS,
    assemble_flight_state,
    validate_flight_field,
)

INPUTS_PATH = Path(__file__).resolve().parents[5] / "scripts" / "flight_aware" / "inputs.py"
SPEC = importlib.util.spec_from_file_location("flight_inputs_under_test", INPUTS_PATH)
flight_inputs = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = flight_inputs
SPEC.loader.exec_module(flight_inputs)


def measured_example() -> dict:
    return {
        "am_bench/ee_pos": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        "am_bench/ee_quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "am_bench/gripper_width": np.array([0.04], dtype=np.float32),
        "am_bench/ee_image": np.zeros((4, 5, 3), dtype=np.uint8),
        "am_bench/gripper_contact_force_n": np.array([0.2, 0.7], dtype=np.float32),
        "am_bench/base_pos": np.array([2.0, 3.0, 4.0], dtype=np.float32),
        "am_bench/base_quat": np.array([-2.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "am_bench/base_lin_vel": np.array([0.1, 0.2, 0.3], dtype=np.float32),
        "am_bench/base_ang_vel": np.array([0.4, 0.5, 0.6], dtype=np.float32),
        "actions": np.ones((50, 8), dtype=np.float32),
        "prompt": "pick the lemon",
    }


class BaseTransformProbe:
    """A stateful probe that detects replacement or repeated base transforms."""

    def __init__(self) -> None:
        self.calls = 0
        self.anchor = None

    def __call__(self, data: dict) -> dict:
        self.calls += 1
        self.anchor = data["am_bench/ee_pos"].copy()
        result = {"state": np.array([0, 0, 0, 1, 0, 0, 0, data["am_bench/gripper_width"][0]], dtype=np.float32)}
        if "actions" in data:
            result["actions"] = data["actions"]
        return result


@pytest.mark.parametrize("variant, expected", [("ee", 8), ("force", 10), ("ee-flight", 21), ("force-flight", 23)])
def test_input_variants_preserve_original_state_actions_and_cache(variant: str, expected: int) -> None:
    example = measured_example()
    probe = BaseTransformProbe()
    force, flight = flight_inputs.VARIANTS[variant]
    transform = flight_inputs.FlightAwareInputs(probe, force_aware=force, flight_aware=flight)
    result = transform(example)
    assert result["state"].shape == (expected,)
    assert flight_inputs.variant_state_dim(variant) == expected
    assert result["actions"] is example["actions"]
    assert probe.calls == 1
    np.testing.assert_array_equal(probe.anchor, example["am_bench/ee_pos"])
    np.testing.assert_array_equal(result["state"][:7], [0, 0, 0, 1, 0, 0, 0])
    if force:
        np.testing.assert_array_equal(result["state"][8:10], example["am_bench/gripper_contact_force_n"])
    if flight:
        np.testing.assert_array_equal(
            result["state"][-13:], [2, 3, 4, 1, 0, 0, 0, *np.arange(1, 7, dtype=np.float32) / 10]
        )
    live = transform({key: value for key, value in example.items() if key != "actions"})
    assert "actions" not in live
    np.testing.assert_array_equal(live["state"], result["state"])
    np.testing.assert_array_equal(example["am_bench/base_quat"], [-2, 0, 0, 0])


@pytest.mark.parametrize("quaternion", [[-2, 0, 0, 0], [0, -2, 0, 0], [0, 0, -2, 0], [0, 0, 0, -2]])
def test_quaternion_double_cover_and_half_turns_have_identical_model_state(quaternion: list) -> None:
    example = {name: value for name, value in zip(FLIGHT_STATE_DIMS, ([2, 3, 4], quaternion, [0, 0, 0], [0, 0, 0]))}
    opposite = {**example, "base_quat": -np.asarray(quaternion)}
    np.testing.assert_array_equal(assemble_flight_state(example), assemble_flight_state(opposite))
    np.testing.assert_array_equal(validate_flight_field("base_quat", quaternion), quaternion)
    assert np.linalg.norm(assemble_flight_state(example)[3:7]) == 1


@pytest.mark.parametrize(
    "field, invalid",
    [
        ("base_pos", [0, 0]),
        ("base_quat", [0, 0, 0, 0]),
        ("base_lin_vel", [0, np.nan, 0]),
        ("base_ang_vel", [0, 0, np.inf]),
    ],
)
def test_invalid_flight_measurements_fail_before_touching_ee_cache(field: str, invalid: list) -> None:
    example = measured_example()
    example["am_bench/" + field] = invalid
    probe = BaseTransformProbe()
    with pytest.raises(ValueError, match=field):
        flight_inputs.FlightAwareInputs(probe)(example)
    assert probe.calls == 0


def test_missing_flight_measurements_are_not_zero_filled() -> None:
    example = measured_example()
    del example["am_bench/base_lin_vel"]
    probe = BaseTransformProbe()
    with pytest.raises(KeyError, match="base_lin_vel"):
        flight_inputs.FlightAwareInputs(probe)(example)
    assert probe.calls == 0
    # The matched original-input control is allowed to ignore extra telemetry.
    assert flight_inputs.FlightAwareInputs(probe, flight_aware=False)(example)["state"].shape == (8,)


@pytest.mark.parametrize("force", [[-1, 0], [0, np.nan], [1]])
def test_invalid_force_is_rejected_when_force_input_is_enabled(force: list) -> None:
    example = measured_example()
    example["am_bench/gripper_contact_force_n"] = force
    with pytest.raises(ValueError, match="contact forces"):
        flight_inputs.FlightAwareInputs(BaseTransformProbe(), force_aware=True)(example)


def test_real_openpi_ee_action_roundtrip_with_added_flight_state() -> None:
    """Runs only in the learning environment; no pretrained model is needed."""
    policy = pytest.importorskip("openpi.policies.am_bench_policy")
    model = pytest.importorskip("openpi.models.model")
    cache = policy.EELocalRelativeCache()
    base = policy.AmBenchInputs(
        model_type=model.ModelType.PI05,
        action_representation="ee_local_relative",
        ee_local_relative_cache=cache,
    )
    output = policy.AmBenchOutputs(action_representation="ee_local_relative", ee_local_relative_cache=cache)
    example = measured_example()
    example["actions"] = np.tile([1.1, 2.2, 3.3, 1.0, 0.0, 0.0, 0.0, 0.02], (50, 1)).astype(np.float32)
    original = base(example)
    enriched = flight_inputs.FlightAwareInputs(base)(example)
    np.testing.assert_array_equal(enriched["actions"], original["actions"])
    np.testing.assert_allclose(output({"actions": enriched["actions"]})["actions"], example["actions"], atol=1e-6)
