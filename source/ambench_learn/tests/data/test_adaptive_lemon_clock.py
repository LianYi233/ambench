# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Feedback gates are tested with measured-state changes, without Isaac."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "source/ambench/ambench/policies/scripted"))
from adaptive_lemon_clock import AdaptiveGateConfig, AdaptiveLemonClock, GateTelemetry


def measurement(**updates: float) -> GateTelemetry:
    return replace(
        GateTelemetry(
            base_speed_m_s=0.01,
            base_angular_speed_deg_s=0.2,
            ee_position_error_m=0.002,
            ee_orientation_error_deg=0.1,
            left_contact_force_n=1.5,
            right_contact_force_n=1.5,
        ),
        **updates,
    )


def gate_clock(name: str = "close", contact: bool = False) -> AdaptiveLemonClock:
    return AdaptiveLemonClock(
        0.01,
        config=AdaptiveGateConfig(stable_dwell_s=0.03, max_gate_wait_s=0.2),
        gates=((0, name, contact),),
    )


def test_same_geometry_with_different_velocity_changes_release_time() -> None:
    settled, drifting = gate_clock(), gate_clock()
    settled_records, drifting_records = [], []
    for index in range(12):
        settled_records.append(settled.advance(measurement()))
        drifting_records.append(drifting.advance(measurement(base_speed_m_s=0.15 if index < 5 else 0.01)))
    settled_release = next(row for row in settled_records if row["gate_released"])
    drifting_release = next(row for row in drifting_records if row["gate_released"])
    assert settled_release["time_s"] == pytest.approx(0.03)
    assert drifting_release["time_s"] == pytest.approx(0.08)
    assert drifting.trajectory_step == settled.trajectory_step - 5
    assert drifting.summary()["blocked_steps_by_gate"]["close"] == 5
    assert all(row["held"] and row["virtual_after"] == 0 for row in drifting_records[:8])
    assert "wait_base_speed" in drifting_records[0]["reasons"]
    json.dumps(drifting_records, allow_nan=False)


def test_dwell_measures_observed_intervals_and_resets_after_motion() -> None:
    clock = gate_clock()
    assert clock.advance(measurement())["stable_elapsed_s"] == 0.0
    assert clock.advance(measurement())["stable_elapsed_s"] == pytest.approx(0.01)
    disturbed = clock.advance(measurement(base_speed_m_s=0.2))
    assert disturbed["stable_elapsed_s"] == 0.0
    assert not disturbed["stable"]
    for expected in (0.0, 0.01, 0.02):
        row = clock.advance(measurement())
        assert row["stable_elapsed_s"] == pytest.approx(expected)
        assert row["held"]
    released = clock.advance(measurement())
    assert released["gate_released"]
    assert released["stable_elapsed_s"] == pytest.approx(0.03)


def test_hysteresis_does_not_latch_until_entry_threshold_is_met() -> None:
    clock = gate_clock()
    above_entry = measurement(base_speed_m_s=0.09)
    assert not clock.advance(above_entry)["stable"]
    assert clock.advance(measurement(base_speed_m_s=0.079))["stable"]
    for _ in range(2):
        assert clock.advance(above_entry)["stable"]
    released = clock.advance(above_entry)
    assert released["gate_released"]
    assert released["base_speed_m_s"] <= (
        released["gate_thresholds"]["base_speed_m_s"] * released["gate_thresholds"]["hysteresis_ratio"]
    )


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("base_speed_m_s", 0.2, "wait_base_speed"),
        ("base_angular_speed_deg_s", 10.0, "wait_base_angular_speed"),
        ("ee_position_error_m", 0.05, "wait_ee_position"),
        ("ee_orientation_error_deg", 8.0, "wait_ee_orientation"),
    ],
)
def test_stability_gate_requires_each_measured_criterion(field: str, value: float, reason: str) -> None:
    clock = gate_clock()
    for _ in range(10):
        row = clock.advance(measurement(**{field: value}))
        assert row["held"] and not row["gate_released"]
        assert reason in row["reasons"]
    assert clock.trajectory_step == 0


@pytest.mark.parametrize("gate_name", ["pull", "release"])
def test_contact_gate_never_proceeds_with_only_one_finger_contact(gate_name: str) -> None:
    clock = gate_clock(gate_name, contact=True)
    for _ in range(10):
        row = clock.advance(measurement(right_contact_force_n=0.0))
        assert row["held"] and "wait_contacts" in row["reasons"]
    for _ in range(3):
        assert clock.advance(measurement())["held"]
    row = clock.advance(measurement())
    assert row["gate_released"] and row["stable"]
    assert row["requires_bilateral_contact"]
    assert min(row["left_contact_force_n"], row["right_contact_force_n"]) >= 0.3


def test_contact_threshold_stays_strict_during_motion_hysteresis() -> None:
    clock = gate_clock("pull", contact=True)
    clock.advance(measurement())
    clock.advance(measurement())
    row = clock.advance(measurement(left_contact_force_n=0.29))
    assert not row["stable"]
    assert row["stable_elapsed_s"] == 0.0
    assert row["virtual_after"] == 0


def test_timeout_is_terminal_failure_not_forced_progression() -> None:
    clock = gate_clock("pull", contact=True)
    for _ in range(21):
        row = clock.advance(measurement(right_contact_force_n=0.0))
    assert row["failed"] and row["held"]
    assert row["gate_elapsed_s"] == pytest.approx(0.2)
    assert row["failure_reason"] == "pull_gate_timeout"
    assert "gate_timeout" in row["reasons"]
    for _ in range(10):
        row = clock.advance(measurement())
        assert row["failed"] and row["held"] and not row["gate_released"]
        assert row["virtual_after"] == 0
    clock.reset()
    assert clock.trajectory_step == clock.policy_calls == 0
    assert not clock.failed and clock.failure_reason is None
    assert clock.summary()["held_steps_by_gate"]["pull"] == 0
    for _ in range(4):
        row = clock.advance(measurement())
    assert row["gate_released"]


def test_default_gates_hold_before_close_pull_and_release() -> None:
    clock = AdaptiveLemonClock(1 / 120)
    releases = []
    rows = []
    while clock.trajectory_step <= 1660 and clock.policy_calls < 2000:
        row = clock.advance(measurement())
        rows.append(row)
        if row["gate_released"]:
            releases.append((row["gate_name"], row["virtual_before"]))
    assert releases == [("approach", 550), ("close", 600), ("pull", 650), ("release", 1570)]
    assert all(value == 15 for value in clock.summary()["held_steps_by_gate"].values())
    assert not clock.failed
    assert clock.trajectory_step == 1661
    assert clock.policy_calls == 1661 + 60
    assert clock.summary()["policy_calls"] == len(rows)
    assert "executed_steps" not in clock.summary()
    assert all(row["virtual_after"] - row["virtual_before"] in (0, 1) for row in rows)
    assert all(row["stable_elapsed_s"] >= 0.12 for row in rows if row["gate_released"])
    assert all(row["requires_bilateral_contact"] for row in rows if row["gate_name"] in ("pull", "release"))
    json.dumps(clock.config_dict(), allow_nan=False)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -0.1, True])
def test_invalid_measurements_are_not_treated_as_stable(bad_value: float) -> None:
    with pytest.raises(ValueError, match="finite nonnegative"):
        measurement(base_speed_m_s=bad_value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"stable_dwell_s": 0.0},
        {"base_speed_m_s": float("nan")},
        {"hysteresis_ratio": 0.5},
        {"stable_dwell_s": 3.0, "max_gate_wait_s": 2.0},
    ],
)
def test_invalid_gate_configuration_is_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        AdaptiveGateConfig(**kwargs)


def test_gate_order_and_clock_rate_are_validated() -> None:
    with pytest.raises(ValueError):
        AdaptiveLemonClock(0.0)
    with pytest.raises(ValueError):
        AdaptiveLemonClock(0.01, gates=((1, "close", False), (0, "pull", True)))
    with pytest.raises(ValueError):
        AdaptiveLemonClock(0.01, gates=((0, "close", False), (1, "close", False)))
