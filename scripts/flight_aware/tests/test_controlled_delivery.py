# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise v3 with the same scalar diagnostics as the simulator and offline audit."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from controlled_delivery import PROTOCOL, ControlledDelivery

OVER = (0.0, 0.0, 0.29)
IN = (0.0, 0.0, 0.07)
FAR = (0.34, 0.0, 0.35)
GRIP = [2.0, 2.0]
FREE = [0.0, 0.0]


def sample(
    metric,
    *,
    command=-1.0,
    width=0.044,
    center=OVER,
    forces=GRIP,
    pickup=True,
    confirmed=False,
    **override,
):
    step = metric.step + 1
    row = {
        "timestep": step,
        "time_s": step / 120,
        "pose_valid": True,
        "pickup_verified": pickup,
        "gripper_contact_force_n": forces,
        "gripper_width_m": width,
        "lemon_center_container": list(center),
        "container_goal_min_m": [-0.195, -0.145, 0.0],
        "container_goal_max_m": [0.195, 0.145, 0.17],
        "lemon_in_bin": center == IN,
        "lemon_released": max(forces) <= 0.05,
        "delivery_confirmed": confirmed,
    }
    row.update(override)
    return metric.update(row, command)


def carry(metric, *, end=OVER):
    for _ in range(15):
        assert not sample(metric, center=FAR)
    for _ in range(10):
        assert not sample(metric, center=end)


def settle(metric, *, expected=False, width=0.050, command=0.2):
    for index in range(37):
        actual = sample(
            metric,
            center=IN,
            forces=FREE,
            command=command,
            width=width,
            confirmed=index == 36,
        )
        assert actual is (expected and index == 36)


def test_partial_open_and_delayed_measured_response():
    metric = ControlledDelivery()
    carry(metric)
    assert not sample(metric, forces=FREE, command=-0.3)
    for _ in range(5):
        assert not sample(metric, forces=FREE, command=-0.3)
    settle(metric, expected=True, width=0.047, command=-0.3)
    summary = metric.summary()
    assert summary["status"] == "controlled_delivery"
    assert summary["controlled"] and summary["first_hold_s"] == 25 / 120
    assert summary["first_v2_s"] == summary["confirmed_s"] == 68 / 120
    assert summary["release_s"] == 26 / 120
    assert summary["last_release"]["command_rise"] == pytest.approx(0.7)
    assert summary["last_release"]["opening_confirmed"]
    json.dumps([PROTOCOL, summary], allow_nan=False)
    with pytest.raises(ValueError):
        sample(metric)


@pytest.mark.parametrize("last,first", [(FAR, OVER), (OVER, FAR), (OVER, (0, 0, 0.5)), (OVER, (0, 0, -0.1))])
def test_off_target_or_high_slip_cannot_be_repaired_by_later_entry(last, first):
    metric = ControlledDelivery()
    carry(metric, end=last)
    sample(metric, center=first, forces=FREE, command=0.7, width=0.051)
    settle(metric)
    summary = metric.summary()
    assert not summary["controlled"] and summary["status"] == "accidental_in_bin"
    assert summary["reason"] == "separated_outside_release_zone"
    assert summary["first_v2_s"] is not None and not summary["last_release"]["in_zone"]


def test_post_drop_opening_is_not_evidence_of_intent():
    metric = ControlledDelivery()
    carry(metric)
    sample(metric, forces=FREE)
    settle(metric, width=0.082, command=1.0)
    assert metric.summary()["reason"] == "no_prior_opening_command"


def test_cannot_open_command_without_measurement():
    metric = ControlledDelivery()
    carry(metric)
    for _ in range(7):
        sample(metric, forces=FREE, command=0.5)
    settle(metric)
    assert metric.summary()["reason"] == "no_measured_opening"


def test_sensor_glitch_does_not_block_real_delivery():
    metric = ControlledDelivery()
    carry(metric)
    sample(metric, center=FAR, forces=FREE)
    sample(metric)
    sample(metric, forces=[0, 2], command=-0.2)
    sample(metric, forces=FREE, command=0.1, width=0.048)
    settle(metric, expected=True)
    assert metric.summary()["attempts"] == metric.summary()["release_count"] == 1


def test_no_verified_pickup_or_sustained_bilateral_contact():
    metric = ControlledDelivery()
    for _ in range(30):
        sample(metric, forces=FREE, center=IN, pickup=False)
    assert metric.summary()["status"] == "no_pickup"
    for _ in range(24):
        sample(metric)
    settle(metric)
    assert metric.summary()["status"] == "no_sustained_hold"


def test_stale_hold_and_one_finger_cannot_score():
    metric = ControlledDelivery()
    carry(metric)
    for _ in range(7):
        sample(metric, forces=[1, 0])
    sample(metric)
    settle(metric)
    assert metric.summary()["first_rejection"]["reason"] == "lost_bilateral_contact"
    assert not metric.summary()["controlled"]


def test_intermittent_finger_contact_cannot_reuse_stale_command():
    metric = ControlledDelivery()
    carry(metric)
    for _ in range(2):
        for _ in range(4):
            sample(metric, forces=[1.0, 0.0])
        sample(metric)
    settle(metric)
    assert metric.summary()["reason"] == "lost_bilateral_contact"


def test_final_finger_contact_must_still_be_in_zone():
    metric = ControlledDelivery()
    carry(metric)
    sample(metric, center=FAR, forces=[1, 0], command=0.5)
    settle(metric)
    assert metric.summary()["reason"] == "separated_outside_release_zone"


def test_invalid_pose_breaks_chain():
    metric = ControlledDelivery()
    carry(metric)
    sample(metric, pose_valid=False)
    settle(metric)
    assert metric.summary()["reason"] == "invalid_fruit_pose"


def test_recovery_needs_fresh_outside_hold():
    metric = ControlledDelivery()
    carry(metric)
    sample(metric, center=FAR, forces=FREE)
    sample(metric, center=FAR, forces=FREE)
    for _ in range(30):
        sample(metric, center=IN)
    settle(metric)
    assert metric.summary()["status"] == "accidental_in_bin"
    carry(metric)
    sample(metric, forces=FREE, command=0.3)
    settle(metric, expected=True)
    summary = metric.summary()
    assert summary["attempts"] == 2 and summary["release_count"] == 2
    assert summary["first_rejection"]["status"] == "early_slip"
    assert summary["first_v2_s"] < summary["confirmed_s"]


def test_confirmation_requires_consecutive_samples_and_own_v2_flag():
    metric = ControlledDelivery()
    carry(metric)
    for _ in range(36):
        assert not sample(metric, forces=FREE, center=IN, command=0.6, width=0.065, confirmed=True)
    assert not sample(metric, forces=FREE, center=OVER)
    for _ in range(37):
        assert not sample(metric, forces=FREE, center=IN)
    assert sample(metric, forces=FREE, center=IN, confirmed=True)


@pytest.mark.parametrize("event", ["expired", "recontact"])
def test_invalidate_release_before_unrelated_later_delivery(event):
    metric = ControlledDelivery()
    carry(metric)
    for _ in range(3):
        sample(metric, forces=FREE, command=0.3, width=0.050)
    if event == "expired":
        for _ in range(120):
            sample(metric, forces=FREE)
    else:
        sample(metric, forces=GRIP)
    settle(metric)
    assert metric.summary()["status"] == "delivery_unconfirmed"


@pytest.mark.parametrize(
    "override",
    [
        {"timestep": 2},
        {"time_s": 2.0},
        {"command": True},
        {"command": float("nan")},
        {"gripper_width_m": float("inf")},
        {"gripper_contact_force_n": [1, float("nan")]},
        {"lemon_released": True},
        {"lemon_center_container": [0, 0]},
        {"container_goal_max_m": [0, 0, -1]},
        {"pose_valid": 0},
    ],
)
def test_malformed_samples_not_scored(override):
    metric = ControlledDelivery()
    with pytest.raises(ValueError):
        sample(metric, **override)
