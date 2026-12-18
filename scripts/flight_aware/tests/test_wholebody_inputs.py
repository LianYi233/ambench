# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the whole-body training, serving and action interfaces."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parents[1] / "source" / "ambench"))

from ambench.flight_state import FLIGHT_STATE_DIMS, FLIGHT_STATE_FRAME
from inputs import WholeBodyInputs, variant_state_dim
from run import dataset_path


def sample() -> dict:
    # 90 degree positive yaw. World +Y is body +X.
    return {
        "am_bench/base_pos": np.array([1, 2, 3]),
        "am_bench/base_quat": np.array([-1, 0, 0, -1]),
        "am_bench/arm_joint_pos": np.array([1, 2, 3, 4]),
        "am_bench/gripper_width": np.array([0.04]),
        "am_bench/base_lin_vel": np.array([5, 6, 7]),
        "am_bench/base_ang_vel": np.array([8, 9, 10]),
        "am_bench/ee_pos": np.array([1, 2.5, 3]),
        "am_bench/ee_quat": np.array([1, 0, 0, 1]),
        "am_bench/ee_image": np.zeros((12, 12, 3), dtype=np.uint8),
        "actions": np.tile([1, 2, 3.1, 1, 0, 0, 0, 1.1, 2, 3, 4, -1], (50, 1)).astype(np.float32),
    }


def anchor(data: dict) -> dict:
    names = ("base_pos", "base_quat", "arm_joint_pos", "gripper_width")
    return {"state": np.concatenate([data["am_bench/" + name] for name in names])}


def test_state_order_sign_and_rotation() -> None:
    example = sample()
    transform = WholeBodyInputs(anchor)
    state = transform(example)["state"]
    assert state.shape == (variant_state_dim("wholebody"),) == (25,)
    assert state.dtype == np.float32
    s = np.sqrt(0.5)
    np.testing.assert_allclose(state[:12], [1, 2, 3, s, 0, 0, s, 1, 2, 3, 4, 0.04])
    np.testing.assert_allclose(state[12:], [5, 6, 7, 8, 9, 10, 0.5, 0, 0, 1, 0, 0, 0], atol=1e-6)
    np.testing.assert_array_equal(transform({**example, "am_bench/gripper_width": 0.04})["state"], state)
    del example["actions"]
    for name in ("am_bench/base_quat", "am_bench/ee_quat"):
        example[name] *= -1
        np.testing.assert_allclose(transform(example)["state"], state)
    example["am_bench/ee_quat"] = [1, 0, 0, 0]
    np.testing.assert_allclose(transform(example)["state"][-4:], [s, 0, 0, -s])


@pytest.mark.parametrize(
    "field, invalid",
    [
        ("am_bench/ee_quat", [0] * 4),
        ("am_bench/base_quat", [0] * 4),
        ("am_bench/arm_joint_pos", [np.nan] * 4),
        ("am_bench/gripper_width", [np.inf]),
        ("actions", np.zeros((50, 8))),
        ("actions", np.zeros((50, 12))),
    ],
)
def test_invalid_measurements_and_labels_are_rejected(field: str, invalid: object) -> None:
    with pytest.raises(ValueError):
        WholeBodyInputs(anchor)({**sample(), field: invalid})


def test_dataset_rejects_wrong_action_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path))
    cfg = SimpleNamespace(
        data=SimpleNamespace(repo_id="joint", force_aware=False, flight_aware=True),
        policy_metadata={"input_variant": "wholebody", "physical_action_dim": 12},
    )
    path = tmp_path / "joint"
    (path / "meta").mkdir(parents=True)
    export = {
        "action_semantics": "base_joint_absolute",
        "flight_state_frame": FLIGHT_STATE_FRAME,
        "flight_state_fields": list(FLIGHT_STATE_DIMS),
    }
    features = {name.removeprefix("am_bench/"): {"shape": list(value.shape)} for name, value in sample().items()}
    info = {
        "fps": 20,
        "total_episodes": 1,
        "total_frames": 50,
        "features": features,
        "ambench": {"openpi_export": export},
    }

    def write_info() -> None:
        (path / "meta/info.json").write_text(json.dumps(info))

    features["actions"]["shape"] = [12]
    write_info()
    assert dataset_path(cfg) == path
    features["actions"]["shape"] = [8]
    write_info()
    with pytest.raises(ValueError, match="actions"):
        dataset_path(cfg)
    features["actions"]["shape"] = [12]
    export["action_semantics"] = "ee_absolute"
    write_info()
    with pytest.raises(ValueError, match="absolute base"):
        dataset_path(cfg)


def test_real_openpi_base_joint_relative_roundtrip() -> None:
    """Run on the training host with OpenPI installed. No checkpoint needed."""
    policy = pytest.importorskip("openpi.policies.am_bench_policy")
    model = pytest.importorskip("openpi.models.model")
    cache = policy.BaseJointRelativeCache()
    params = {"action_representation": "base_joint_relative", "base_joint_relative_cache": cache}
    transform = WholeBodyInputs(policy.AmBenchInputs(model_type=model.ModelType.PI05, **params))
    example = sample()
    encoded = transform(example)
    np.testing.assert_allclose(encoded["actions"][0, :3], [0, 0, 0.1], atol=1e-6)
    np.testing.assert_allclose(encoded["actions"][0, 7:], [0.1, 0, 0, 0, -1], atol=1e-6)
    live = transform({k: v for k, v in example.items() if k != "actions"})
    np.testing.assert_array_equal(live["state"], encoded["state"])
    padded = np.pad(encoded["actions"], ((0, 0), (0, 20)))
    decoded = policy.AmBenchOutputs(**params)({"actions": padded})["actions"]
    np.testing.assert_allclose(decoded, example["actions"], atol=1e-6)
