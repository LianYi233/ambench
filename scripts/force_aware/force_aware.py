"""Force-aware extension for the pinned AM-Bench OpenPI submodule.

Keep the original 8D physical action interface and OpenPI's internal 32D
padding. Add two measured, lemon-filtered finger force magnitudes (N) to
the state before normalization and Pi0.5 discrete-state tokenization.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
from openpi import transforms
from openpi.shared import normalize
from openpi.training import config

BASE_CONFIG = "pi05_am_bench_lemon_compliant"
CONFIG_NAME = "pi05_am_bench_lemon_compliant_force_aware"
DATASET_ID = "am_bench/lemon_compliant80"
FORCE_FIELD = "gripper_contact_force_n"
FORCE_KEY = "am_bench/" + FORCE_FIELD
RUN_NAME = "compliant-force-aware-fullft-10000-seed0"


@dataclasses.dataclass(frozen=True)
class ForceAwareInputs:
    """Wrap the original transform without changing action coordinates/cache."""

    base_inputs: object

    def __call__(self, data: dict) -> dict:
        if FORCE_KEY not in data:
            raise KeyError(f"Missing {FORCE_KEY}; do not substitute zero for a missing sensor.")
        force = np.asarray(data[FORCE_KEY], dtype=np.float32)
        if force.shape != (2,) or not np.isfinite(force).all() or (force < 0).any():
            raise ValueError(f"Expected finite nonnegative [left, right] forces in N, got {force}")
        result = self.base_inputs(data)
        state = np.asarray(result["state"], dtype=np.float32)
        if state.shape != (8,):
            raise ValueError(f"Expected 8D EE-local state, got {state.shape}")
        result["state"] = np.concatenate((state, force))
        return result


@dataclasses.dataclass(frozen=True)
class ForceAwareDataConfig(config.LeRobotAmBenchDataConfig):
    """Preserve upstream transforms and add the exported force field."""

    def create(self, assets_dirs, model_config):
        if self.action_representation != "ee_local_relative" or self.include_base_image:
            raise ValueError("This experiment requires EE-only, ee_local_relative data.")
        if not model_config.pi05 or not model_config.discrete_state_input:
            raise ValueError("This extension requires Pi0.5 discrete state input.")
        base = super().create(assets_dirs, model_config)
        repack = base.repack_transforms.inputs
        inputs = base.data_transforms.inputs
        if len(repack) != 1 or not isinstance(repack[0], transforms.RepackTransform) or len(inputs) != 1:
            raise RuntimeError("Unexpected upstream AM-Bench transform layout; inspect the submodule version.")
        new_repack = dataclasses.replace(
            repack[0], structure={**repack[0].structure, FORCE_KEY: FORCE_FIELD}
        )
        return dataclasses.replace(
            base,
            repack_transforms=dataclasses.replace(base.repack_transforms, inputs=[new_repack]),
            data_transforms=dataclasses.replace(base.data_transforms, inputs=[ForceAwareInputs(inputs[0])]),
        )


def make_config(*, exp_name: str = RUN_NAME):
    """Inherit the actual local compliant baseline, including its LR/optimizer.

    Fail rather than silently create different hyperparameters if that
    previously installed baseline config is absent.
    """
    try:
        base = config.get_config(BASE_CONFIG)
    except ValueError as exc:
        raise RuntimeError(
            f"Local OpenPI config {BASE_CONFIG} is missing. "
            "Use the existing A100 checkout that trained the compliant baseline."
        ) from exc
    if not isinstance(base.data, config.LeRobotAmBenchDataConfig):
        raise TypeError("Expected the original AM-Bench data factory.")
    if base.data.repo_id != DATASET_ID or base.data.include_base_image or base.data.action_representation != "ee_local_relative":
        raise ValueError("Baseline dataset or action/camera settings do not match.")
    if not base.model.pi05 or not base.model.discrete_state_input or base.model.action_horizon != 50 or base.model.action_dim < 10:
        raise ValueError("Expected Pi0.5, H50 and internal padded state/action dimension >= 10.")
    if base.batch_size != 8 or base.seed != 0 or base.pytorch_training_precision != "bfloat16":
        raise ValueError("Expected baseline global batch 8, seed 0, BF16.")
    if not base.pytorch_weight_path or not (Path(base.pytorch_weight_path) / "model.safetensors").is_file():
        raise FileNotFoundError("Original pretrained Pi0.5 PyTorch weights are missing.")
    expected_weights = Path("/data/models/openpi/pi05_base_pytorch")
    if Path(base.pytorch_weight_path).resolve() != expected_weights.resolve():
        raise ValueError("Use the original Pi0.5 base, not a fine-tuned checkpoint.")
    fields = {f.name: getattr(base.data, f.name) for f in dataclasses.fields(base.data) if f.init}
    fields["assets"] = dataclasses.replace(base.data.assets, assets_dir=None, asset_id=DATASET_ID)
    data = ForceAwareDataConfig(**fields)
    metadata = dict(base.policy_metadata or {})
    metadata.update(force_aware=True, state_dim=10, force_fields=["left_N", "right_N"])
    cfg = dataclasses.replace(
        base, name=CONFIG_NAME, exp_name=exp_name, model=dataclasses.replace(base.model),
        data=data, policy_metadata=metadata, num_train_steps=10000,
        save_interval=10000, overwrite=False, resume=False,
    )
    config._CONFIGS_DICT[CONFIG_NAME] = cfg
    return cfg


def validate_stats(directory: Path):
    stats = normalize.load(directory)
    for key, dim in (("state", 10), ("actions", 8)):
        entry = stats[key]
        for field in ("mean", "std", "q01", "q99"):
            value = np.asarray(getattr(entry, field))
            if value.shape != (dim,) or not np.isfinite(value).all():
                raise ValueError(f"{key}.{field} needs finite shape ({dim},), got {value.shape}")
    state = stats["state"]
    if not np.all(np.asarray(state.q99)[-2:] > np.asarray(state.q01)[-2:]):
        raise ValueError("Force quantile range is degenerate; inspect the dataset and sensor.")
    return stats
