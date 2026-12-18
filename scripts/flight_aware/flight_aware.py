# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Pi0.5 EE and whole-body variants using the original padded network and discrete state tokens."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import numpy as np
from ambench.flight_state import (
    FLIGHT_STATE_DIMS,
    FLIGHT_STATE_FRAME,
    WHOLEBODY_ACTION_FIELDS,
    WHOLEBODY_STATE_FIELDS,
)
from inputs import (
    FORCE_FIELD,
    FORCE_KEY,
    VARIANTS,
    WHOLEBODY_ACTION_DIM,
    FlightAwareInputs,
    WholeBodyInputs,
    variant_state_dim,
)
from openpi import transforms
from openpi.shared import normalize
from openpi.training import config

LOCAL_BASE_CONFIG = "pi05_am_bench_lemon_compliant"
PUBLIC_BASE_CONFIG = "pi05_am_bench_multitask_openpi_original_20hz_h50_ee_local_relative"
DATASET_ID = "am_bench/lemon_flight80"


def make_config(
    *,
    variant: str = "ee-flight",
    dataset_id: str | None = None,
    base_config: str | None = None,
    exp_name: str | None = None,
    weights: str | None = None,
    assets_base_dir: str | None = None,
    checkpoint_base_dir: str | None = None,
    steps: int = 10000,
    batch_size: int = 8,
    seed: int = 0,
    resume: bool = False,
) -> config.TrainConfig:
    """Inherit an installed baseline, or use the pinned public EE template.

    The fallback keeps this extension usable on a clean repository checkout.
    Both members of a comparison must use the same parent config, dataset,
    initial weights, training seed and training budget.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown input variant: {variant}")
    if dataset_id is None:
        dataset_id = "am_bench/lemon_wholebody116" if variant == "wholebody" else DATASET_ID
    if steps <= 0 or batch_size <= 0:
        raise ValueError("Training steps and batch size must be positive.")
    if not dataset_id or Path(dataset_id).is_absolute() or ".." in Path(dataset_id).parts:
        raise ValueError("dataset_id must be a relative LeRobot repository identifier.")
    if base_config is None:
        try:
            base = config.get_config(LOCAL_BASE_CONFIG)
        except ValueError:
            base = config.get_config(PUBLIC_BASE_CONFIG)
            logging.info("Local compliant config absent; using public parent config %s.", PUBLIC_BASE_CONFIG)
    else:
        base = config.get_config(base_config)
    if not isinstance(base.data, config.LeRobotAmBenchDataConfig):
        raise TypeError("The parent configuration must use LeRobotAmBenchDataConfig.")
    if base.data.include_base_image or base.data.action_representation != "ee_local_relative":
        raise ValueError("Use the wrist-image-only, EE-local-relative baseline as the parent configuration.")
    state_dim = variant_state_dim(variant)
    if (
        not base.model.pi05
        or not base.model.discrete_state_input
        or base.model.action_horizon != 50
        or base.model.action_dim < state_dim
    ):
        raise ValueError("Expected discrete-state Pi0.5, action horizon 50 and sufficient internal state padding.")

    wholebody = variant == "wholebody"
    if wholebody and base.model.action_dim != 32:
        raise ValueError("Whole-body fine-tuning expects the original 32D Pi0.5 network.")
    representation = "base_joint_relative" if wholebody else "ee_local_relative"
    force_aware, flight_aware = VARIANTS[variant]
    # Only inherit the public base data-factory fields, not another wrapper's
    # additional sensor flags. Each variant gets its own normalization assets.
    fields = {
        field.name: getattr(base.data, field.name) for field in dataclasses.fields(config.LeRobotAmBenchDataConfig)
    }
    fields.update(
        repo_id=dataset_id,
        action_representation=representation,
        assets=config.AssetsConfig(assets_dir=None, asset_id=dataset_id),
        force_aware=force_aware,
        flight_aware=flight_aware,
    )
    metadata = dict(base.policy_metadata or {})
    for key in ("force_fields", "flight_state_fields", "flight_state_frame"):
        metadata.pop(key, None)
    metadata.update(
        action_representation=representation,
        baseline_parent_config=base.name,
        dataset_id=dataset_id,
        input_variant=variant,
        force_aware=force_aware,
        flight_aware=flight_aware,
        state_dim=state_dim,
        physical_action_dim=WHOLEBODY_ACTION_DIM if wholebody else 8,
    )
    if force_aware:
        metadata["force_fields"] = ["left_N", "right_N"]
    if flight_aware:
        metadata.update(flight_state_fields=list(FLIGHT_STATE_DIMS), flight_state_frame=FLIGHT_STATE_FRAME)
    if wholebody:
        metadata.update(
            state_fields=list(WHOLEBODY_STATE_FIELDS),
            physical_action_fields=list(WHOLEBODY_ACTION_FIELDS),
        )
    overrides = {}
    if assets_base_dir is not None:
        overrides["assets_base_dir"] = assets_base_dir
    if checkpoint_base_dir is not None:
        overrides["checkpoint_base_dir"] = checkpoint_base_dir
    if weights is not None:
        overrides["pytorch_weight_path"] = weights
    cfg = dataclasses.replace(
        base,
        name="pi05_am_bench_lemon_" + variant.replace("-", "_"),
        exp_name=exp_name or f"{variant}-fullft-{steps}-seed{seed}",
        model=dataclasses.replace(base.model),
        data=FlightAwareDataConfig(**fields),
        policy_metadata=metadata,
        num_train_steps=steps,
        save_interval=steps,
        batch_size=batch_size,
        seed=seed,
        overwrite=False,
        resume=resume,
        **overrides,
    )
    config._CONFIGS_DICT[cfg.name] = cfg
    return cfg


def validate_stats(directory: Path, state_dim: int, action_dim: int = 8) -> dict:
    """Reject mismatched statistics while allowing genuinely constant telemetry."""
    stats = normalize.load(directory)
    for key, dimension in (("state", state_dim), ("actions", action_dim)):
        if key not in stats:
            raise ValueError(f"Normalization statistics lack {key}.")
        entry = stats[key]
        for field in ("mean", "std", "q01", "q99"):
            value = np.asarray(getattr(entry, field))
            if value.shape != (dimension,) or not np.isfinite(value).all():
                raise ValueError(f"{key}.{field} needs finite shape ({dimension},), got {value.shape}.")
        if (np.asarray(entry.std) < 0).any() or (np.asarray(entry.q99) < np.asarray(entry.q01)).any():
            raise ValueError(f"Invalid normalization range for {key}.")
    return stats


@dataclasses.dataclass(frozen=True)
class FlightAwareDataConfig(config.LeRobotAmBenchDataConfig):
    """Extend the upstream data transform while preserving the matching output cache."""

    force_aware: bool = False
    flight_aware: bool = True

    def create(self, assets_dirs: Path, model_config) -> config.DataConfig:
        wholebody = self.action_representation == "base_joint_relative"
        if self.include_base_image or (not wholebody and self.action_representation != "ee_local_relative"):
            raise ValueError("Expected wrist-only observations and a relative EE or base/joint interface.")
        if wholebody and (not self.flight_aware or self.force_aware):
            raise ValueError("The 25D whole-body variant requires flight state without force channels.")
        if not model_config.pi05 or not model_config.discrete_state_input:
            raise ValueError("Flight-state baselines require Pi0.5 discrete-state tokenization.")
        base = super().create(assets_dirs, model_config)
        repack = base.repack_transforms.inputs
        inputs = base.data_transforms.inputs
        if len(repack) != 1 or not isinstance(repack[0], transforms.RepackTransform) or len(inputs) != 1:
            raise RuntimeError("Unexpected upstream AM-Bench transform layout; inspect the pinned OpenPI revision.")
        extra_fields = {}
        if self.force_aware:
            extra_fields[FORCE_KEY] = FORCE_FIELD
        if self.flight_aware:
            extra_fields.update({"am_bench/" + name: name for name in FLIGHT_STATE_DIMS})
        if wholebody:
            extra_fields.update({"am_bench/ee_pos": "ee_pos", "am_bench/ee_quat": "ee_quat"})
            wrapper = WholeBodyInputs(inputs[0])
        else:
            wrapper = FlightAwareInputs(inputs[0], force_aware=self.force_aware, flight_aware=self.flight_aware)
        new_repack = dataclasses.replace(repack[0], structure={**repack[0].structure, **extra_fields})
        return dataclasses.replace(
            base,
            repack_transforms=dataclasses.replace(base.repack_transforms, inputs=[new_repack]),
            data_transforms=dataclasses.replace(base.data_transforms, inputs=[wrapper]),
        )
