# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Matched 8D/21D and 10D/23D Pi0.5 baselines without editing ext/openpi.

The extra flight state is normalized and tokenized by Pi0.5's existing
discrete-state input path. It does not create a new action head or a new
flight command space: the physical output remains an 8D EE command.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import numpy as np
from inputs import (
    FORCE_FIELD,
    FORCE_KEY,
    VARIANTS,
    FlightAwareInputs,
    variant_state_dim,
)
from openpi import transforms
from openpi.shared import normalize
from openpi.training import config

from ambench.flight_state import FLIGHT_STATE_DIMS, FLIGHT_STATE_FRAME

LOCAL_BASE_CONFIG = "pi05_am_bench_lemon_compliant"
PUBLIC_BASE_CONFIG = "pi05_am_bench_multitask_openpi_original_20hz_h50_ee_local_relative"
DATASET_ID = "am_bench/lemon_flight80"


def make_config(
    *,
    variant: str = "ee-flight",
    dataset_id: str = DATASET_ID,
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

    force_aware, flight_aware = VARIANTS[variant]
    # Only inherit the public base data-factory fields, not another wrapper's
    # additional sensor flags. Each variant gets its own normalization assets.
    fields = {
        field.name: getattr(base.data, field.name) for field in dataclasses.fields(config.LeRobotAmBenchDataConfig)
    }
    fields.update(
        repo_id=dataset_id,
        assets=config.AssetsConfig(assets_dir=None, asset_id=dataset_id),
        force_aware=force_aware,
        flight_aware=flight_aware,
    )
    metadata = dict(base.policy_metadata or {})
    for key in ("force_fields", "flight_state_fields", "flight_state_frame"):
        metadata.pop(key, None)
    metadata.update(
        action_representation="ee_local_relative",
        baseline_parent_config=base.name,
        dataset_id=dataset_id,
        input_variant=variant,
        force_aware=force_aware,
        flight_aware=flight_aware,
        state_dim=state_dim,
        physical_action_dim=8,
    )
    if force_aware:
        metadata["force_fields"] = ["left_N", "right_N"]
    if flight_aware:
        metadata.update(flight_state_fields=list(FLIGHT_STATE_DIMS), flight_state_frame=FLIGHT_STATE_FRAME)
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


def validate_stats(directory: Path, state_dim: int) -> dict:
    """Reject stale 8D statistics while allowing genuinely constant telemetry."""
    stats = normalize.load(directory)
    for key, dimension in (("state", state_dim), ("actions", 8)):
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
    """Extend only sensor inputs; preserve the upstream action-output cache."""

    force_aware: bool = False
    flight_aware: bool = True

    def create(self, assets_dirs: Path, model_config) -> config.DataConfig:
        if self.action_representation != "ee_local_relative" or self.include_base_image:
            raise ValueError("Flight-state baselines require EE-local-relative actions and the existing wrist image.")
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
        new_repack = dataclasses.replace(repack[0], structure={**repack[0].structure, **extra_fields})
        return dataclasses.replace(
            base,
            repack_transforms=dataclasses.replace(base.repack_transforms, inputs=[new_repack]),
            data_transforms=dataclasses.replace(
                base.data_transforms,
                inputs=[FlightAwareInputs(inputs[0], force_aware=self.force_aware, flight_aware=self.flight_aware)],
            ),
        )
