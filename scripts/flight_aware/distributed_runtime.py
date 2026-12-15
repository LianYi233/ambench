# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU-only launch and provenance checks for the existing OpenPI trainer."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path


def file_sha256(path: Path) -> str:
    """Hash a metadata or normalization file without loading model weights."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalization_sha256(path: Path) -> str:
    """Ignore JSON formatting when OpenPI reserializes stats into a checkpoint."""
    canonical = json.dumps(json.loads(path.read_text()), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def dataset_identity(path: Path) -> dict:
    """Bind normalization to export metadata and the joint-data provenance file."""
    info_file = path / "meta" / "info.json"
    info = json.loads(info_file.read_text())
    provenance_file = path / "joint_training_manifest.json"
    return {
        "info_sha256": file_sha256(info_file),
        "joint_manifest_sha256": file_sha256(provenance_file) if provenance_file.is_file() else None,
        "total_episodes": info["total_episodes"],
        "total_frames": info["total_frames"],
        "fps": info["fps"],
    }


def write_normalization_manifest(directory: Path, context: dict, frames_seen: int) -> None:
    """Record the input semantics, selected dataset and resulting statistics."""
    record = {
        "schema_version": 1,
        "context": context,
        "frames_seen": frames_seen,
        "norm_stats_sha256": normalization_sha256(directory / "norm_stats.json"),
    }
    (directory / "input_manifest.json").write_text(json.dumps(record, indent=2) + "\n")


def verify_normalization_manifest(directory: Path, context: dict) -> str:
    """Reject stale normalization even if its dimensions match the new dataset."""
    path = directory / "input_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing normalization provenance: {path}; run the norm command first.")
    record = json.loads(path.read_text())
    expected_frames = context["dataset"]["total_frames"]
    if (
        record.get("schema_version") != 1
        or record.get("context") != context
        or record.get("frames_seen") != expected_frames
    ):
        raise ValueError("Normalization inputs or dataset changed; rerun norm for this dataset and variant.")
    digest = normalization_sha256(directory / "norm_stats.json")
    if record.get("norm_stats_sha256") != digest:
        raise ValueError("Normalization statistics changed after validation; rerun norm before training.")
    return digest


def prepare_checkpoint_directory(directory: Path, manifest: dict, *, resume: bool) -> None:
    """Called by rank 0 only; preserve existing runs and verify resumed settings."""
    manifest_file = directory / "input_manifest.json"
    if resume:
        if not manifest_file.is_file():
            raise FileNotFoundError("Resume requires this baseline's input_manifest.json and a saved checkpoint.")
        if json.loads(manifest_file.read_text()) != manifest:
            raise ValueError("Resume settings, dataset or normalization differ from the existing run manifest.")
        checkpoints = [entry for entry in directory.iterdir() if entry.is_dir() and entry.name.isdigit()]
        if not checkpoints:
            raise FileNotFoundError(f"No saved checkpoint to resume under {directory}.")
        latest = max(checkpoints, key=lambda entry: int(entry.name))
        for name in ("model.safetensors", "optimizer.pt", "metadata.pt"):
            if not (latest / name).is_file():
                raise FileNotFoundError(f"Latest checkpoint is incomplete: {latest / name}")
        return
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing run: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also rejects a second independent job using this run name.
    with manifest_file.open("x") as stream:
        stream.write(json.dumps(manifest, indent=2) + "\n")


@dataclasses.dataclass(frozen=True)
class DistributedLaunch:
    """Torchrun environment with a global, rather than per-device, batch size."""

    world_size: int
    rank: int
    local_rank: int

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> DistributedLaunch:
        world_size = int(environment.get("WORLD_SIZE", "1"))
        if world_size > 1 and not {"RANK", "LOCAL_RANK"}.issubset(environment):
            raise ValueError("Distributed training requires torchrun to set WORLD_SIZE, RANK and LOCAL_RANK.")
        rank = int(environment.get("RANK", "0"))
        local_rank = int(environment.get("LOCAL_RANK", "0"))
        if world_size < 1 or not 0 <= rank < world_size or not 0 <= local_rank < world_size:
            raise ValueError("Invalid torchrun world size or rank.")
        return cls(world_size, rank, local_rank)

    def validate(self, command: str, batch_size: int, expected_world_size: int | None = None) -> None:
        if command != "train" and self.world_size != 1:
            raise ValueError(f"Run {command} once with python, not under torchrun.")
        if command == "train":
            if expected_world_size is not None and self.world_size != expected_world_size:
                raise ValueError(f"Expected {expected_world_size} training ranks; torchrun started {self.world_size}.")
            if batch_size < self.world_size or batch_size % self.world_size:
                raise ValueError("Global --batch-size must be positive and divisible by WORLD_SIZE.")

    def manifest(self, batch_size: int) -> dict[str, int]:
        return {"world_size": self.world_size, "per_device_batch_size": batch_size // self.world_size}
