# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Provenance and rank-coordination tests; no model, CUDA or PyTorch required."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[5] / "scripts" / "flight_aware"
SPEC = importlib.util.spec_from_file_location("flight_distributed_under_test", SCRIPTS / "distributed_runtime.py")
runtime = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runtime
SPEC.loader.exec_module(runtime)


@pytest.mark.parametrize("world_size,per_device", [(1, 8), (2, 4), (4, 2), (8, 1)])
def test_global_batch_is_preserved_across_gpu_counts(world_size: int, per_device: int) -> None:
    launch = runtime.DistributedLaunch.from_environment({"WORLD_SIZE": str(world_size), "RANK": "0", "LOCAL_RANK": "0"})
    launch.validate("train", 8, expected_world_size=world_size)
    assert launch.manifest(8) == {"world_size": world_size, "per_device_batch_size": per_device}


@pytest.mark.parametrize("batch_size", [0, 2, 7, 9])
def test_global_batch_cannot_be_silently_truncated(batch_size: int) -> None:
    with pytest.raises(ValueError, match="divisible"):
        runtime.DistributedLaunch(4, 0, 0).validate("train", batch_size)


@pytest.mark.parametrize("command", ["norm", "check", "serve"])
def test_nontraining_commands_cannot_run_on_four_ranks(command: str) -> None:
    with pytest.raises(ValueError, match="once with python"):
        runtime.DistributedLaunch(4, 0, 0).validate(command, 8)


def test_launch_rejects_missing_ranks_or_wrong_world_size() -> None:
    with pytest.raises(ValueError, match="requires torchrun"):
        runtime.DistributedLaunch.from_environment({"WORLD_SIZE": "4"})
    with pytest.raises(ValueError, match="Expected 4"):
        runtime.DistributedLaunch.from_environment({}).validate("train", 8, expected_world_size=4)
    with pytest.raises(ValueError, match="Invalid"):
        runtime.DistributedLaunch.from_environment({"WORLD_SIZE": "4", "RANK": "4", "LOCAL_RANK": "0"})


@pytest.fixture
def normalization(tmp_path: Path) -> tuple[Path, Path, dict]:
    data = tmp_path / "data"
    (data / "meta").mkdir(parents=True)
    (data / "meta" / "info.json").write_text(json.dumps({"fps": 20, "total_frames": 400, "total_episodes": 116}))
    (data / "joint_training_manifest.json").write_text(json.dumps({"mode": "joint116", "source": "original"}))
    stats = tmp_path / "stats"
    stats.mkdir()
    (stats / "norm_stats.json").write_text('{"state": [1, 2, 3]}\n')
    context = {"dataset": runtime.dataset_identity(data), "input_variant": "ee-flight"}
    runtime.write_normalization_manifest(stats, context, frames_seen=400)
    return data, stats, context


def test_matching_dimensions_do_not_allow_changed_data(normalization: tuple[Path, Path, dict]) -> None:
    data, stats, context = normalization
    assert runtime.verify_normalization_manifest(stats, context) == runtime.normalization_sha256(
        stats / "norm_stats.json"
    )
    # Counts and feature dimensions are unchanged, but the selected source pool changed.
    (data / "joint_training_manifest.json").write_text(json.dumps({"mode": "joint116", "source": "replacement"}))
    with pytest.raises(ValueError, match="dataset changed"):
        runtime.verify_normalization_manifest(stats, {**context, "dataset": runtime.dataset_identity(data)})


def test_checkpoint_reserialization_does_not_change_norm_identity(normalization: tuple[Path, Path, dict]) -> None:
    _, stats, context = normalization
    original = runtime.verify_normalization_manifest(stats, context)
    contents = json.loads((stats / "norm_stats.json").read_text())
    (stats / "norm_stats.json").write_text(json.dumps(contents, indent=4))
    assert runtime.verify_normalization_manifest(stats, context) == original


def test_normalization_rejects_replaced_stats_and_partial_pass(normalization: tuple[Path, Path, dict]) -> None:
    _, stats, context = normalization
    (stats / "norm_stats.json").write_text('{"state": [9, 9, 9]}\n')
    with pytest.raises(ValueError, match="statistics changed"):
        runtime.verify_normalization_manifest(stats, context)
    runtime.write_normalization_manifest(stats, context, frames_seen=399)
    with pytest.raises(ValueError, match="dataset changed"):
        runtime.verify_normalization_manifest(stats, context)


def test_checkpoint_run_cannot_be_overwritten_or_resumed_with_new_data(tmp_path: Path) -> None:
    directory = tmp_path / "run"
    manifest = {"dataset": "joint116", "world_size": 4, "batch_size": 8}
    runtime.prepare_checkpoint_directory(directory, manifest, resume=False)
    with pytest.raises(FileExistsError, match="overwrite"):
        runtime.prepare_checkpoint_directory(directory, manifest, resume=False)
    checkpoint = directory / "5000"
    checkpoint.mkdir()
    for name in ("model.safetensors", "optimizer.pt", "metadata.pt"):
        (checkpoint / name).write_text("test")
    runtime.prepare_checkpoint_directory(directory, manifest, resume=True)
    with pytest.raises(ValueError, match="differ"):
        runtime.prepare_checkpoint_directory(directory, {**manifest, "dataset": "old80"}, resume=True)
    (checkpoint / "optimizer.pt").unlink()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        runtime.prepare_checkpoint_directory(directory, manifest, resume=True)


@dataclasses.dataclass
class ParameterConfig:
    value: float = 0.01


class CollectiveProbe:
    """A deterministic collective boundary; it does not simulate GPU training."""

    def __init__(self) -> None:
        self.initialized = False
        self.calls = []
        self.remote_error = None
        self.broadcast_error = None

    def all_gather_object(self, output: list, value: dict) -> None:
        self.calls.append("gather")
        output[:] = [dict(value) for _ in output]
        if self.remote_error is not None:
            output[-1] = {"error": self.remote_error, "manifest": None}

    def broadcast_object_list(self, value: list, src: int) -> None:
        assert src == 0
        self.calls.append("broadcast")
        if self.broadcast_error is not None:
            value[0] = self.broadcast_error

    def is_initialized(self) -> bool:
        return self.initialized

    def destroy_process_group(self) -> None:
        self.calls.append("destroy")
        self.initialized = False


@pytest.fixture
def training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("flight_runner_under_test", SCRIPTS / "run.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    data = tmp_path / "data" / "am_bench" / "joint116"
    (data / "meta").mkdir(parents=True)
    info = {
        "fps": 20,
        "total_frames": 400,
        "total_episodes": 116,
        "features": {name: {"shape": [size]} for name, size in {"actions": 8, **runner.FLIGHT_STATE_DIMS}.items()},
        "ambench": {
            "openpi_export": {
                "flight_state_frame": runner.FLIGHT_STATE_FRAME,
                "flight_state_fields": list(runner.FLIGHT_STATE_DIMS),
            }
        },
    }
    (data / "meta" / "info.json").write_text(json.dumps(info))
    weights = tmp_path / "pretrained"
    weights.mkdir()
    (weights / "model.safetensors").write_text("test")
    cfg = types.SimpleNamespace(
        name="pi05_ee_flight",
        exp_name="joint116-fullft-10000-seed0",
        policy_metadata={"state_dim": 21, "input_variant": "ee-flight"},
        data=types.SimpleNamespace(repo_id="am_bench/joint116", flight_aware=True, force_aware=False),
        model=types.SimpleNamespace(action_horizon=50, action_dim=32),
        assets_dirs=tmp_path / "assets",
        checkpoint_dir=tmp_path / "checkpoint",
        resume=False,
        seed=0,
        num_workers=2,
        batch_size=8,
        num_train_steps=10000,
        pytorch_weight_path=str(weights),
        pytorch_training_precision="bfloat16",
        lr_schedule=ParameterConfig(),
        optimizer=ParameterConfig(),
    )
    stats = cfg.assets_dirs / cfg.data.repo_id
    stats.mkdir(parents=True)
    (stats / "norm_stats.json").write_text("{}\n")
    runtime.write_normalization_manifest(stats, runner.normalization_context(cfg, data), frames_seen=400)
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    collective = CollectiveProbe()

    def setup_ddp() -> tuple:
        collective.calls.append("setup")
        collective.initialized = True
        return True, 0, None

    trainer = types.ModuleType("train_pytorch")
    trainer.setup_ddp = setup_ddp
    trainer.init_logging = lambda: None
    trainer.train_loop = lambda config: collective.calls.append("trainer")
    torch = types.ModuleType("torch")
    torch.distributed = collective
    torch.cuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 4)
    flight = types.ModuleType("flight_aware")
    flight.validate_stats = lambda *args: {}
    monkeypatch.setitem(sys.modules, "train_pytorch", trainer)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "flight_aware", flight)
    return runner, cfg, collective


def test_four_rank_preflight_reaches_original_trainer(training: tuple) -> None:
    runner, cfg, collective = training
    runner.train(cfg)
    assert collective.calls == ["setup", "gather", "broadcast", "trainer", "destroy"]
    manifest = json.loads((cfg.checkpoint_dir / "input_manifest.json").read_text())
    assert manifest["batch_size"] == 8
    assert manifest["world_size"] == 4
    assert manifest["per_device_batch_size"] == 2
    assert manifest["dataset"]["total_episodes"] == 116


def test_single_gpu_training_still_uses_original_trainer(training: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    runner, cfg, collective = training
    monkeypatch.setenv("WORLD_SIZE", "1")

    def setup_single() -> tuple:
        collective.calls.append("setup")
        return False, 0, None

    monkeypatch.setattr(sys.modules["train_pytorch"], "setup_ddp", setup_single)
    runner.train(cfg)
    assert collective.calls == ["setup", "trainer"]
    manifest = json.loads((cfg.checkpoint_dir / "input_manifest.json").read_text())
    assert manifest["world_size"] == 1
    assert manifest["per_device_batch_size"] == 8


def test_remote_data_error_stops_before_model_or_manifest_write(training: tuple) -> None:
    runner, cfg, collective = training
    collective.remote_error = "FileNotFoundError: missing exported dataset on rank 3"
    with pytest.raises(RuntimeError, match="rank 3"):
        runner.train(cfg)
    assert collective.calls == ["setup", "gather", "destroy"]
    assert not cfg.checkpoint_dir.exists()


def test_rank_zero_reservation_error_is_broadcast_before_exit(training: tuple) -> None:
    runner, cfg, collective = training
    cfg.checkpoint_dir.mkdir()
    existing = cfg.checkpoint_dir / "keep.txt"
    existing.write_text("previous run")
    with pytest.raises(RuntimeError, match="overwrite"):
        runner.train(cfg)
    assert collective.calls == ["setup", "gather", "broadcast", "destroy"]
    assert existing.read_text() == "previous run"


def test_worker_receives_rank_zero_error_without_creating_files(
    training: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, cfg, collective = training
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    collective.broadcast_error = "FileExistsError: existing checkpoint directory"
    with pytest.raises(RuntimeError, match="existing checkpoint"):
        runner.train(cfg)
    assert collective.calls == ["setup", "gather", "broadcast", "destroy"]
    assert not cfg.checkpoint_dir.exists()
