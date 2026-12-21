# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Normalize, check, train or serve matched Pi0.5 flight-state baselines."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OPENPI = ROOT / "ext" / "openpi"
for package_path in (ROOT / "source" / "ambench", OPENPI / "src", OPENPI / "scripts"):
    sys.path.insert(0, str(package_path))

import distributed_runtime as runtime  # noqa: E402
from ambench.flight_state import (  # noqa: E402
    FLIGHT_STATE_DIMS,
    FLIGHT_STATE_FRAME,
    assemble_flight_state,
)
from inputs import FORCE_FIELD, FORCE_KEY, VARIANTS  # noqa: E402


def dataset_path(cfg) -> Path:
    """Check the exported dataset schema before loading images or weights."""
    if "HF_LEROBOT_HOME" not in os.environ:
        raise ValueError("Set HF_LEROBOT_HOME, or pass --data-root, to the parent of the exported repository ID.")
    path = Path(os.environ["HF_LEROBOT_HOME"]).expanduser() / cfg.data.repo_id
    info = json.loads((path / "meta" / "info.json").read_text())
    if info["fps"] != 20 or info["total_frames"] <= 0 or info["total_episodes"] <= 0:
        raise ValueError("Expected a nonempty 20 Hz exported dataset for the existing H50 baseline.")
    expected_features = {"actions": cfg.policy_metadata["physical_action_dim"]}
    if cfg.data.force_aware:
        expected_features[FORCE_FIELD] = 2
    if cfg.data.flight_aware:
        expected_features.update(FLIGHT_STATE_DIMS)
        schema = info.get("ambench", {}).get("openpi_export", {})
        if schema.get("flight_state_frame") != FLIGHT_STATE_FRAME:
            raise ValueError("Dataset flight-state frame is missing or incompatible; re-export measured telemetry.")
        if schema.get("flight_state_fields") != list(FLIGHT_STATE_DIMS):
            raise ValueError("Dataset flight-state field order is missing or incompatible.")
        if cfg.policy_metadata["input_variant"] == "wholebody":
            if schema.get("action_semantics") != "base_joint_absolute":
                raise ValueError("The 12D labels must be absolute base, joint and gripper targets.")
            expected_features.update(arm_joint_pos=4, ee_pos=3, ee_quat=4, gripper_width=1)
    for name, dimension in expected_features.items():
        if tuple(info.get("features", {}).get(name, {}).get("shape", ())) != (dimension,):
            raise ValueError(f"Exported feature {name} must have shape ({dimension},).")
    return path


def normalization_context(cfg, path: Path) -> dict:
    """Normalization depends on input semantics and data, not the GPU count."""
    return {
        "policy_metadata": cfg.policy_metadata,
        "dataset_id": cfg.data.repo_id,
        "dataset": runtime.dataset_identity(path),
        "action_horizon": cfg.model.action_horizon,
    }


def run_manifest(cfg, launch: runtime.DistributedLaunch, path: Path, norm_digest: str) -> dict:
    """Record comparison-critical settings without serializing runtime objects."""
    return {
        **cfg.policy_metadata,
        "config_name": cfg.name,
        "exp_name": cfg.exp_name,
        "seed": cfg.seed,
        "batch_size": cfg.batch_size,
        **launch.manifest(cfg.batch_size),
        "dataset": runtime.dataset_identity(path),
        "normalization_sha256": norm_digest,
        "num_train_steps": cfg.num_train_steps,
        "num_workers_per_rank": cfg.num_workers,
        "pytorch_training_precision": cfg.pytorch_training_precision,
        "pytorch_weight_path": cfg.pytorch_weight_path,
        "action_horizon": cfg.model.action_horizon,
        "padded_dimension": cfg.model.action_dim,
        "lr_schedule": dataclasses.asdict(cfg.lr_schedule),
        "optimizer": dataclasses.asdict(cfg.optimizer),
    }


def compute_norm(cfg) -> None:
    """Compute statistics over every frame, including an incomplete last batch."""
    import torch
    from flight_aware import validate_stats
    from openpi.shared import normalize
    from openpi.training import data_loader

    path = dataset_path(cfg)
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    raw_dataset = data_loader.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
    dataset = data_loader.TransformedDataset(
        raw_dataset,
        [
            *dc.repack_transforms.inputs,
            *dc.data_transforms.inputs,
            lambda example: {key: example[key] for key in ("state", "actions")},
        ],
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=cfg.batch_size, num_workers=0, drop_last=False)
    accumulators = {key: normalize.RunningStats() for key in ("state", "actions")}
    frames_seen = 0
    for batch in loader:
        for key, accumulator in accumulators.items():
            accumulator.update(np.asarray(batch[key]))
        frames_seen += len(batch["state"])
    if frames_seen != len(raw_dataset):
        raise RuntimeError(f"Normalization visited {frames_seen}/{len(raw_dataset)} frames.")
    output = cfg.assets_dirs / cfg.data.repo_id
    normalize.save(output, {key: accumulator.get_statistics() for key, accumulator in accumulators.items()})
    action_dim = cfg.policy_metadata["physical_action_dim"]
    validate_stats(output, cfg.policy_metadata["state_dim"], action_dim)
    runtime.write_normalization_manifest(output, normalization_context(cfg, path), frames_seen)
    print(f"[OK] {frames_seen} frames; state={cfg.policy_metadata['state_dim']}D, action={action_dim}D; stats={output}")


def check(cfg) -> None:
    """Check real frames, train/serve parity, actions, padding and state tokens."""
    from flight_aware import validate_stats
    from openpi import transforms
    from openpi.training import data_loader

    path = dataset_path(cfg)
    stats_dir = cfg.assets_dirs / cfg.data.repo_id
    wholebody = cfg.policy_metadata["input_variant"] == "wholebody"
    action_dim = cfg.policy_metadata["physical_action_dim"]
    stats = validate_stats(stats_dir, cfg.policy_metadata["state_dim"], action_dim)
    runtime.verify_normalization_manifest(stats_dir, normalization_context(cfg, path))
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    dataset = data_loader.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
    repack = transforms.compose(dc.repack_transforms.inputs)
    data_transform = transforms.compose(dc.data_transforms.inputs)
    base_transform = dc.data_transforms.inputs[0].base_inputs
    model_transform = transforms.compose(dc.model_transforms.inputs)
    norm = transforms.Normalize(stats, use_quantiles=dc.use_quantile_norm)
    if wholebody:
        decode = transforms.compose(
            [
                *dc.model_transforms.outputs,
                transforms.Unnormalize(stats, use_quantiles=dc.use_quantile_norm),
                *dc.data_transforms.outputs,
            ]
        )
    examples = []
    for index in sorted(set(np.linspace(0, len(dataset) - 1, min(5, len(dataset)), dtype=int).tolist())):
        example = repack(dataset[index])
        original_input = dict(example)
        if wholebody:
            flight = assemble_flight_state(example, prefix="am_bench/")
            original_input["am_bench/base_quat"] = flight[3:7]
        original = base_transform(original_input)
        enriched = data_transform(dict(example))
        np.testing.assert_array_equal(enriched["state"][:action_dim], original["state"])
        np.testing.assert_array_equal(enriched["actions"], original["actions"])
        if cfg.data.force_aware:
            np.testing.assert_array_equal(enriched["state"][8:10], example[FORCE_KEY])
        if wholebody:
            np.testing.assert_array_equal(enriched["state"][12:18], flight[7:])
        elif cfg.data.flight_aware:
            np.testing.assert_array_equal(enriched["state"][-13:], assemble_flight_state(example, prefix="am_bench/"))
        if enriched["state"].shape != (cfg.policy_metadata["state_dim"],):
            raise ValueError("The unpadded state has the wrong dimension.")
        if enriched["actions"].shape != (cfg.model.action_horizon, action_dim):
            raise ValueError("Physical action dimension or horizon differs from the policy config.")
        live = {key: value for key, value in example.items() if key != "actions"}
        np.testing.assert_array_equal(data_transform(live)["state"], enriched["state"])
        processed = model_transform(norm(enriched))
        if processed["state"].shape != (cfg.model.action_dim,):
            raise ValueError("State padding does not match the model.")
        if processed["actions"].shape != (cfg.model.action_horizon, cfg.model.action_dim):
            raise ValueError("Action padding does not match the model.")
        if wholebody:
            # The live transform above must seed the SAME output cache used by serving.
            recovered = decode({"state": processed["state"], "actions": processed["actions"]})["actions"]
            reference = np.asarray(example["actions"])
            np.testing.assert_allclose(recovered[:, :3], reference[:, :3], atol=1e-5)
            np.testing.assert_allclose(recovered[:, 7:], reference[:, 7:], atol=1e-5)
            q = reference[:, 3:7] / np.linalg.norm(reference[:, 3:7], axis=-1, keepdims=True)
            q = np.where(np.sum(recovered[:, 3:7] * q, axis=-1, keepdims=True) < 0, -q, q)
            np.testing.assert_allclose(recovered[:, 3:7], q, atol=1e-5)
        token_count = int(np.asarray(processed["tokenized_prompt_mask"]).sum())
        if token_count >= cfg.model.max_token_len:
            raise ValueError("State/prompt token budget is exhausted; inspect possible truncation before training.")
        examples.append(example)
        print(
            f"[FRAME {index}] state={cfg.policy_metadata['state_dim']}D; tokens={token_count}/{cfg.model.max_token_len}"
        )

    # Probe only the newly added input, keeping images, prompt and action labels
    # fixed. Constant hover channels are valid and must not fail normalization.
    if wholebody:
        # Keep the relative-action anchor fixed. Only perturb the two velocity vectors.
        slices = [
            ("am_bench/" + name, component, offset + component)
            for name, offset in (("base_lin_vel", 12), ("base_ang_vel", 15))
            for component in range(3)
        ]
    elif cfg.data.flight_aware:
        offset = 8 + 2 * cfg.data.force_aware
        slices = []
        for name, dimension in FLIGHT_STATE_DIMS.items():
            if name != "base_quat":
                slices.extend(("am_bench/" + name, component, offset + component) for component in range(dimension))
            offset += dimension
    elif cfg.data.force_aware:
        slices = [(FORCE_KEY, component, 8 + component) for component in range(2)]
    else:
        slices = []
    changing = [item for item in slices if stats["state"].q99[item[2]] > stats["state"].q01[item[2]]]
    low, high = dict(examples[0]), dict(examples[0])
    if changing:
        key, component, state_index = changing[0]
        low[key], high[key] = np.asarray(low[key]).copy(), np.asarray(high[key]).copy()
        low[key][component] = stats["state"].q01[state_index]
        high[key][component] = stats["state"].q99[state_index]
        lower = model_transform(norm(data_transform(low)))
        upper = model_transform(norm(data_transform(high)))
        if np.array_equal(lower["tokenized_prompt"], upper["tokenized_prompt"]):
            raise RuntimeError("Changing the added sensor input did not change Pi0.5 state tokens.")
        np.testing.assert_array_equal(lower["actions"], upper["actions"])
        print(f"[OK] Added input {key}[{component}] changes state tokens while action labels stay identical.")
    elif wholebody:
        logging.getLogger(__name__).warning("Constant velocity quantiles prevent the token sensitivity check.")
    elif cfg.data.flight_aware:
        lower = model_transform(norm(data_transform(low)))
        detected = False
        for example in examples[1:]:
            high = {**low, **{"am_bench/" + key: example["am_bench/" + key] for key in FLIGHT_STATE_DIMS}}
            upper = model_transform(norm(data_transform(high)))
            detected |= not np.array_equal(lower["tokenized_prompt"], upper["tokenized_prompt"])
        if detected:
            print("[OK] Recorded orientation variation changes the state tokens.")
        else:
            logging.warning(
                "No token-level flight-state variation in checked frames; this dataset may not teach coordination."
            )
    elif cfg.data.force_aware:
        logging.warning("Contact force quantiles are constant; no token-sensitivity probe was possible.")
    print(f"[OK] Training/serving state parity, {action_dim}D physical actions and model padding.")


def train(cfg) -> None:
    """Reuse pinned OpenPI DDP, with synchronized checks before model loading."""
    import torch
    import train_pytorch
    from flight_aware import validate_stats

    launch = runtime.DistributedLaunch.from_environment(os.environ)
    launch.validate("train", cfg.batch_size)
    if launch.world_size > 1 and (not torch.cuda.is_available() or launch.local_rank >= torch.cuda.device_count()):
        raise RuntimeError("Each torchrun rank needs a visible CUDA device; check CUDA_VISIBLE_DEVICES.")
    train_pytorch.init_logging()
    # Pinned setup_ddp is idempotent; train_loop reuses this process group.
    use_ddp, _, _ = train_pytorch.setup_ddp()
    dist = torch.distributed
    try:
        status = {"error": None, "manifest": None}
        try:
            path = dataset_path(cfg)
            stats_dir = cfg.assets_dirs / cfg.data.repo_id
            validate_stats(stats_dir, cfg.policy_metadata["state_dim"], cfg.policy_metadata["physical_action_dim"])
            norm_digest = runtime.verify_normalization_manifest(stats_dir, normalization_context(cfg, path))
            if not cfg.resume and (
                not cfg.pytorch_weight_path or not (Path(cfg.pytorch_weight_path) / "model.safetensors").is_file()
            ):
                raise FileNotFoundError("Pass --weights pointing to the original pretrained Pi0.5 PyTorch directory.")
            status["manifest"] = run_manifest(cfg, launch, path, norm_digest)
        except Exception as exc:
            status["error"] = f"{type(exc).__name__}: {exc}"
        statuses = [status]
        if use_ddp:
            statuses = [None] * launch.world_size
            dist.all_gather_object(statuses, status)
        failures = [f"rank {rank}: {entry['error']}" for rank, entry in enumerate(statuses) if entry["error"]]
        if failures:
            raise RuntimeError("Training preflight failed: " + "; ".join(failures))
        manifest = statuses[0]["manifest"]
        if any(entry["manifest"] != manifest for entry in statuses):
            raise ValueError("Training ranks disagree on the dataset, normalization or training settings.")

        # A rank-0 filesystem error must reach every rank before any enters DDP.
        preparation_error = [None]
        if launch.rank == 0:
            try:
                runtime.prepare_checkpoint_directory(cfg.checkpoint_dir, manifest, resume=cfg.resume)
            except Exception as exc:
                preparation_error[0] = f"{type(exc).__name__}: {exc}"
        if use_ddp:
            dist.broadcast_object_list(preparation_error, src=0)
        if preparation_error[0] is not None:
            raise RuntimeError(preparation_error[0])
        if launch.rank == 0:
            print(json.dumps(manifest, indent=2), flush=True)
            print(
                f"[TRAIN] {launch.world_size} rank(s), global batch={cfg.batch_size}, "
                f"per-device batch={cfg.batch_size // launch.world_size}, steps={cfg.num_train_steps}",
                flush=True,
            )
        train_pytorch.train_loop(cfg)
    finally:
        # The upstream trainer destroys the group on success. On preflight or
        # training errors, avoid its final barrier, which would wait for peers.
        if dist.is_initialized():
            dist.destroy_process_group()


def serve(cfg, *, port: int, checkpoint: str | None, device: str, seed: int, paired_noise: bool = False) -> None:
    """Serve with checkpoint-local statistics and an explicit observation schema."""
    import torch
    from flight_aware import validate_stats
    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server

    ckpt = Path(checkpoint) if checkpoint else cfg.checkpoint_dir / str(cfg.num_train_steps)
    if not (ckpt / "model.safetensors").is_file():
        raise FileNotFoundError(ckpt / "model.safetensors")
    manifest_file = ckpt.parent / "input_manifest.json"
    if cfg.policy_metadata["input_variant"] == "wholebody" and not manifest_file.is_file():
        raise FileNotFoundError(f"A whole-body checkpoint requires its training manifest: {manifest_file}")
    if manifest_file.is_file():
        saved = json.loads(manifest_file.read_text())
        for key, value in cfg.policy_metadata.items():
            if saved.get(key) != value:
                raise ValueError(f"Checkpoint input manifest differs on {key}: {saved.get(key)!r} != {value!r}")
    stats_dir = ckpt / "assets" / cfg.data.repo_id
    stats = validate_stats(stats_dir, cfg.policy_metadata["state_dim"], cfg.policy_metadata["physical_action_dim"])
    if manifest_file.is_file() and saved.get("normalization_sha256"):
        if runtime.normalization_sha256(stats_dir / "norm_stats.json") != saved["normalization_sha256"]:
            raise ValueError("Checkpoint-local normalization differs from the training manifest.")
    torch.manual_seed(seed)
    policy = policy_config.create_trained_policy(cfg, ckpt, norm_stats=stats, pytorch_device=device)
    metadata = {**policy.metadata, "checkpoint": str(ckpt.resolve()), "serve_seed": seed}
    if paired_noise:
        from wb_c_noise import NOISE_SHAPE, PROTOCOL, PairedPolicy

        if (cfg.model.action_horizon, cfg.model.action_dim) != NOISE_SHAPE:
            raise ValueError(f"Expected noise shape {NOISE_SHAPE}")
        policy = PairedPolicy(policy)
        metadata["paired_noise_protocol"] = PROTOCOL
        logging.info("Paired inference enabled for %s, shape=%s", cfg.policy_metadata["input_variant"], NOISE_SHAPE)
    websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host="127.0.0.1", port=port, metadata=metadata
    ).serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("norm", "check", "train", "serve"))
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="ee-flight")
    parser.add_argument("--dataset-id")
    parser.add_argument("--data-root", type=Path, help="Parent directory containing the exported repository ID")
    parser.add_argument("--base-config", help="Explicit installed parent config for reproducible comparisons")
    parser.add_argument(
        "--weights", help="Original pretrained Pi0.5 PyTorch directory, required for a new training run"
    )
    parser.add_argument("--assets-base-dir")
    parser.add_argument("--checkpoint-base-dir")
    parser.add_argument("--exp-name")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=8, help="Global batch across all GPU ranks (8 / 4 = 2 each)")
    parser.add_argument("--expected-world-size", type=int, help="Fail if torchrun starts a different number of ranks")
    parser.add_argument("--seed", type=int, default=0, help="Training seed")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--port", type=int, default=8003)
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--serve-seed", type=int, default=2000)
    parser.add_argument(
        "--paired-noise", action="store_true", help="Require explicit paired noise for C, D or W trials"
    )
    args = parser.parse_args()
    if args.paired_noise and (args.command != "serve" or args.variant not in ("wholebody", "ee-flight")):
        parser.error("--paired-noise is only valid with serve --variant wholebody or ee-flight")
    logging.basicConfig(level=logging.INFO, force=True)
    runtime.DistributedLaunch.from_environment(os.environ).validate(
        args.command, args.batch_size, args.expected_world_size
    )
    # OpenPI uses JAX for tree operations; PyTorch owns the training GPUs.
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    if args.data_root is not None:
        os.environ["HF_LEROBOT_HOME"] = str(args.data_root.expanduser().resolve())
    # Import after CLI parsing so --help works without OpenPI, and LeRobot
    # observes --data-root before initializing its dataset cache constant.
    from flight_aware import make_config

    cfg = make_config(
        variant=args.variant,
        dataset_id=args.dataset_id,
        base_config=args.base_config,
        exp_name=args.exp_name,
        weights=args.weights,
        assets_base_dir=args.assets_base_dir,
        checkpoint_base_dir=args.checkpoint_base_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
        resume=args.resume,
    )
    if args.command == "norm":
        compute_norm(cfg)
    elif args.command == "check":
        check(cfg)
    elif args.command == "train":
        train(cfg)
    else:
        serve(
            cfg,
            port=args.port,
            checkpoint=args.checkpoint,
            device=args.device,
            seed=args.serve_seed,
            paired_noise=args.paired_noise,
        )


if __name__ == "__main__":
    main()
