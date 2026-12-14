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

from inputs import FORCE_FIELD, FORCE_KEY, VARIANTS  # noqa: E402

from ambench.flight_state import (  # noqa: E402
    FLIGHT_STATE_DIMS,
    FLIGHT_STATE_FRAME,
    assemble_flight_state,
)


def dataset_path(cfg) -> Path:
    """Check the exported dataset schema before loading images or weights."""
    if "HF_LEROBOT_HOME" not in os.environ:
        raise ValueError("Set HF_LEROBOT_HOME, or pass --data-root, to the parent of the exported repository ID.")
    path = Path(os.environ["HF_LEROBOT_HOME"]).expanduser() / cfg.data.repo_id
    info = json.loads((path / "meta" / "info.json").read_text())
    if info["fps"] != 20 or info["total_frames"] <= 0 or info["total_episodes"] <= 0:
        raise ValueError("Expected a nonempty 20 Hz exported dataset for the existing H50 baseline.")
    expected_features = {"actions": 8}
    if cfg.data.force_aware:
        expected_features[FORCE_FIELD] = 2
    if cfg.data.flight_aware:
        expected_features.update(FLIGHT_STATE_DIMS)
        schema = info.get("ambench", {}).get("openpi_export", {})
        if schema.get("flight_state_frame") != FLIGHT_STATE_FRAME:
            raise ValueError("Dataset flight-state frame is missing or incompatible; re-export measured telemetry.")
        if schema.get("flight_state_fields") != list(FLIGHT_STATE_DIMS):
            raise ValueError("Dataset flight-state field order is missing or incompatible.")
    for name, dimension in expected_features.items():
        if tuple(info.get("features", {}).get(name, {}).get("shape", ())) != (dimension,):
            raise ValueError(f"Exported feature {name} must have shape ({dimension},).")
    return path


def run_manifest(cfg) -> dict:
    """Record comparison-critical settings without serializing runtime objects."""
    return {
        **cfg.policy_metadata,
        "config_name": cfg.name,
        "exp_name": cfg.exp_name,
        "seed": cfg.seed,
        "batch_size": cfg.batch_size,
        "num_train_steps": cfg.num_train_steps,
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

    dataset_path(cfg)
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
    validate_stats(output, cfg.policy_metadata["state_dim"])
    (output / "input_manifest.json").write_text(json.dumps({**run_manifest(cfg), "frames_seen": frames_seen}, indent=2))
    print(f"[OK] {frames_seen} frames; state={cfg.policy_metadata['state_dim']}D, action=8D; stats={output}")


def check(cfg) -> None:
    """Check real frames, train/serve parity, actions, padding and state tokens."""
    from flight_aware import validate_stats
    from openpi import transforms
    from openpi.training import data_loader

    dataset_path(cfg)
    stats = validate_stats(cfg.assets_dirs / cfg.data.repo_id, cfg.policy_metadata["state_dim"])
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    dataset = data_loader.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
    repack = transforms.compose(dc.repack_transforms.inputs)
    data_transform = transforms.compose(dc.data_transforms.inputs)
    base_transform = dc.data_transforms.inputs[0].base_inputs
    model_transform = transforms.compose(dc.model_transforms.inputs)
    norm = transforms.Normalize(stats, use_quantiles=dc.use_quantile_norm)
    examples = []
    for index in sorted(set(np.linspace(0, len(dataset) - 1, min(5, len(dataset)), dtype=int).tolist())):
        example = repack(dataset[index])
        original = base_transform(dict(example))
        enriched = data_transform(dict(example))
        np.testing.assert_array_equal(enriched["state"][:8], original["state"])
        np.testing.assert_array_equal(enriched["actions"], original["actions"])
        if cfg.data.force_aware:
            np.testing.assert_array_equal(enriched["state"][8:10], example[FORCE_KEY])
        if cfg.data.flight_aware:
            np.testing.assert_array_equal(enriched["state"][-13:], assemble_flight_state(example, prefix="am_bench/"))
        if enriched["state"].shape != (cfg.policy_metadata["state_dim"],):
            raise ValueError("The unpadded state has the wrong dimension.")
        if enriched["actions"].shape != (cfg.model.action_horizon, 8):
            raise ValueError("The original physical action dimension/horizon changed.")
        live = {key: value for key, value in example.items() if key != "actions"}
        np.testing.assert_array_equal(data_transform(live)["state"], enriched["state"])
        processed = model_transform(norm(enriched))
        if processed["state"].shape != (cfg.model.action_dim,):
            raise ValueError("State padding does not match the model.")
        if processed["actions"].shape != (cfg.model.action_horizon, cfg.model.action_dim):
            raise ValueError("Action padding does not match the model.")
        token_count = int(np.asarray(processed["tokenized_prompt_mask"]).sum())
        if token_count >= cfg.model.max_token_len:
            raise ValueError("State/prompt token budget is exhausted; inspect possible truncation before training.")
        examples.append(example)
        print(
            f"[FRAME {index}] state={cfg.policy_metadata['state_dim']}D; tokens={token_count}/{cfg.model.max_token_len}"
        )

    # Probe only the newly added input, keeping images, prompt and action labels
    # fixed. Constant hover channels are valid and must not fail normalization.
    if cfg.data.flight_aware:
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
    print("[OK] Training/serving state parity, original 8D physical actions and model padding.")


def train(cfg) -> None:
    """Launch the pinned PyTorch trainer after data and checkpoint checks."""
    import train_pytorch
    from flight_aware import validate_stats

    dataset_path(cfg)
    validate_stats(cfg.assets_dirs / cfg.data.repo_id, cfg.policy_metadata["state_dim"])
    if not cfg.resume and (
        not cfg.pytorch_weight_path or not (Path(cfg.pytorch_weight_path) / "model.safetensors").is_file()
    ):
        raise FileNotFoundError("Pass --weights pointing to the original pretrained Pi0.5 PyTorch directory.")
    manifest_file = cfg.checkpoint_dir / "input_manifest.json"
    if cfg.resume:
        if not manifest_file.is_file():
            raise FileNotFoundError("Resume requires this baseline's input_manifest.json and a saved checkpoint.")
        if json.loads(manifest_file.read_text()) != run_manifest(cfg):
            raise ValueError("Resume settings do not match the existing run manifest.")
    elif int(os.environ.get("RANK", "0")) == 0:
        if cfg.checkpoint_dir.exists() and any(cfg.checkpoint_dir.iterdir()):
            raise FileExistsError(f"Refusing to overwrite an existing run: {cfg.checkpoint_dir}")
        cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        manifest_file.write_text(json.dumps(run_manifest(cfg), indent=2))
    train_pytorch.init_logging()
    print(json.dumps(run_manifest(cfg), indent=2), flush=True)
    train_pytorch.train_loop(cfg)


def serve(cfg, *, port: int, checkpoint: str | None, device: str, seed: int) -> None:
    """Serve with checkpoint-local statistics and an explicit observation schema."""
    import torch
    from flight_aware import validate_stats
    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server

    ckpt = Path(checkpoint) if checkpoint else cfg.checkpoint_dir / str(cfg.num_train_steps)
    if not (ckpt / "model.safetensors").is_file():
        raise FileNotFoundError(ckpt / "model.safetensors")
    manifest_file = ckpt.parent / "input_manifest.json"
    if manifest_file.is_file():
        saved = json.loads(manifest_file.read_text())
        for key, value in cfg.policy_metadata.items():
            if saved.get(key) != value:
                raise ValueError(f"Checkpoint input manifest differs on {key}: {saved.get(key)!r} != {value!r}")
    stats = validate_stats(ckpt / "assets" / cfg.data.repo_id, cfg.policy_metadata["state_dim"])
    torch.manual_seed(seed)
    policy = policy_config.create_trained_policy(cfg, ckpt, norm_stats=stats, pytorch_device=device)
    metadata = {**policy.metadata, "checkpoint": str(ckpt.resolve()), "serve_seed": seed}
    websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host="127.0.0.1", port=port, metadata=metadata
    ).serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("norm", "check", "train", "serve"))
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="ee-flight")
    parser.add_argument("--dataset-id", default="am_bench/lemon_flight80")
    parser.add_argument("--data-root", type=Path, help="Parent directory containing the exported repository ID")
    parser.add_argument("--base-config", help="Explicit installed parent config for reproducible comparisons")
    parser.add_argument(
        "--weights", help="Original pretrained Pi0.5 PyTorch directory, required for a new training run"
    )
    parser.add_argument("--assets-base-dir")
    parser.add_argument("--checkpoint-base-dir")
    parser.add_argument("--exp-name")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0, help="Training seed")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--port", type=int, default=8003)
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--serve-seed", type=int, default=2000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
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
        serve(cfg, port=args.port, checkpoint=args.checkpoint, device=args.device, seed=args.serve_seed)


if __name__ == "__main__":
    main()
