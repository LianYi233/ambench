#!/usr/bin/env python3
"""A100 entrypoint: norm, check, train and serve without editing ext/openpi."""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OPENPI = ROOT / "ext" / "openpi"
sys.path.insert(0, str(OPENPI / "scripts"))

import numpy as np
from force_aware import (
    BASE_CONFIG, DATASET_ID, FORCE_FIELD, FORCE_KEY, RUN_NAME, make_config, validate_stats,
)
from openpi import transforms
from openpi.training import config, data_loader


def dataset_path():
    path = Path(os.environ["HF_LEROBOT_HOME"]) / DATASET_ID
    info = json.loads((path / "meta/info.json").read_text())
    if (info["total_episodes"], info["total_frames"], info["fps"]) != (80, 23120, 20):
        raise ValueError("Expected the existing 80-episode, 20Hz compliant dataset.")
    if tuple(info["features"][FORCE_FIELD]["shape"]) != (2,):
        raise ValueError("Expected a two-element exported contact force field.")
    return path


def check(cfg):
    """CPU preflight: real frames, unchanged actions, 10D stats and token sensitivity."""
    dataset_path()
    stats = validate_stats(cfg.assets_dirs / DATASET_ID)
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    baseline = config.get_config(BASE_CONFIG)
    bc = baseline.data.create(baseline.assets_dirs, baseline.model)
    ds = data_loader.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
    repack = transforms.compose(dc.repack_transforms.inputs)
    base_repack = transforms.compose(bc.repack_transforms.inputs)
    data_transform = transforms.compose(dc.data_transforms.inputs)
    base_transform = transforms.compose(bc.data_transforms.inputs)
    model_transform = transforms.compose(dc.model_transforms.inputs)
    norm = transforms.Normalize(stats, use_quantiles=dc.use_quantile_norm)
    print(f"[DATA] frames={len(ds)}")
    example = None
    for index in sorted(set((0, len(ds)//4, len(ds)//2, 3*len(ds)//4, len(ds)-1))):
        raw = ds[index]
        example = repack(raw)
        enriched = data_transform(dict(example))
        original = base_transform(base_repack(raw))
        np.testing.assert_array_equal(enriched["state"][:8], original["state"])
        np.testing.assert_array_equal(enriched["state"][8:], np.asarray(raw[FORCE_FIELD]))
        np.testing.assert_array_equal(enriched["actions"], original["actions"])
        assert enriched["state"].shape == (10,)
        assert enriched["actions"].shape == (50, 8)
        processed = model_transform(norm(enriched))
        assert processed["state"].shape == (cfg.model.action_dim,)
        assert processed["actions"].shape == (50, cfg.model.action_dim)
        token_count = int(np.asarray(processed["tokenized_prompt_mask"]).sum())
        if token_count >= cfg.model.max_token_len:
            raise ValueError("Token budget exhausted; check truncation.")
        print(f"[FRAME {index}] force_N={example[FORCE_KEY]} tokens={token_count}/{cfg.model.max_token_len}")
    # A force change alone must affect discrete tokens, with exactly the same actions.
    low = dict(example)
    high = dict(example)
    low[FORCE_KEY] = np.maximum(0, np.asarray(stats["state"].q01[-2:], dtype=np.float32))
    high[FORCE_KEY] = np.asarray(stats["state"].q99[-2:], dtype=np.float32)
    lo = model_transform(norm(data_transform(low)))
    hi = model_transform(norm(data_transform(high)))
    if np.array_equal(lo["tokenized_prompt"], hi["tokenized_prompt"]):
        raise RuntimeError("Force input did not change the tokenized state.")
    # Test the serving transform without a training action label.
    live = {k: v for k, v in example.items() if k != "actions"}
    assert data_transform(live)["state"].shape == (10,)
    print("[OK] Force-aware state, unchanged 8D actions, padded dimensions and token sensitivity.")


def train(cfg):
    dataset_path()
    validate_stats(cfg.assets_dirs / DATASET_ID)
    if cfg.checkpoint_dir.exists() and any(cfg.checkpoint_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing run: {cfg.checkpoint_dir}")
    import train_pytorch
    # Original pinned trainer also saves at N-1. Gate calls at N only,
    # without editing the local trainer or affecting baseline runs.
    original_save = train_pytorch.save_checkpoint

    def save_final(model, optimizer, global_step, config, is_main, data_config):
        if global_step == config.num_train_steps:
            original_save(model, optimizer, global_step, config, is_main, data_config)

    train_pytorch.save_checkpoint = save_final
    train_pytorch.init_logging()
    print(f"[CONFIG] {cfg.name}, data={cfg.data.repo_id}, steps={cfg.num_train_steps}, "
          f"batch={cfg.batch_size}, seed={cfg.seed}, LR={cfg.lr_schedule}, weights={cfg.pytorch_weight_path}",
          flush=True)
    train_pytorch.train_loop(cfg)


def serve(cfg, port, checkpoint, device, seed):
    import torch
    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server

    ckpt = Path(checkpoint) if checkpoint else cfg.checkpoint_dir / str(cfg.num_train_steps)
    if not (ckpt / "model.safetensors").is_file():
        raise FileNotFoundError(ckpt / "model.safetensors")
    stats = validate_stats(ckpt / "assets" / DATASET_ID)
    torch.manual_seed(seed)
    policy = policy_config.create_trained_policy(cfg, ckpt, norm_stats=stats, pytorch_device=device)
    metadata = dict(policy.metadata)
    metadata["checkpoint"] = str(ckpt.resolve())
    websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host="127.0.0.1", port=port, metadata=metadata
    ).serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["norm", "check", "train", "serve"])
    parser.add_argument("--exp-name", default=RUN_NAME)
    parser.add_argument("--port", type=int, default=8003)
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2000, help="Serving seed only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    os.chdir(OPENPI)
    cfg = make_config(exp_name=args.exp_name)
    if args.command == "norm":
        import compute_norm_stats
        dataset_path()
        compute_norm_stats.main(cfg.name, num_workers=0)
        validate_stats(cfg.assets_dirs / DATASET_ID)
        print("[OK] 10D state / 8D action normalization statistics.")
    elif args.command == "check":
        check(cfg)
    elif args.command == "train":
        train(cfg)
    else:
        serve(cfg, args.port, args.checkpoint, args.device, args.seed)


if __name__ == "__main__":
    main()
