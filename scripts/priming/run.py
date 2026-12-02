#!/usr/bin/env python3
"""A100 train/check/serve entrypoint for aerial dual-prompt action priming."""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OPENPI = ROOT / "ext/openpi"
sys.path.insert(0, str(ROOT / "scripts/force_aware"))
sys.path.insert(0, str(OPENPI / "scripts"))

import jax
import numpy as np
import torch
import torch.distributed as dist
import safetensors.torch

from openpi import transforms
from openpi.shared import normalize
from openpi.training import config, data_loader
from force_aware import BASE_CONFIG, DATASET_ID, make_config, validate_stats
from model import PrimingPi05, cpc_step
from action_data import ActionWindows

VARIANTS = ("priming", "direct", "full_mask", "shuffled")


def configuration(args):
    cfg = make_config() if args.force else config.get_config(BASE_CONFIG)
    if cfg.data.repo_id != DATASET_ID or cfg.data.include_base_image or cfg.data.action_representation != "ee_local_relative":
        raise ValueError("Expected the existing compliant EE-only baseline data config.")
    if (cfg.batch_size, cfg.model.action_horizon, cfg.model.action_dim, cfg.seed) != (8, 50, 32, 0):
        raise ValueError("Expected baseline batch 8, H50, internal action dim 32, seed 0.")
    if not cfg.model.pi05 or cfg.pytorch_training_precision != "bfloat16":
        raise ValueError("Expected BF16 Pi0.5.")
    if Path(cfg.pytorch_weight_path).resolve() != Path("/data/models/openpi/pi05_base_pytorch").resolve():
        raise ValueError("Initialize from the original Pi0.5 base, not the 10k full-FT model.")
    stats_dir = cfg.assets_dirs / DATASET_ID
    stats = validate_stats(stats_dir) if args.force else normalize.load(stats_dir)
    expected = 10 if args.force else 8
    for key, dim in (("state", expected), ("actions", 8)):
        for f in ("mean", "std", "q01", "q99"):
            value = np.asarray(getattr(stats[key], f))
            if value.shape != (dim,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid normalization shape: {key}.{f}")
    cfg = dataclasses.replace(cfg, seed=args.seed,
                              model=dataclasses.replace(cfg.model, dtype="bfloat16", pytorch_compile_mode=None))
    return cfg, stats


def action_windows(cfg, stats):
    dataset = Path(os.environ["HF_LEROBOT_HOME"]) / DATASET_ID
    return ActionWindows(dataset, stats, cfg.model.action_horizon, cfg.model.action_dim)


def check_data(cfg, stats):
    """Compare image-free SAP windows with the actual OpenPI training transforms."""
    sap = action_windows(cfg, stats)
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    raw = data_loader.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
    flow = data_loader.transform_dataset(raw, dc)
    assert len(sap) == len(flow) == 23120
    for i in (0, 239, 240, 288, len(sap) // 2, len(sap) - 1):
        a, valid = sap[i]
        # Compare valid positions only: SAP masks terminal padding, flow uses
        # OpenPI's original terminal-padding behavior unchanged.
        b = np.asarray(flow[i]["actions"], dtype=np.float32)
        np.testing.assert_allclose(a.numpy()[valid.numpy()], b[valid.numpy()], atol=2e-4, rtol=2e-4)
        print(f"[DATA {i}] valid={int(valid.sum())}/50, actions={a.shape}")
    print("[OK] Image-free SAP action windows match conditional flow targets.")


def load_model(cfg, args, device):
    model = PrimingPi05(cfg.model, n_vlm=args.n_vlm, n_action=args.n_action)
    missing, unexpected = safetensors.torch.load_model(
        model, str(Path(cfg.pytorch_weight_path) / "model.safetensors"), strict=False
    )
    if set(missing) != {"vlm_prompt", "action_prompt"} or unexpected:
        raise RuntimeError(f"Unexpected pretrained weight mismatch: missing={missing}, unexpected={unexpected}")
    model.to(device)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    if trainable != {"vlm_prompt", "action_prompt"}:
        raise RuntimeError(f"Unexpected trainable weights: {trainable}")
    return model


def schedule(cfg, step):
    warmup, peak = cfg.lr_schedule.warmup_steps, cfg.lr_schedule.peak_lr
    if step < warmup:
        start = peak / (warmup + 1)
        return start + (peak - start) * step / max(warmup, 1)
    p = min(1.0, (step - warmup) / max(1, cfg.lr_schedule.decay_steps - warmup))
    return cfg.lr_schedule.decay_lr + (peak - cfg.lr_schedule.decay_lr) * (1 + math.cos(math.pi * p)) / 2


def stages(args):
    # Even Direct uses the same preparation boundary for optimizer/schedule
    # matching. It performs conditional flow for all updates.
    if args.sap_steps < 1 or args.bridge_steps < 1 or args.sap_steps + args.bridge_steps >= args.steps:
        raise ValueError("Require positive SAP/Bridge budgets and a nonempty Adaptation phase.")
    if args.variant == "direct":
        return 0, 0, args.steps
    return args.sap_steps, args.bridge_steps, args.steps - args.sap_steps - args.bridge_steps


def run_path(cfg, args):
    cpc = "nocpc" if args.no_cpc else "cpc"
    modality = "force" if args.force else "vision"
    transition_suffix = "" if args.transition == "reset_restart" else "-carry-global"
    run = args.run_name or f"{args.variant}-{modality}-{cpc}-p{args.n_vlm}-{args.n_action}-seed{args.seed}{transition_suffix}"
    if Path(run).name != run or run in {"", ".", ".."}:
        raise ValueError("Run name must be a single path component.")
    return Path(cfg.checkpoint_base_dir) / "priming" / run / str(args.steps)


def save_final(cfg, args, model, optim, stats, steps, elapsed):
    target = run_path(cfg, args)
    tmp = target.with_name("tmp_" + target.name)
    if target.exists() or tmp.exists():
        raise FileExistsError(f"Refusing to overwrite: {target} or {tmp}")
    tmp.mkdir(parents=True)
    safetensors.torch.save_file({
        "vlm_prompt": model.vlm_prompt.detach().cpu().contiguous(),
        "action_prompt": model.action_prompt.detach().cpu().contiguous(),
    }, str(tmp / "prompts.safetensors"))
    torch.save(optim.state_dict(), tmp / "optimizer.pt")
    normalize.save(tmp / "assets" / DATASET_ID, stats)
    meta = {
        "variant": args.variant, "force_aware": args.force, "cpc": not args.no_cpc,
        "n_vlm": args.n_vlm, "n_action": args.n_action, "seed": args.seed,
        "stage_steps": list(steps), "global_step": args.steps,
        "base_weights": str(Path(cfg.pytorch_weight_path).resolve()),
        "dataset": DATASET_ID, "state_dim": 10 if args.force else 8,
        "action_dim": 32, "physical_action_dim": 8, "action_horizon": 50,
        "batch_size": cfg.batch_size, "precision": cfg.pytorch_training_precision,
        "lr_schedule": dataclasses.asdict(cfg.lr_schedule),
        "optimizer": dataclasses.asdict(cfg.optimizer),
        "wall_time_s": elapsed,
        "transition": args.transition,
        "transition_step": args.sap_steps + args.bridge_steps,
        "schedule_policy": (
            "matched AdamW reset and LR restart at preparation boundary"
            if args.transition == "reset_restart" else "matched global LR; carry AdamW state"
        ),
        "trainable_parameters": model.vlm_prompt.numel() + model.action_prompt.numel(),
    }
    (tmp / "priming.json").write_text(json.dumps(meta, indent=2) + "\n")
    tmp.rename(target)
    print(f"[SAVED] {target}", flush=True)


def train(cfg, stats, args, smoke=False):
    # Standard single-node DDP, one process per GPU; only the prompt banks
    # have gradients. SAP deliberately leaves the VLM prompt unused.
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA.")
    if cfg.batch_size % world:
        raise ValueError("Global batch must divide by the number of ranks.")
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl")
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    try:
        stage_steps = (1, 1, 1) if smoke else stages(args)
        total = sum(stage_steps)
        transition_at = 2 if smoke else args.sap_steps + args.bridge_steps
        if not smoke and (run_path(cfg, args).exists() or run_path(cfg, args).with_name("tmp_" + str(args.steps)).exists()):
            raise FileExistsError(run_path(cfg, args))
        model = load_model(cfg, args, device)
        model.train()
        model.gradient_checkpointing_enable()
        wrapper = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local], find_unused_parameters=True,
            broadcast_buffers=False,
        ) if world > 1 else model
        optim = torch.optim.AdamW(
            [{"params": [model.vlm_prompt], "name": "vlm_prompt"},
             {"params": [model.action_prompt], "name": "action_prompt"}],
            lr=cfg.lr_schedule.peak_lr, betas=(cfg.optimizer.b1, cfg.optimizer.b2),
            eps=cfg.optimizer.eps, weight_decay=cfg.optimizer.weight_decay,
            foreach=False, fused=False,
        )
        print(f"[RANK {rank}] Trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)} "
              f"stages={stage_steps}, local_batch={cfg.batch_size // world}", flush=True)
        start = time.monotonic()
        step = 0
        # SAP never reads RGB or language. Its loader is independent of the
        # flow loader; both use the same underlying episode/frame universe.
        if stage_steps[0]:
            sap = action_windows(cfg, stats)
            sampler = torch.utils.data.DistributedSampler(
                sap, num_replicas=world, rank=rank, shuffle=True,
                seed=args.seed, drop_last=True,
            )
            loader = torch.utils.data.DataLoader(
                sap, batch_size=cfg.batch_size // world, sampler=sampler,
                drop_last=True, num_workers=0, pin_memory=True,
            )
            epoch = 0
            sampler.set_epoch(epoch)
            it = iter(loader)
            objective = args.variant if args.variant in {"full_mask", "shuffled"} else "sap"
            for _ in range(stage_steps[0]):
                try:
                    actions, valid = next(it)
                except StopIteration:
                    epoch += 1
                    sampler.set_epoch(epoch)
                    it = iter(loader)
                    actions, valid = next(it)
                actions = actions.to(device, non_blocking=True)
                valid = valid.to(device, non_blocking=True)
                optim.zero_grad(set_to_none=True)
                lr = schedule(cfg, step)
                for g in optim.param_groups:
                    g["lr"] = lr
                loss = wrapper(None, actions, valid=valid, objective=objective)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite SAP loss at {step}")
                loss.backward()
                if model.vlm_prompt.grad is not None or model.action_prompt.grad is None:
                    raise RuntimeError("SAP gradient routing is incorrect.")
                if not torch.isfinite(model.action_prompt.grad).all():
                    raise FloatingPointError("Nonfinite SAP prompt gradient.")
                if smoke and not bool(model.action_prompt.grad.norm() > 0):
                    raise RuntimeError("SAP action-prompt gradient is zero.")
                # As in original SAP, no CPC or gradient clipping.
                optim.step()
                step += 1
                if rank == 0 and (step == 1 or step % 100 == 0 or step == stage_steps[0]):
                    print(f"[SAP] {step}/{total} loss={loss.item():.6f} lr={lr:.3g}", flush=True)
            del it, loader, sap

        # Bridge and formal adaptation use the same conditional objective.
        # Distinguish them by the original PrimingVLA transition: reset AdamW
        # moments and restart LR at the boundary. Direct uses the SAME
        # boundary and schedule, so this transition is not a SAP confound.
        flow = data_loader.create_data_loader(cfg, framework="pytorch", shuffle=True)
        # Stop after the last optimizer update, before fetching another CPU batch.
        # A for-loop guard at its start would overwrite observation/actions with
        # that extra batch, breaking the cached-inference smoke check below.
        for observation, actions in flow:
            stage = ("DIRECT" if args.variant == "direct" and not smoke else
                     ("BRIDGE" if step < transition_at else "ADAPT"))
            if step == transition_at and args.transition == "reset_restart":
                optim.state.clear()
                if rank == 0:
                    print(f"[TRANSITION] step={step}: AdamW reset + LR restart", flush=True)
            observation = jax.tree.map(lambda x: x.to(device), observation)
            actions = actions.to(device, dtype=torch.float32)
            optim.zero_grad(set_to_none=True)
            lr_step = step - transition_at if args.transition == "reset_restart" and step >= transition_at else step
            lr = schedule(cfg, lr_step)
            for g in optim.param_groups:
                g["lr"] = lr
            loss = wrapper(observation, actions, objective="flow")
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite conditional loss at {step}")
            loss.backward()
            for p in (model.vlm_prompt, model.action_prompt):
                if p.grad is None or not torch.isfinite(p.grad).all():
                    raise RuntimeError(f"{stage}: missing or nonfinite prompt gradient")
                if smoke and not bool(p.grad.norm() > 0):
                    raise RuntimeError(f"{stage}: zero prompt gradient")
            # Match the original preparation regime (no clipping in SAP or
            # Bridge), with the same clipping boundary in Direct.
            if step >= transition_at and cfg.optimizer.clip_gradient_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    [model.vlm_prompt, model.action_prompt], cfg.optimizer.clip_gradient_norm,
                    error_if_nonfinite=True,
                )
            vr, ar, scale = cpc_step(optim, enabled=not args.no_cpc)
            step += 1
            if rank == 0 and (step % 100 == 0 or step == stage_steps[0] + 1 or
                              step == stage_steps[0] + stage_steps[1] or step == total or smoke):
                print(f"[{stage}] {step}/{total} loss={loss.item():.6f} lr={lr:.3g} "
                      f"CPC_vlm={vr:.3g} CPC_action={ar:.3g} CPC_scale={scale:.3g}", flush=True)
            if step >= total:
                break

        if step != total:
            raise RuntimeError(f"Unexpected training termination at {step}/{total}")
        if smoke:
            # Exercise the cached denoising path with a real observation, not
            # just the training path. No checkpoints written by smoke.
            model.eval()
            # Explicit device placement also protects the smoke test against
            # future changes to the loader or the final-batch selection.
            observation = jax.tree.map(lambda x: x.to(device), observation)
            actions = actions.to(device, dtype=torch.float32)
            if any(x.device != device for x in jax.tree.leaves(observation)):
                raise RuntimeError(f"Smoke observation is not fully on {device}")
            print(f"[RANK {rank}] Cached inference smoke: observation and model on {device}", flush=True)
            with torch.no_grad():
                act = model.sample_actions(device, observation, num_steps=2)
            if act.shape != actions.shape or not torch.isfinite(act).all():
                raise RuntimeError("Cached inference failed shape/finite check.")
            if rank == 0:
                print("[OK] SAP, Bridge, Adaptation, prompt gradients and cached denoising.")
        elif rank == 0:
            save_final(cfg, args, model, optim, stats, stage_steps, time.monotonic() - start)
        if world > 1:
            dist.barrier()
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


def serve(cfg, args):
    from openpi.policies.policy import Policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    target = Path(args.checkpoint) if args.checkpoint else run_path(cfg, args)
    meta = json.loads((target / "priming.json").read_text())
    expected = {
        "variant": args.variant, "force_aware": args.force, "cpc": not args.no_cpc,
        "global_step": args.steps, "dataset": DATASET_ID,
        "base_weights": str(Path(cfg.pytorch_weight_path).resolve()),
        "n_vlm": args.n_vlm, "n_action": args.n_action,
        "seed": args.seed, "state_dim": 10 if args.force else 8,
        "action_horizon": 50, "action_dim": 32,
        "transition": args.transition,
        "transition_step": args.sap_steps + args.bridge_steps,
        "stage_steps": list(stages(args)),
    }
    for k, v in expected.items():
        if meta.get(k) != v:
            raise ValueError(f"Checkpoint identity mismatch: {k}={meta.get(k)!r}, expected {v!r}")
    stats = normalize.load(target / "assets" / DATASET_ID)
    if stats["state"].mean.shape != (expected["state_dim"],) or stats["actions"].mean.shape != (8,):
        raise ValueError("Checkpoint normalization dimensions mismatch.")
    torch.manual_seed(args.serve_seed)
    model = load_model(cfg, args, torch.device(args.device))
    weights = safetensors.torch.load_file(str(target / "prompts.safetensors"), device=args.device)
    if set(weights) != {"vlm_prompt", "action_prompt"}:
        raise ValueError("Not a dual-prompt checkpoint.")
    with torch.no_grad():
        for key, tensor in weights.items():
            p = getattr(model, key)
            if tensor.shape != p.shape or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid prompt tensor: {key}")
            p.copy_(tensor)
    model.eval()
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    metadata = dict(cfg.policy_metadata or {})
    metadata.update(meta)
    metadata["checkpoint"] = str(target.resolve())
    policy = Policy(
        model,
        transforms=[transforms.InjectDefaultPrompt(None), *dc.data_transforms.inputs,
                    transforms.Normalize(stats, use_quantiles=dc.use_quantile_norm),
                    *dc.model_transforms.inputs],
        output_transforms=[*dc.model_transforms.outputs,
                           transforms.Unnormalize(stats, use_quantiles=dc.use_quantile_norm),
                           *dc.data_transforms.outputs],
        metadata=metadata, is_pytorch=True, pytorch_device=args.device,
    )
    WebsocketPolicyServer(policy=policy, host="127.0.0.1", port=args.port,
                          metadata=metadata).serve_forever()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["check", "smoke", "train", "serve"])
    p.add_argument("--variant", choices=VARIANTS, default="priming")
    p.add_argument("--force", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--no-cpc", action="store_true")
    p.add_argument("--transition", choices=["reset_restart", "carry_global"], default="reset_restart")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--sap-steps", type=int, default=2000)
    p.add_argument("--bridge-steps", type=int, default=500)
    p.add_argument("--n-vlm", type=int, default=16)
    p.add_argument("--n-action", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name")
    p.add_argument("--checkpoint")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--port", type=int, default=8006)
    p.add_argument("--serve-seed", type=int, default=2000)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    os.chdir(OPENPI)
    cfg, stats = configuration(args)
    if args.command == "check":
        check_data(cfg, stats)
    elif args.command == "smoke":
        train(cfg, stats, args, smoke=True)
    elif args.command == "train":
        train(cfg, stats, args)
    else:
        serve(cfg, args)


if __name__ == "__main__":
    main()
