#!/usr/bin/env python3
"""A100: action-first FULL fine-tuning with the original force-aware Pi0.5."""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import os
import random
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OPENPI = ROOT / "ext/openpi"
sys.path.insert(0, str(ROOT / "scripts/force_aware"))

import jax
import numpy as np
import torch
import torch.distributed as dist
import safetensors.torch

from openpi.shared import normalize
from openpi.training import data_loader
from force_aware import DATASET_ID, make_config, validate_stats
from action_data import ActionWindows
from model import ActionFirstPi05, parameter_groups, freeze_vlm_update

TOTAL = 10000
PREPARATION = 2000
BRIDGE = 500
ADAPT = 7500
BASELINE = Path("/data1/wyn/chkpt/AMBench/pi05_am_bench_lemon_compliant_force_aware/"
                "compliant-force-aware-fullft-10000-seed0/10000")
VARIANTS = ("priming", "matched")
BOUNDARIES = (PREPARATION, PREPARATION + BRIDGE, TOTAL)
RECOVERY_VERSION = 1
PHASE_SEEDS = (0, 100000, 200000)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def configuration(args):
    cfg = make_config(exp_name=f"action-first-{args.variant}-fullft-10000-seed0")
    require(cfg.model.action_dim == 32 and cfg.model.action_horizon == 50,
            "Expected original 32D internal actions and H50.")
    require((cfg.batch_size, cfg.seed, cfg.num_train_steps) == (8, 0, TOTAL),
            "Expected global batch 8, seed 0, 10000 updates.")
    # The local successful full-FT checkpoint is trusted user-owned metadata.
    # Refuse to silently train with a different config or statistics.
    meta = torch.load(BASELINE / "metadata.pt", map_location="cpu", weights_only=False)
    require(meta["global_step"] == TOTAL, "Baseline checkpoint step mismatch.")
    old = meta["config"]
    current = dataclasses.asdict(cfg)
    for key in ("batch_size", "seed", "num_train_steps", "pytorch_weight_path",
                "pytorch_training_precision", "lr_schedule", "optimizer", "data"):
        require(old.get(key) == current.get(key), f"Baseline config mismatch for {key}: {old.get(key)!r} != {current.get(key)!r}")
    for key in ("pi05", "action_dim", "action_horizon", "max_token_len",
                "discrete_state_input", "paligemma_variant", "action_expert_variant"):
        require(old["model"].get(key) == current["model"].get(key), f"Baseline model mismatch for {key}")
    stats = validate_stats(BASELINE / "assets" / DATASET_ID)
    active_stats = validate_stats(cfg.assets_dirs / DATASET_ID)
    for k in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            np.testing.assert_array_equal(getattr(stats[k], field), getattr(active_stats[k], field),
                                          err_msg=f"Baseline vs active stats: {k}.{field}")
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(
        cfg.model, dtype=cfg.pytorch_training_precision, pytorch_compile_mode=None))
    return cfg, stats


def action_windows(cfg, stats):
    root = Path(os.environ["HF_LEROBOT_HOME"]) / DATASET_ID
    return ActionWindows(root, stats, cfg.model.action_horizon, cfg.model.action_dim)


def check_data(cfg, stats):
    sap = action_windows(cfg, stats)
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    require(dc.use_quantile_norm, "Expected quantile normalization.")
    raw = data_loader.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
    flow = data_loader.transform_dataset(raw, dc)
    require(len(sap) == len(flow) == 23120, "Dataset length mismatch.")
    # The reader is shared with the already smoke-tested action-only data
    # path. Compare its normalized targets to the original OpenPI loader.
    for i in (0, 239, 240, 288, len(sap)//2, len(sap)-1):
        a, valid = sap[i]
        b = np.asarray(flow[i]["actions"], dtype=np.float32)
        np.testing.assert_allclose(a.numpy()[valid.numpy()], b[valid.numpy()], atol=2e-4, rtol=2e-4)
        print(f"[DATA {i}] valid={int(valid.sum())}/50, actions={a.shape}")
    print("[OK] Original Full-FT config and stats; image-free SAP targets match OpenPI.", flush=True)


def load_model(cfg, device, recovery=None):
    model = ActionFirstPi05(cfg.model).to(device)
    weights = (recovery if recovery is not None else Path(cfg.pytorch_weight_path)) / "model.safetensors"
    safetensors.torch.load_model(model, str(weights), strict=True)
    require(all(p.requires_grad for p in model.parameters()),
            "Full-FT must not silently freeze any original parameters.")
    require(not any("prompt" in n for n, _ in model.named_parameters()),
            "This method must not add prompts.")
    action, vlm = parameter_groups(model)
    return model, action, vlm


def schedule(cfg, step):
    warmup, peak = cfg.lr_schedule.warmup_steps, cfg.lr_schedule.peak_lr
    if step < warmup:
        start = peak / (warmup + 1)
        return start + (peak - start) * step / max(warmup, 1)
    p = min(1.0, (step - warmup) / max(1, cfg.lr_schedule.decay_steps - warmup))
    return cfg.lr_schedule.decay_lr + (peak - cfg.lr_schedule.decay_lr) * (1 + math.cos(math.pi * p)) / 2


def checkpoint_path(cfg, args, step=TOTAL):
    return Path(cfg.checkpoint_base_dir) / "priming_fullft" / f"{args.variant}-force-fullft-10000-seed0" / str(step)


def seed_phase(seed, rank):
    random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)


def phase_seed(cfg, phase):
    return cfg.seed + PHASE_SEEDS[phase]


def next_phase(step):
    return {0: "preparation", PREPARATION: "bridge",
            PREPARATION + BRIDGE: "adaptation", TOTAL: "complete"}[step]


def checkpoint_identity(cfg, args, step, world):
    return {
        "recovery_version": RECOVERY_VERSION,
        "method": "action_first_fullft", "variant": args.variant,
        "global_step": step, "next_phase": next_phase(step),
        "force_aware": True, "state_dim": 10, "dataset": DATASET_ID,
        "seed": cfg.seed, "batch_size": cfg.batch_size, "world_size": world,
        "action_horizon": 50, "action_dim": 32, "physical_action_dim": 8,
        "stage_steps": [PREPARATION, BRIDGE, ADAPT],
        "stage1_objective": "sap" if args.variant == "priming" else "conditional_flow",
        "stage1_update_scope": "action_side_only",
        "stage2_stage3_update_scope": "all_original_parameters",
        "transition": "reset_restart", "transition_step": PREPARATION + BRIDGE,
        "cpc": False, "prompt_parameters": 0,
        "base_weights": str(Path(cfg.pytorch_weight_path).resolve()),
        "reference_fullft_checkpoint": str(BASELINE),
        "lr_schedule": dataclasses.asdict(cfg.lr_schedule),
        "optimizer": dataclasses.asdict(cfg.optimizer),
        "adamw_foreach": False,
        "phase_seeds": [phase_seed(cfg, i) for i in range(3)],
    }


def validate_recovery(cfg, stats, args, step, world):
    path = checkpoint_path(cfg, args, step)
    manifest = json.loads((path / "action_first.json").read_text())
    for key, value in checkpoint_identity(cfg, args, step, world).items():
        require(manifest.get(key) == value,
                f"Recovery mismatch at {path}: {key}={manifest.get(key)!r}; expected {value!r}")
    require((path / "model.safetensors").is_file() and (path / "metadata.pt").is_file(),
            f"Incomplete checkpoint: {path}")
    if step == PREPARATION:
        require(manifest.get("optimizer_saved") is True and (path / "optimizer.pt").is_file(),
                f"Missing preparation AdamW state: {path}")
    saved_stats = validate_stats(path / "assets" / DATASET_ID)
    for key in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            np.testing.assert_array_equal(getattr(saved_stats[key], field), getattr(stats[key], field),
                                          err_msg=f"Recovery normalization mismatch: {key}.{field}")
    return path, manifest


def select_recovery(cfg, stats, args, world):
    existing = [s for s in BOUNDARIES if checkpoint_path(cfg, args, s).exists()]
    # A crashed write is never accepted as a checkpoint, and is never removed
    # automatically. Preserve it for inspection before restarting.
    for s in BOUNDARIES:
        target = checkpoint_path(cfg, args, s)
        tmp = target.with_name("tmp_" + target.name)
        require(not tmp.exists(), f"Incomplete checkpoint write: {tmp}. Inspect and archive it before retrying.")
    if args.resume == "none":
        require(not existing, f"Run already contains checkpoints {existing}; use --resume auto.")
        return 0, None
    if args.resume == "auto":
        if not existing:
            return 0, None
        step = max(existing)
    else:
        step = int(args.resume)
        require(step in existing, f"Requested checkpoint {step} does not exist.")
        require(step == max(existing), f"Later checkpoints exist {existing}; use --resume auto.")
    path, _ = validate_recovery(cfg, stats, args, step, world)
    return step, path


def sap_batches(cfg, stats, world, rank):
    ds = action_windows(cfg, stats)
    sampler = torch.utils.data.DistributedSampler(
        ds, num_replicas=world, rank=rank, shuffle=True,
        seed=cfg.seed, drop_last=True)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=cfg.batch_size // world, sampler=sampler,
        num_workers=0, drop_last=True, pin_memory=True)
    epoch = 0
    while True:
        sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


def flow_batches(cfg, device, world, rank, seed):
    # Preserve OpenPI's actual data transformations, batching and worker
    # settings. Explicitly seed DistributedSampler as the upstream loader
    # otherwise uses seed=0 for every new distributed iterator.
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    ds = data_loader.create_torch_dataset(dc, cfg.model.action_horizon, cfg.model)
    ds = data_loader.transform_dataset(ds, dc)
    sampler = torch.utils.data.DistributedSampler(
        ds, num_replicas=world, rank=rank, shuffle=True, seed=seed, drop_last=True)
    loader = data_loader.TorchDataLoader(
        ds, local_batch_size=cfg.batch_size // world, sampler=sampler,
        num_workers=cfg.num_workers, seed=seed + rank, framework="pytorch")
    # Keep the upstream DataLoaderImpl observation construction. Each phase
    # has a new stream, independent of whether a boundary was resumed.
    for obs, actions in data_loader.DataLoaderImpl(dc, loader):
        obs = jax.tree.map(lambda x: x.to(device), obs)
        yield obs, actions.to(device, dtype=torch.float32)


def save_checkpoint(cfg, stats, args, model, optim, action, vlm, elapsed, world, step):
    require(step in BOUNDARIES, f"Invalid checkpoint boundary: {step}")
    target = checkpoint_path(cfg, args, step)
    tmp = target.with_name("tmp_" + target.name)
    require(not target.exists() and not tmp.exists(), f"Refusing to overwrite {target} or {tmp}")
    tmp.mkdir(parents=True)
    print(f"[SAVING] step={step} -> {target}", flush=True)
    # At 2000 the action-side AdamW moments are needed for Bridge. At
    # 2500 all moments are deliberately reset in both resumed and continuous
    # runs. Saving those stale moments would waste substantial disk space.
    save_optimizer = step == PREPARATION or (step == TOTAL and args.save_optimizer)
    safetensors.torch.save_model(model, str(tmp / "model.safetensors"))
    if save_optimizer:
        torch.save(optim.state_dict(), tmp / "optimizer.pt")
    normalize.save(tmp / "assets" / DATASET_ID, stats)
    torch.save({"global_step": step, "config": dataclasses.asdict(cfg),
                "timestamp": time.time()}, tmp / "metadata.pt")
    a = sum(p.numel() for p in action)
    v = sum(p.numel() for p in vlm)
    manifest = {
        **checkpoint_identity(cfg, args, step, world),
        "action_side_parameters": a, "vlm_parameters": v,
        "total_parameters": a+v, "optimizer_saved": save_optimizer,
        "wall_time_s_this_invocation": elapsed,
    }
    (tmp / "action_first.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # Atomic publication: a failed write leaves only tmp_<step>.
    tmp.rename(target)
    print(f"[SAVED] {target}", flush=True)


def train(cfg, stats, args, smoke=False):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    require(torch.cuda.is_available(), "CUDA required.")
    require(cfg.batch_size % world == 0, "Global batch must divide by world size.")
    # Same world size on both new experiments and on every recovery.
    require(world == 2, "This run is configured for two A100s (GPU2,3), global batch=8.")
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl")
    try:
        seed_phase(cfg.seed, rank)
        # Two steps per phase exercise both first-step AdamW allocations and
        # subsequent updates with existing optimizer moments.
        stage_steps = (2, 2, 2) if smoke else (PREPARATION, BRIDGE, ADAPT)
        prepare, bridge, adapt = stage_steps
        total = sum(stage_steps)
        transition_at = prepare + bridge
        resume_step, recovery = (0, None) if smoke else select_recovery(cfg, stats, args, world)
        if resume_step == TOTAL:
            if rank == 0:
                print(f"[ALREADY COMPLETE] {recovery}", flush=True)
            return
        if rank == 0 and recovery is not None:
            print(f"[RESUME] {recovery}; next={next_phase(resume_step)}", flush=True)
        model, action_params, vlm_params = load_model(cfg, device, recovery)
        a = sum(p.numel() for p in action_params)
        v = sum(p.numel() for p in vlm_params)
        model.train()
        model.gradient_checkpointing_enable()
        # Keep original parameter registration stable across all phases.
        # During SAP the VLM is absent from the graph; matched conditional
        # preparation discards its gradients before the optimizer.
        wrapper = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local], find_unused_parameters=True,
            gradient_as_bucket_view=True, broadcast_buffers=False,
        ) if world > 1 else model
        optim = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr_schedule.peak_lr,
            betas=(cfg.optimizer.b1, cfg.optimizer.b2),
            eps=cfg.optimizer.eps, weight_decay=cfg.optimizer.weight_decay,
            foreach=False,
        )
        if resume_step == PREPARATION:
            # CPU load first; load_state_dict places moments on the respective
            # CUDA parameters. Preserve the pre-Bridge AdamW step counters.
            saved_optim = torch.load(recovery / "optimizer.pt", map_location="cpu", weights_only=True)
            optim.load_state_dict(saved_optim)
            del saved_optim
            require(len(optim.state) > 0 and all(p not in optim.state for p in vlm_params),
                    "Preparation optimizer must contain action-side state only.")
            require(all(g.get("foreach") is False for g in optim.param_groups),
                    "Optimizer foreach mismatch.")
        print(f"[RANK {rank}] original_parameters={a+v:,}; action_side={a:,}; "
              f"vlm={v:,}; prompt_parameters=0; stage_steps={stage_steps}; "
              f"local_batch={cfg.batch_size//world}", flush=True)
        start = time.monotonic()
        step = resume_step
        clip = cfg.optimizer.clip_gradient_norm
        def save_boundary():
            if smoke:
                return
            if world > 1:
                dist.barrier()
            if rank == 0:
                save_checkpoint(cfg, stats, args, model, optim, action_params, vlm_params,
                                time.monotonic() - start, world, step)
            if world > 1:
                dist.barrier()
        # Same baseline clipping threshold in all phases for both variants.
        # No CPC or relative-update constraints.
        def update(obs, actions, valid, objective, stage, freeze):
            nonlocal step
            optim.zero_grad(set_to_none=True)
            lr_step = step if step < transition_at else step - transition_at
            lr = schedule(cfg, lr_step)
            for group in optim.param_groups:
                group["lr"] = lr
            if objective == "sap":
                loss = wrapper(None, actions, objective="sap", valid=valid)
            else:
                loss = wrapper(obs, actions).mean()
            require(bool(torch.isfinite(loss)), f"Nonfinite loss at {step}")
            loss.backward()
            if freeze:
                freeze_vlm_update(vlm_params, action_only_objective=(objective == "sap"))
            active = action_params if freeze else action_params + vlm_params
            if smoke or step in (0, prepare, transition_at):
                require(any(p.grad is not None for p in action_params), "No action-side gradients.")
                require(freeze or any(p.grad is not None for p in vlm_params), "No VLM gradients in full FT.")
                require(not freeze or all(p.grad is None for p in vlm_params), "VLM update not frozen.")
            grad_norm = torch.nn.utils.clip_grad_norm_(active, clip if clip > 0 else float("inf"),
                                                        error_if_nonfinite=True)
            optim.step()
            optim.zero_grad(set_to_none=True)
            if freeze and (smoke or step == 0):
                require(all(p not in optim.state for p in vlm_params),
                        "VLM optimizer moments created during frozen preparation.")
            step += 1
            if rank == 0 and (smoke or step == 1 or step % 100 == 0 or
                              step in (prepare, prepare+1, transition_at, transition_at+1, total)):
                print(f"[{stage}] {step}/{total} loss={loss.item():.6f} "
                      f"lr={lr:.3g} grad_norm={float(grad_norm):.4f} "
                      f"peak_GiB={torch.cuda.max_memory_allocated(device)/2**30:.2f}", flush=True)
            if smoke or step in (1, prepare, prepare+1, transition_at, transition_at+1, total) or step % 100 == 0:
                free, capacity = torch.cuda.mem_get_info(device)
                print(f"[MEMORY] rank={rank} stage={stage} step={step} "
                      f"peak_allocated_GiB={torch.cuda.max_memory_allocated(device)/2**30:.2f} "
                      f"peak_reserved_GiB={torch.cuda.max_memory_reserved(device)/2**30:.2f} "
                      f"device_free_GiB={free/2**30:.2f} "
                      f"device_total_GiB={capacity/2**30:.2f}", flush=True)

        # Stage I: matched conditional preparation vs image-free SAP.
        if step == 0:
            seed_phase(phase_seed(cfg, 0), rank)
            if args.variant == "priming":
                batches = sap_batches(cfg, stats, world, rank)
                for _ in range(prepare):
                    actions, valid = next(batches)
                    update(None, actions.to(device), valid.to(device), "sap", "SAP", True)
            else:
                batches = flow_batches(cfg, device, world, rank, phase_seed(cfg, 0))
                for _ in range(prepare):
                    obs, actions = next(batches)
                    update(obs, actions, None, "flow", "MATCHED_CONDITIONAL_PREP", True)
            batches.close()
            del batches, actions
            require(step == prepare, "Wrong preparation boundary.")
            save_boundary()
        # Restart both phase RNG and input stream identically on normal
        # execution and recovery. This deliberately uses a new data stream
        # for Adaptation instead of carrying the Bridge iterator across it.
        if step == prepare:
            torch.cuda.empty_cache()
            seed_phase(phase_seed(cfg, 1), rank)
            if rank == 0:
                print(f"[BRIDGE START] step={step}: all original parameters eligible for update", flush=True)
            batches = flow_batches(cfg, device, world, rank, phase_seed(cfg, 1))
            for _ in range(bridge):
                obs, actions = next(batches)
                update(obs, actions, None, "flow", "BRIDGE", False)
            batches.close()
            del batches
            require(step == transition_at, "Wrong bridge boundary.")
            optim.state.clear()
            optim.zero_grad(set_to_none=True)
            save_boundary()
        require(step == transition_at, "Expected Adaptation boundary.")
        optim.state.clear()
        torch.cuda.empty_cache()
        seed_phase(phase_seed(cfg, 2), rank)
        if rank == 0:
            print(f"[TRANSITION] step={step}: AdamW reset + LR restart", flush=True)
        batches = flow_batches(cfg, device, world, rank, phase_seed(cfg, 2))
        for _ in range(adapt):
            obs, actions = next(batches)
            update(obs, actions, None, "flow", "ADAPT", False)
        batches.close()
        require(step == total, "Wrong total update count.")
        if smoke:
            # Verify the inherited ORIGINAL cached inference path.
            model.eval()
            model.gradient_checkpointing_disable()
            obs = jax.tree.map(lambda x: x.to(device), obs)
            with torch.no_grad():
                pred = model.sample_actions(device, obs, num_steps=2)
            require(pred.shape == actions.shape and bool(torch.isfinite(pred).all()), "Cached inference failed.")
            if rank == 0:
                print("[OK] Full-FT stage updates, frozen preparation, optimizer transition, original inference.", flush=True)
        else:
            save_boundary()
        if world > 1:
            dist.barrier()
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


def serve(cfg, args):
    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server

    target = Path(args.checkpoint) if args.checkpoint else checkpoint_path(cfg, args)
    manifest = json.loads((target / "action_first.json").read_text())
    expected = {
        "method": "action_first_fullft", "variant": args.variant,
        "force_aware": True, "state_dim": 10, "global_step": TOTAL,
        "dataset": DATASET_ID, "stage_steps": [PREPARATION, BRIDGE, ADAPT],
        "stage1_objective": "sap" if args.variant == "priming" else "conditional_flow",
        "transition": "reset_restart", "cpc": False, "prompt_parameters": 0,
    }
    for key, value in expected.items():
        require(manifest.get(key) == value, f"Wrong checkpoint: {key}={manifest.get(key)!r} expected {value!r}")
    stats = validate_stats(target / "assets" / DATASET_ID)
    torch.manual_seed(args.serve_seed)
    # Stock OpenPI loads the whole model; no custom inference class needed.
    policy = policy_config.create_trained_policy(cfg, target, norm_stats=stats, pytorch_device=args.device)
    metadata = {**dict(policy.metadata), **manifest, "checkpoint": str(target.resolve())}
    websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host="127.0.0.1", port=args.port, metadata=metadata,
    ).serve_forever()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("check", "smoke", "train", "serve"))
    p.add_argument("--variant", choices=VARIANTS, default="priming")
    p.add_argument("--resume", choices=("none", "auto", "2000", "2500"), default="auto",
                   help="Resume from latest completed boundary or the specified boundary; none refuses existing runs.")
    p.add_argument("--save-optimizer", action="store_true",
                   help="Also save final AdamW state (large). Step 2000 always saves AdamW state.")
    p.add_argument("--checkpoint")
    p.add_argument("--port", type=int, default=8008)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--serve-seed", type=int, default=2000)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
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
