# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compare four live WholeBody controllers on three validated pre-contact layouts."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import wb_b as baseline
import wb_c_noise as paired
import wb_replay_sim as sim
from prepare_joint_data import read_jsonl, require, write_json
from wb_b import PROMPT, SEEDS, TAKES
from wb_b_plans import CHUNK, HZ, STRIDE
from wb_c_metrics import report
from wb_c_plans import BLEND_WEIGHTS, VARIANTS, make_block

N_RUNS = len(SEEDS) * len(VARIANTS)
N_REQUESTS = N_RUNS * len(TAKES)


def _trial(
    env: Any,
    app: Any,
    semantics: str,
    client: Any,
    tag: dict,
    initial_obs: dict,
    start: dict,
    trace: csv.DictWriter,
    requests: TextIO,
    records: list,
) -> dict:
    """Reset block history at the start of every trial, including between variants of one seed."""
    import torch

    from ambench_learn.policies.pi.eval_utils import build_openpi_example, expand_policy_actions

    predictions, linear_blocks = [], []

    def plan(step: int, live_obs: dict | None) -> np.ndarray:
        chunk = len(predictions)
        require(step == chunk * CHUNK * STRIDE and chunk < len(TAKES), "Unexpected action request")
        obs = initial_obs if chunk == 0 else live_obs
        require(obs is not None, "Expected the last observation of the previous action block")
        example = build_openpi_example(
            obs, env, env_index=0, action_semantics=semantics, prompt=PROMPT, flight_aware=True, wholebody=True
        )
        noise = paired.draw_noise(tag["seed"], chunk)
        reply = client.infer({**example, paired.NOISE_KEY: noise})
        require(
            reply.get(paired.ACK_KEY) == paired.digest(noise), "Missing or mismatched C sampling-noise acknowledgement"
        )
        pred = np.asarray(reply["actions"], dtype=np.float32).copy()
        baseline._check_prediction(pred)
        expanded = expand_policy_actions(
            pred, env, action_semantics=semantics, n_action_steps=CHUNK, action_execution_stride=STRIDE, env_index=0
        )
        linear = torch.stack(list(expanded)).cpu().numpy().copy()
        previous = predictions[-1] if predictions else None
        block = make_block(tag["variant"], pred, linear, previous)
        take = TAKES[chunk]
        require(np.array_equal(linear[:, 3:], block[:, 3:]), "Non-position channels changed")
        gap = None if previous is None else float(np.linalg.norm(previous[CHUNK, :3] - pred[0, :3]) * 1000)
        row = dict(
            **tag,
            request=len(records),
            chunk=chunk,
            after_steps=step,
            targets=take,
            noise_sha256=reply[paired.ACK_KEY],
            image_sha256=paired.digest(example["am_bench/ee_image"]),
            first_xyz_gap_mm=gap,
            first_xyz_correction_mm=float(np.linalg.norm(pred[0, :3] - block[STRIDE - 1, :3]) * 1000),
            observation={
                key: val.tolist()
                for key, val in example.items()
                if key.startswith("am_bench/") and not key.endswith("_image")
            },
        )
        requests.write(json.dumps(row, allow_nan=False) + "\n")
        requests.flush()
        predictions.append(pred)
        linear_blocks.append(linear)
        records.append((pred, linear, noise))
        print(f"[C] {tag['variant']} seed={tag['seed']} t={step/HZ:.2f}s call={len(records)}/{N_REQUESTS}", flush=True)
        return block[: take * STRIDE]

    stats = sim._run(env, app, start, plan, tag, trace)
    # The reference expansion must match the raw model output even in C3.
    baseline.check_frozen(np.stack(predictions), np.concatenate(linear_blocks)[: sim.STEPS])
    return stats


def verify(output: Path) -> None:
    """Reconstruct each issued block using only its request and the preceding request of that trial."""
    calls = read_jsonl(output / "requests.jsonl")
    require(len(calls) == N_REQUESTS, "Incomplete policy request log")
    with np.load(output / "predictions.npz", allow_pickle=False) as saved:
        raw, linear, noise = saved["predictions"], saved["linear"], saved["noise"]
    require(
        raw.shape == (N_REQUESTS, 50, 12)
        and linear.shape == (N_REQUESTS, CHUNK * STRIDE, 12)
        and noise.shape == (N_REQUESTS, *paired.NOISE_SHAPE),
        "Unexpected online capture dimensions",
    )
    with (output / "trace.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        idx = 0
        for ep, seed in enumerate(SEEDS):
            first = idx
            for v in VARIANTS:
                prev = None
                last_step = None
                for chunk, take in enumerate(TAKES):
                    row = calls[idx]
                    expected = dict(
                        episode=ep,
                        seed=seed,
                        variant=v,
                        request=idx,
                        chunk=chunk,
                        after_steps=chunk * CHUNK * STRIDE,
                        targets=take,
                    )
                    require(all(row[k] == value for k, value in expected.items()), "Wrong request order or timing")
                    if chunk:
                        # Use this variant's own last measured state, never the first
                        # observation of a block or a state from a different run.
                        for field in (
                            "base_pos",
                            "base_quat",
                            "base_lin_vel",
                            "base_ang_vel",
                            "arm_joint_pos",
                            "gripper_width",
                            "ee_pos",
                            "ee_quat",
                        ):
                            obs = np.asarray(row["observation"]["am_bench/" + field], dtype=np.float32)
                            logged_obs = np.asarray(
                                [float(last_step[f"{field}_{k}"]) for k in range(obs.size)], dtype=np.float32
                            )
                            require(np.array_equal(obs, logged_obs), f"Stale {field} at call {idx}")
                    require(
                        paired.digest(noise[idx]) == row["noise_sha256"]
                        and np.array_equal(noise[idx], noise[first + chunk]),
                        "Unpaired inference noise",
                    )
                    ref = make_block(v, raw[idx], linear[idx], prev)[: take * STRIDE]
                    logged = []
                    for i in range(len(ref)):
                        step = next(reader, None)
                        require(
                            step is not None
                            and (int(step["episode"]), int(step["seed"]), step["variant"], int(step["step"]))
                            == (ep, seed, v, row["after_steps"] + i + 1),
                            "Missing or misplaced control step",
                        )
                        logged.append([float(step[f"cmd_{k}"]) for k in range(12)])
                        last_step = step
                    require(
                        np.array_equal(np.asarray(logged, dtype=np.float32), ref), f"Unexpected commands at call {idx}"
                    )
                    if chunk == 0 and v != "C0":
                        diff = np.linalg.norm(raw[idx, :CHUNK, :3] - raw[first, :CHUNK, :3], axis=-1)
                        same_image = row["image_sha256"] == calls[first]["image_sha256"]
                        print(
                            f"[initial vs C0] seed={seed} {v} image_equal={same_image} max_target_mm={diff.max()*1000:.3f}"
                        )
                    prev = raw[idx]
                    idx += 1
        require(next(reader, None) is None, "Unexpected extra commands")
    require(
        len({r["noise_sha256"] for r in calls}) == len(SEEDS) * len(TAKES),
        "Expected independent noise per scene and call",
    )
    print(f"PAIRED_REQUESTS_OK={idx}", flush=True)


def compare(env: Any, app: Any, args: argparse.Namespace) -> None:
    import torch
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    from ambench_learn.data.action_semantics import BASE_JOINT_ABSOLUTE, resolve_eval_action_semantics

    output = args.output_dir
    semantics = resolve_eval_action_semantics(env)
    require(
        semantics == BASE_JOINT_ABSOLUTE
        and env.num_envs == 1
        and env.action_space.shape[-1] == 12
        and np.isclose(env.dt, 1 / HZ),
        "Expected one 120 Hz WholeBody environment",
    )
    client = WebsocketClientPolicy(host="127.0.0.1", port=18006)
    server = client.get_server_metadata()
    baseline.check_server(server, args.expected_checkpoint)
    require(
        server.get("paired_noise_protocol") == paired.PROTOCOL,
        "Expected the dedicated serve-c server on A100 port 8006",
    )
    print(f"[policy] {server['checkpoint']} | paired C inference", flush=True)
    manifest = dict(
        schema=1,
        server=server,
        seeds=SEEDS,
        variants=VARIANTS,
        prompt=PROMPT,
        hz=HZ,
        stride=STRIDE,
        targets=TAKES,
        blend_old_weights=BLEND_WEIGHTS,
        noise_key=["serve_seed", "seed", "chunk"],
        noise_shape=paired.NOISE_SHAPE,
        layouts=[],
        status="running",
    )
    write_json(output / "manifest.json", manifest)
    summaries, records = [], []
    with torch.inference_mode(), (output / "trace.csv").open("x", newline="") as stream, (
        output / "requests.jsonl"
    ).open("x") as req:
        writer = csv.DictWriter(stream, fieldnames=[])
        for ep, seed in enumerate(SEEDS):
            reference = None
            for v in VARIANTS:
                tag = dict(episode=ep, seed=seed, variant=v)
                obs, log = baseline._reset(env, app, semantics, output, len(summaries), seed)
                if reference is None:
                    scene = baseline._scene(env, log)
                    manifest["layouts"].append(dict(seed=seed, scene=scene))
                start = sim._state(obs)
                sim._check_start(env, output, scene, start, reference)
                if reference is None:
                    reference = start
                summaries.append(_trial(env, app, semantics, client, tag, obs, start, writer, req, records))
                stream.flush()
    with (output / "summary.csv").open("x", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(summaries[0]))
        table.writeheader()
        table.writerows(summaries)
    preds, linear, noise = map(np.stack, zip(*records, strict=True))
    np.savez_compressed(output / "predictions.npz", predictions=preds, linear=linear, noise=noise)
    verify(output)
    report(output)
    manifest.update(status="completed", rollouts=len(summaries), requests=len(records))
    write_json(output / "manifest.json", manifest)


def main() -> None:
    os.environ.update(
        JAX_PLATFORMS="cpu",
        AMBENCH_GRIPPER_CONTACTS="1",
        AMBENCH_LEMON_CONTACT_MODEL="compliant",
        AMBENCH_LEMON_CONTACT_STIFFNESS="2000",
        AMBENCH_LEMON_CONTACT_DAMPING="10",
    )
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-checkpoint", required=True)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    require(all(p.name == "run.log" for p in args.output_dir.iterdir()), "Use a new output directory")
    args.enable_cameras = True
    launcher = AppLauncher(args, multi_gpu=False)
    app, env = launcher.app, None
    try:
        env = sim._environment(args.device)
        compare(env, app, args)
        print(f"WB_C_OK={N_RUNS}", flush=True)
    except Exception as exc:
        print(f"WB_C_FAILED={exc} RESULT_DIR={args.output_dir}", flush=True)
        raise
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            app.close()


if __name__ == "__main__":
    main()
