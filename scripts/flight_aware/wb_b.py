# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Capture one 3 s closed-loop WholeBody run per layout, then replay B0-B3 without inference."""

from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import wb_replay_sim as sim
from prepare_joint_data import file_digest, read_json, read_jsonl, require, write_json
from wb_b_metrics import report
from wb_b_plans import CHUNK, HZ, STRIDE, VARIANTS, make_plans
from wb_replay import DATASET

# Same stable layouts as the first three expert replays. No demonstration files required.
SEEDS = (93000, 93001, 93002)
PROMPT = "pick the yellow lemon and place it in the bin"
HORIZON = 50
TAKES = (CHUNK, CHUNK, 10)
PROTOCOL = dict(
    schema=1, seeds=list(SEEDS), prompt=PROMPT, hz=HZ, stride=STRIDE, horizon=HORIZON, executed_targets=list(TAKES)
)


def check_server(metadata: dict, checkpoint: str) -> None:
    """Reject a stale tunnel to another policy before applying any model command."""
    from ambench_learn.policies.pi.eval_utils import validate_openpi_state_metadata

    validate_openpi_state_metadata(metadata, wholebody=True, flight_aware=True)
    for key, expected in {"checkpoint": checkpoint.rstrip("/"), "dataset_id": DATASET, "serve_seed": 2000}.items():
        require(metadata.get(key) == expected, f"Expected {key}={expected!r}, got {metadata.get(key)!r}")


def _check_prediction(chunk: np.ndarray) -> None:
    require(chunk.shape == (HORIZON, 12) and np.isfinite(chunk).all(), "Expected finite (50, 12) policy output")
    require((np.linalg.norm(chunk[:, 3:7], axis=1) > 1e-6).all(), "Invalid policy quaternion")


def check_frozen(predictions: np.ndarray, linear: np.ndarray) -> None:
    """Check that the absolute server outputs survived expansion including both replans."""
    require(predictions.shape == (len(TAKES), HORIZON, 12), "Expected three 50-step chunks")
    for chunk in predictions:
        _check_prediction(chunk)
    require(linear.shape == (sim.STEPS, 12) and np.isfinite(linear).all(), "Expected 360 finite commands")
    require(predictions.dtype == linear.dtype == np.float32, "Expected float32 capture")
    goals = np.concatenate([chunk[:n] for chunk, n in zip(predictions, TAKES, strict=True)])
    goals[:, 3:7] /= np.linalg.norm(goals[:, 3:7], axis=1, keepdims=True)
    endpoints = linear[STRIDE - 1 :: STRIDE]
    flip = np.sum(goals[:, 3:7] * endpoints[:, 3:7], axis=1) < 0
    goals[flip, 3:7] *= -1
    require(np.allclose(goals, endpoints, atol=2e-6, rtol=0), "Captured 20 Hz endpoints disagree with model outputs")


def _reset(env: Any, app: Any, semantics: str, output: Path, index: int, seed: int) -> tuple[dict, dict]:
    from ambench_learn.eval.common import EvalBatch
    from ambench_learn.eval.lemon_initialization import validated_reset

    batch = EvalBatch(start=index, stop=index + 1, seed=seed)
    obs = validated_reset(env, app, semantics, batch, output)
    log = read_jsonl(output / "initialization.jsonl")[-1]
    require(log["seed"] == seed and log["rollout_idx"] == index and log["accepted"], "Unexpected reset log")
    return obs, log


def _scene(env: Any, log: dict) -> dict:
    layout = np.asarray(log["layout_xyz_m"]) - env.scene.env_origins[0].cpu().numpy()
    hold = env.actions[0].cpu().tolist()
    return dict(
        lemon_pos=layout[0].tolist(),
        container_pos=layout[1].tolist(),
        lime_positions=layout[2:].tolist(),
        base_pos=hold[:3],
        base_quat=hold[3:7],
        arm_joint_pos=hold[7:11],
    )


def capture_one(env: Any, app: Any, semantics: str, client: Any, obs: dict, seed: int) -> dict[str, np.ndarray]:
    """Execute the unmodified evaluation pipeline. Save all predictions and the commands actually requested."""
    import torch

    from ambench_learn.policies.pi.eval_utils import build_openpi_example, expand_policy_actions

    predictions, linear, measured = [], [], []
    for take in TAKES:
        example = build_openpi_example(
            obs, env, env_index=0, action_semantics=semantics, prompt=PROMPT, flight_aware=True, wholebody=True
        )
        # OpenPI's output transform has already converted relative predictions into absolute targets.
        chunk = np.asarray(client.infer(example)["actions"], dtype=np.float32).copy()
        _check_prediction(chunk)
        predictions.append(chunk)
        expanded = expand_policy_actions(
            chunk, env, action_semantics=semantics, n_action_steps=CHUNK, action_execution_stride=STRIDE, env_index=0
        )
        block = torch.stack(list(expanded))[: take * STRIDE]
        require(block.shape == (take * STRIDE, 12) and bool(torch.isfinite(block).all()), "Invalid expanded targets")
        linear.append(block.cpu().numpy().copy())
        for action in block:
            if not app.is_running() or app.is_exiting() or env.sim.is_stopped():
                raise RuntimeError("Simulation stopped during capture")
            obs, _, terminated, truncated, info = env.step(action[None])
            diag = info["task_diagnostics"]
            forces = diag["gripper_contact_force_n"][0]
            if (
                bool((terminated | truncated)[0])
                or not bool(diag["pose_valid"][0])
                or not bool(torch.isfinite(forces).all())
                or float(forces.max()) > 0.05
            ):
                raise RuntimeError(
                    f"Invalid, terminal or contact step during capture: seed={seed} step={len(measured)+1}"
                )
            state = obs["policy"][0]
            measured.append(torch.cat((state["base_pos"], state["ee_pos"])).clone())
        print(f"[capture] seed={seed} chunk={len(predictions)} targets={take} steps={len(measured)}", flush=True)
    result = dict(
        predictions=np.stack(predictions), linear=np.concatenate(linear), positions=torch.stack(measured).cpu().numpy()
    )
    check_frozen(result["predictions"], result["linear"])
    require(np.isfinite(result["positions"]).all(), "Nonfinite measured capture")
    return result


def _capture(env: Any, app: Any, semantics: str, output: Path, checkpoint: str) -> None:
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    client = WebsocketClientPolicy(host="127.0.0.1", port=18005)
    server = client.get_server_metadata()
    check_server(server, checkpoint)
    print(f"[policy] {server['checkpoint']} | 25D -> 12D | {server['dataset_id']}", flush=True)
    cases = []
    for ep, seed in enumerate(SEEDS):
        obs, log = _reset(env, app, semantics, output, ep, seed)
        scene, start = _scene(env, log), sim._state(obs)
        sim._check_start(env, output, scene, start, None)
        data = capture_one(env, app, semantics, client, obs, seed)
        path = output / f"frozen-{seed}.npz"
        np.savez_compressed(path, **data)
        cases.append(
            dict(seed=seed, scene=scene, reference={k: v.tolist() for k, v in start.items()}, digest=file_digest(path))
        )
    write_json(output / "capture.json", dict(protocol=PROTOCOL, server=server, cases=cases))
    print(f"CAPTURE_OK={len(cases)} MODEL_CALLS={len(cases)*len(TAKES)}", flush=True)


def load_cases(source: Path, output: Path) -> list[tuple[dict, dict, np.ndarray]]:
    """Re-read frozen data even on the first run so live and offline replays use identical inputs."""
    manifest = read_json(source / "capture.json")
    require(manifest["protocol"] == PROTOCOL, "Incompatible capture protocol")
    require([c["seed"] for c in manifest["cases"]] == list(SEEDS), "Missing, duplicate or reordered seeds")
    server = manifest["server"]
    check_server(server, server["checkpoint"])
    result = []
    for case in manifest["cases"]:
        path = source / f"frozen-{case['seed']}.npz"
        if source != output:
            path = Path(shutil.copyfile(path, output / path.name))
        require(file_digest(path) == case["digest"], f"Capture digest mismatch: {path}")
        with np.load(path, allow_pickle=False) as data:
            predictions, linear, positions = data["predictions"], data["linear"], data["positions"]
        check_frozen(predictions, linear)
        require(positions.shape == (sim.STEPS, 6) and np.isfinite(positions).all(), "Invalid measured positions")
        result.append((case, make_plans(linear), positions))
    if source != output:
        write_json(output / "capture.json", manifest)
    return result


def _replay_drift(output: Path, cases: list) -> None:
    """Report observed physical repeatability separately from exact agreement of the setpoints."""
    actual = {case["seed"]: [] for case, _, _ in cases}
    fields = [f"{key}_{i}" for key in ("base_pos", "ee_pos") for i in range(3)]
    with (output / "trace.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["variant"] == "B0":
                actual[int(row["seed"])].append([float(row[k]) for k in fields])
    for case, _, captured in cases:
        diff = np.asarray(actual[case["seed"]], dtype=np.float32) - captured
        base, ee = np.linalg.norm(diff.reshape(sim.STEPS, 2, 3), axis=2).max(axis=0) * 1000
        print(f"[B0 vs capture] seed={case['seed']} max_base_mm={base:.4f} max_ee_mm={ee:.4f}")


def replay(env: Any, app: Any, semantics: str, output: Path, cases: list) -> None:
    """All four arms reset from the same scene, use the same PID and never call the policy."""
    summaries = []
    with (output / "trace.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[])
        for ep, (case, plans, _) in enumerate(cases):
            for variant in VARIANTS:
                tag = dict(episode=ep, seed=case["seed"], variant=variant)
                print(f"[replay] {tag}", flush=True)
                # Reserve the first three reset IDs for the closed-loop captures.
                obs, _ = _reset(env, app, semantics, output, len(SEEDS) + len(summaries), case["seed"])
                start = sim._state(obs)
                sim._check_start(env, output, case["scene"], start, case["reference"])
                stats = sim._run(env, app, start, plans[variant], tag, writer)
                stream.flush()
                summaries.append(stats)
    with (output / "summary.csv").open("x", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        table.writeheader()
        table.writerows(summaries)
    require(len(summaries) == len(SEEDS) * len(VARIANTS), "Incomplete B replay")
    report(output)
    _replay_drift(output, cases)


def compare(env: Any, app: Any, args: argparse.Namespace) -> None:
    import torch

    from ambench_learn.data.action_semantics import BASE_JOINT_ABSOLUTE, resolve_eval_action_semantics

    semantics = resolve_eval_action_semantics(env)
    require(
        semantics == BASE_JOINT_ABSOLUTE
        and env.action_space.shape[-1] == 12
        and env.num_envs == 1
        and np.isclose(env.dt, 1 / HZ),
        "Expected one 120 Hz WholeBody environment",
    )
    output = args.output_dir
    with torch.inference_mode():
        if args.from_capture is None:
            _capture(env, app, semantics, output, args.expected_checkpoint)
        cases = load_cases(args.from_capture or output, output)
        replay(env, app, semantics, output, cases)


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
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--expected-checkpoint")
    mode.add_argument("--from-capture", type=Path)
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
        print(f"WB_B_OK={len(SEEDS) * len(VARIANTS)}", flush=True)
    except Exception as exc:
        print(f"WB_B_FAILED={exc} RESULT_DIR={args.output_dir}", flush=True)
        raise
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            app.close()


if __name__ == "__main__":
    main()
