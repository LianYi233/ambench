#!/usr/bin/env python3
"""4090: resume the matched 30-rollout force-aware Action-first Full-FT evaluations.

Keep one immutable directory per attempt. Count only finalized, unique environment
seeds. Validate the checkpoint before each attempt and on the live eval client.
No A100 checkpoint files are needed on this machine.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path.home() / "AMBench/outputs/eval"
LOGS = Path.home() / "AMBench/logs"
REPO = Path(__file__).resolve().parents[2]
TASK = "LemonHarvesting-Am-FAHexa-Abs-PID-Direct-v0"
PROMPT = "pick the yellow lemon and place it in the bin"
SEEDS = set(range(2000, 2030))
CKPT_ROOT = "/data1/wyn/chkpt/AMBench/priming_fullft"
NETWORK_ERRORS = (
    "ConnectionClosed", "ConnectionResetError", "ConnectionRefusedError",
    "BrokenPipeError", "TimeoutError", "keepalive ping timeout",
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def expected_checkpoint(variant):
    return f"{CKPT_ROOT}/{variant}-force-fullft-10000-seed0/10000"


def validate_model(meta, variant):
    expected = {
        "checkpoint": expected_checkpoint(variant),
        "method": "action_first_fullft",
        "variant": variant, "force_aware": True, "state_dim": 10,
        "global_step": 10000, "cpc": False, "seed": 0,
        "prompt_parameters": 0, "dataset": "am_bench/lemon_compliant80",
        "transition": "reset_restart", "transition_step": 2500,
        "action_horizon": 50, "action_dim": 32, "physical_action_dim": 8,
        "stage_steps": [2000, 500, 7500],
        "stage1_objective": "sap" if variant == "priming" else "conditional_flow",
        "stage1_update_scope": "action_side_only",
        "stage2_stage3_update_scope": "all_original_parameters",
        "world_size": 2, "batch_size": 8,
        "total_parameters": 3616757520,
    }
    for key, value in expected.items():
        actual = meta.get(key)
        if key == "checkpoint":
            actual = str(actual).rstrip("/")
        require(actual == value,
                f"Wrong {variant} model: {key}={actual!r}; expected {value!r}")


def check_server(variant, port):
    from websockets.sync.client import connect
    from openpi_client import msgpack_numpy

    with connect(
        f"ws://127.0.0.1:{port}", compression=None, max_size=None,
        open_timeout=15, close_timeout=3, ping_timeout=None,
    ) as ws:
        meta = msgpack_numpy.unpackb(ws.recv(timeout=30))
        validate_model(meta, variant)
    print(f"[MODEL OK] {meta['checkpoint']}", flush=True)


def prefix(variant):
    return f"pi05-compliant-actionfirst-{variant}-force-fullft-10000-h25"


def collect(variant):
    records = {}
    for folder in sorted(ROOT.glob(prefix(variant) + "-n*-seed*")):
        if not folder.is_dir():
            continue
        path = folder / "eval_summary.json"
        require(path.is_file(), f"Unfinalized attempt: {folder}. Inspect its log; archive it outside the scan path before retrying.")
        data = json.loads(path.read_text())
        meta = data["metadata"]
        validate_model(meta["Server metadata"], variant)
        settings = meta["Eval overrides"]
        require(settings["n_action_steps"] == 25 and settings["policy_target_hz"] == 20,
                f"Wrong action protocol: {path}")
        require(meta["Task"] == TASK and meta["Prompt"] == PROMPT
                and meta["Num envs"] == 1
                and float(meta["Episode length override (s)"]) == 30
                and meta["Force-aware"] is True,
                f"Wrong evaluation protocol: {path}")
        seed = int(meta["Seed"])
        rows = data["rollouts"]
        require(len(rows) <= int(meta["Requested rollouts"]), f"Too many rollouts: {path}")
        for idx, row in enumerate(rows):
            require(int(row["rollout_idx"]) == idx, f"Noncontiguous rollout indices: {path}")
            s = seed + idx
            require(s in SEEDS and s not in records, f"Invalid or duplicate seed: {s}, {path}")
            require(row.get("termination_reason") in {"success", "timeout", "nan_action"},
                    f"Unexpected incomplete rollout: {path}, index {idx}")
            records[s] = {
                **row, "env_seed": s, "source_rollout_idx": idx,
                "source_directory": str(folder), "rollout_idx": s - 2000,
            }
    require(set(records) == set(range(2000, 2000 + len(records))),
            f"Noncontiguous environment seeds for {variant}")
    return records


def report(variant, records):
    rows = [records[s] for s in sorted(records)]
    require(set(records) == SEEDS, f"{variant}: missing seeds {sorted(SEEDS - set(records))}")
    counts = Counter()
    grasp = delivery = success = 0
    for row in rows:
        c = row["criteria"]
        g = bool(c["lemon_grasped_and_detached"])
        d = bool(c["lemon_delivered_released"])
        ok = bool(row["success"])
        grasp += g
        delivery += d
        success += ok
        label = ("SUCCESS" if ok else "BOTH_CRITERIA_BUT_FAILED" if g and d
                 else "DELIVERY_FAIL" if g else "INVALID_GRASP" if d else "GRASP_FAIL")
        counts[label] += 1
    n = len(rows)
    subtask = sum(float(r["subtask_completion"]) for r in rows) / n
    payload = {
        "method": "action_first_fullft", "variant": variant,
        "checkpoint": expected_checkpoint(variant),
        "completed_rollouts": n, "success_count": success,
        "success_rate": success/n, "subtask_completion": subtask,
        "grasp_rate": grasp/n, "delivery_rate": delivery/n,
        "success_after_grasp": success/grasp if grasp else None,
        "failure_counts": dict(counts), "rollouts": rows,
    }
    path = ROOT / (prefix(variant) + "-combined.json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    print(f"\n===== {variant.upper()} =====")
    print(f"Success: {success}/{n} ({100*success/n:.2f}%)")
    print(f"Subtask: {100*subtask:.2f}%")
    print(f"Valid grasp: {grasp}/{n} ({100*grasp/n:.2f}%)")
    print("Failure counts:", dict(counts))
    print(f"Saved: {path}", flush=True)


def evaluate(variant, port):
    no_progress = 0
    while True:
        records = collect(variant)
        completed = len(records)
        if completed == 30:
            report(variant, records)
            return
        check_server(variant, port)
        seed, remaining = 2000 + completed, 30 - completed
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        name = f"{prefix(variant)}-n{remaining}-seed{seed}-retry-{stamp}"
        folder, log = ROOT / name, LOGS / f"{name}.log"
        env = os.environ.copy()
        env.update({
            "AMBENCH_LEMON_CONTACT_MODEL": "compliant",
            "AMBENCH_LEMON_CONTACT_STIFFNESS": "5000",
            "AMBENCH_LEMON_CONTACT_DAMPING": "10",
            "AMBENCH_GRIPPER_CONTACTS": "1",
            "AMBENCH_STRICT_SUCCESS": "1",
            "AMBENCH_STABLE_GRASP_S": "0.3",
            "CUDA_VISIBLE_DEVICES": "0",
            "PYTHONFAULTHANDLER": "1",
        })
        cmd = [
            sys.executable, "-u", "-m", "ambench_learn.policies.pi.eval",
            "--host", "127.0.0.1", "--port", str(port),
            "--expected-checkpoint", expected_checkpoint(variant),
            "--task", TASK, "--prompt", PROMPT,
            "--num-rollouts", str(remaining), "--num-envs", "1",
            "--seed", str(seed), "--episode-length-s", "30",
            "--n-action-steps", "25", "--policy-target-hz", "20",
            "--policy-id", name, "--output-dir", str(folder),
            "--ee-only", "--force-aware", "--save-video",
            "--video-camera-names", "ee_camera", "scene_camera",
            "--headless", "--device", "cuda:0",
            "--kit_args", "--/renderer/multiGpu/enabled=false "
            "--/renderer/multiGpu/autoEnable=false "
            "--/renderer/multiGpu/maxGpuCount=1 --/renderer/activeGpu=0",
        ]
        print(f"[START] {variant}: {completed}/30; seeds {seed}-2029", flush=True)
        print(f"[LOG] {log}", flush=True)
        with log.open("x") as f:
            result = subprocess.run(cmd, env=env, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
        summary = folder / "eval_summary.json"
        require(summary.is_file(), f"No finalized summary. Inspect {log}")
        data = json.loads(summary.read_text())
        current = len(collect(variant))
        print(f"[PROGRESS] {variant}: {current}/30", flush=True)
        if result.returncode or data["status"] != "completed":
            error = str(data.get("error", ""))
            require(any(k in error for k in NETWORK_ERRORS),
                    f"Non-network error; inspect {log}: {error}")
            print(f"[RETRY] {error}", flush=True)
        no_progress = no_progress + 1 if current == completed else 0
        require(no_progress < 3, "Three attempts without progress; inspect logs and connection.")
        time.sleep(3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", nargs="+", choices=["priming", "matched"], default=["priming", "matched"])
    p.add_argument("--priming-port", type=int, default=18008)
    p.add_argument("--matched-port", type=int, default=18009)
    p.add_argument("--check-only", action="store_true", help="Check outstanding models and completed seeds without launching Isaac Sim.")
    args = p.parse_args()
    require(len(set(args.variants)) == len(args.variants), "Do not repeat variants.")
    ROOT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    ports = {"priming": args.priming_port, "matched": args.matched_port}
    # Keep loopback connections out of any configured HTTP(S) proxy.
    for key in ("NO_PROXY", "no_proxy"):
        os.environ[key] = ",".join(filter(None, [os.environ.get(key, ""), "127.0.0.1", "localhost"]))
    with (ROOT / ".priming_fullft_eval.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another action-first full-FT evaluation is already running.") from exc
        # Preflight both outstanding models before investing simulation time.
        for variant in args.variants:
            records = collect(variant)
            print(f"[EXISTING] {variant}: {len(records)}/30", flush=True)
            if len(records) < 30:
                check_server(variant, ports[variant])
        if args.check_only:
            return
        for variant in args.variants:
            evaluate(variant, ports[variant])
        if set(args.variants) == {"priming", "matched"}:
            a, b = collect("priming"), collect("matched")
            require(set(a) == set(b) == SEEDS, "Paired evaluation requires all 30 seeds.")
            counts = Counter((bool(a[s]["success"]), bool(b[s]["success"])) for s in sorted(SEEDS))
            paired = {"both_success": counts[True, True],
                      "priming_only_success": counts[True, False],
                      "matched_only_success": counts[False, True],
                      "both_failed": counts[False, False]}
            path = ROOT / "pi05-compliant-actionfirst-fullft-10000-h25-paired.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(paired, indent=2) + "\n")
            tmp.replace(path)
            print("[PAIRED]", paired, flush=True)
        print("[SUCCESS] Selected evaluations completed.", flush=True)


if __name__ == "__main__":
    main()
