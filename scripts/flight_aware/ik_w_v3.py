# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Run the W comparison with one independently restartable simulator process per (seed, rule)."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import subprocess
import tarfile
import time
from pathlib import Path

import numpy as np
import wb_c_noise as paired
from controlled_delivery import PROTOCOL, SAMPLE_FIELDS, ControlledDelivery
from ik_w import CHECKPOINT, RULES
from ik_w_v3_report import audit_seed, report, validate_trial
from prepare_joint_data import REPO_ROOT, file_digest, json_digest, read_json, require, write_json
from summarize_energy_eval import summarize
from wb_b_plans import HZ, STRIDE

SCRIPTS = Path(__file__).resolve().parent
START = {1: 2290, 5: 2300, 30: 2400}
ARCHIVE = "ik_w_v3_results.tar.gz"
SMALL_FILES = (
    "source_commit.txt",
    "launcher_exit_code.txt",
    "eval_summary.json",
    "energy_summary.json",
    "energy_report.txt",
    "initialization.jsonl",
    "energy_trials.jsonl",
    "ik_weights.csv",
    "initial_ee.npy",
    "release_evidence.npz",
)
EVIDENCE = SMALL_FILES + ("task_diagnostics.jsonl",)
REPORT_FILES = ("manifest.json", "comparison.json", "comparison.csv", "comparison.txt", "image_differences.csv")


def atomic_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(".json.tmp")
    write_json(temp, data)
    temp.replace(path)


def verify_trace(path: Path, trial: dict, variant: str, seed: int) -> None:
    """Recompute online evidence from the actual 120 Hz commands before recording completion."""
    steps = trial["executed_steps"]
    metric = ControlledDelivery()
    columns = {k: [] for k in (*SAMPLE_FIELDS, "controlled_delivery_confirmed", "timestep", "time_s")}
    with (path / "task_diagnostics.jsonl").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, start=1):
            frame = json.loads(line)
            last = i == steps
            require(
                frame["rollout_idx"] == frame["env_index"] == 0
                and frame["timestep"] == i <= steps
                and math.isclose(frame["time_s"], i / HZ, abs_tol=1e-5)
                and frame["terminal"] is last
                and (not last or frame == trial["terminal_task_diagnostics"])
                and frame["task_success"] is (last and trial["success"])
                and frame["battery_depleted"] is (last and not trial["success"]),
                f"Invalid physical sample {i} in {path}",
            )
            for key, values in columns.items():
                values.append(frame[key])
            frame["time_s"] = i / HZ
            require(-1 <= frame["gripper_command"] <= 1, "Invalid applied gripper command")
            delivered = metric.update(frame, frame["gripper_command"])
            require(delivered is frame["controlled_delivery_confirmed"], f"Release mismatch at {path} step {i}")
    require(metric.step == steps and metric.summary() == trial["controlled_delivery"], f"Replay mismatch in {path}")
    with (path / "ik_weights.csv").open(encoding="utf-8", newline="") as stream:
        for start, row in zip(range(0, steps, STRIDE), csv.DictReader(stream), strict=True):
            require(
                int(row["seed"]) == seed
                and row["variant"] == variant
                and int(row["start_step"]) == start
                and int(row["end_step"]) == min(steps, start + STRIDE),
                f"Wrong IK trace in {path}",
            )
    image = np.load(path / "initial_ee.npy", allow_pickle=False)
    require(image.ndim == 3 and paired.digest(image) == trial["ik_w"]["image_sha256"], f"Wrong first image in {path}")
    # Store named numeric arrays only. Keep high-volume simulator telemetry local.
    np.savez_compressed(path / "release_evidence.npz", **columns)


def record(path: Path, manifest: dict, variant: str, seed: int) -> dict:
    """Only seal a complete trial. A depleted battery is a valid outcome too."""
    validate_trial(path, variant, seed, manifest["checkpoint"], manifest["commit"])
    (trial,) = read_json(path / "eval_summary.json")["rollouts"]
    verify_trace(path, trial, variant, seed)
    if not (path / "energy_report.txt").is_file():
        message, ok = summarize(path)
        require(ok, message)
        (path / "energy_report.txt").write_text(message, encoding="utf-8")
    result = dict(
        manifest=json_digest(manifest),
        variant=variant,
        seed=seed,
        success=trial["success"],
        termination_reason=trial["termination_reason"],
        files={name: file_digest(path / name) for name in EVIDENCE},
    )
    atomic_json(path / "done.json", result)
    return result


def completed(path: Path, manifest: dict, variant: str, seed: int) -> dict | None:
    marker = path / "done.json"
    if marker.is_file():
        result = read_json(marker)
        require(
            result["manifest"] == json_digest(manifest)
            and result["variant"] == variant
            and result["seed"] == seed
            and result["files"] == {name: file_digest(path / name) for name in EVIDENCE},
            f"Completed result changed. Inspect {path} before resuming.",
        )
        return result
    # A launcher can finish immediately before the driver is interrupted.
    # Recover a valid zero-exit run without collecting a second outcome.
    code = path / "launcher_exit_code.txt"
    if code.is_file() and code.read_text().strip() == "0":
        return record(path, manifest, variant, seed)
    return None


def status(root: Path, seeds: list[int]) -> None:
    """Read only small progress markers, without contacting the inference service."""
    print(f"RESULT_DIR={root}")
    if (root / "manifest.json").exists():
        require(read_json(root / "manifest.json")["seeds"] == seeds, "Wrong seed count for this results directory")
    total = 0
    for variant in RULES:
        paths = [root / f"seed-{seed}" / variant for seed in seeds]
        done = [read_json(p / "done.json") for p in paths if (p / "done.json").is_file()]
        total += len(done)
        pending = [s for s, p in zip(seeds, paths, strict=True) if not (p / "done.json").is_file()]
        print(f"{variant} 已核验 {len(done)}/{len(seeds)}  成功 {sum(x['success'] for x in done)}  待完成 {pending}")
    print(f"进度 {total}/{len(RULES) * len(seeds)}")
    if total == len(RULES) * len(seeds) and (root / ARCHIVE).is_file():
        print(f"ARCHIVE={root / ARCHIVE}")


def archive(root: Path, seeds: list[int]) -> None:
    """Keep videos and full-resolution time series on the simulation machine."""
    tmp = root / (ARCHIVE + ".tmp")
    with tarfile.open(tmp, "w:gz") as tar:
        for name in REPORT_FILES:
            tar.add(root / name, arcname=name, recursive=False)
        for seed in seeds:
            for v in RULES:
                for name in (*SMALL_FILES, "done.json"):
                    path = root / f"seed-{seed}" / v / name
                    tar.add(path, arcname=str(path.relative_to(root)), recursive=False)
    tmp.replace(root / ARCHIVE)
    print(f"ARCHIVE={root / ARCHIVE}")


def image_report(root: Path, seeds: list[int]) -> None:
    """Bitwise differences are reported separately from physical pairing tolerances."""
    with (root / "image_differences.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "variant", "same_as_W0", "mean_absolute_difference", "max_absolute_difference"])
        for seed in seeds:
            folder = root / f"seed-{seed}"
            reference = np.load(folder / "W0/initial_ee.npy", allow_pickle=False)
            for v in RULES:
                image = np.load(folder / v / "initial_ee.npy", allow_pickle=False)
                require(image.shape == reference.shape and image.dtype == reference.dtype, "Incompatible image formats")
                diff = np.abs(image.astype(float) - reference)
                writer.writerow([seed, v, paired.digest(reference) == paired.digest(image), diff.mean(), diff.max()])


def run(root: Path, manifest: dict, host: str | None, lock_fd: int) -> None:
    seeds, checkpoint, commit = manifest["seeds"], manifest["checkpoint"], manifest["commit"]
    config = root / "manifest.json"
    if not config.exists():
        require(
            all(p.name in (".lock", "manifest.json.tmp") for p in root.iterdir()), f"Unrecognized results in {root}"
        )
        atomic_json(config, manifest)
    require(read_json(config) == manifest, "Run settings or git commit changed. Restore them or set a new IK_W_V3_DIR.")
    ready = False
    count = 0
    for seed in seeds:
        directory = root / f"seed-{seed}"
        directory.mkdir(exist_ok=True)
        for v in RULES:
            path = directory / v
            result = completed(path, manifest, v, seed)
            skipped = result is not None
            if not skipped:
                if not ready:
                    check = [
                        "bash",
                        str(SCRIPTS / "ik_w.sh"),
                        "check",
                        str(len(seeds)),
                        checkpoint.removesuffix(CHECKPOINT),
                    ]
                    subprocess.run(check + ([host] if host else []), check=True)
                    ready = True
                if path.exists():
                    saved = directory / f"interrupted-{v}-{time.time_ns()}"
                    path.rename(saved)
                    print(f"保留未完成的尝试 {saved}")
                print(f"[RUN] {seed} {v}")
                subprocess.run(
                    [
                        "bash",
                        str(SCRIPTS / "reevaluate_energy.sh"),
                        "1",
                        checkpoint,
                        "--ik-w-v3",
                        v,
                        str(path),
                        str(seed),
                    ],
                    check=True,
                    pass_fds=(lock_fd,),
                )
                result = record(path, manifest, v, seed)
            count += 1
            print(
                f"[{'SKIP' if skipped else 'OK'}]"
                f" {count}/{len(seeds)*len(RULES)} {seed} {v} {result['termination_reason']}"
            )
        audit_seed(directory, seed, checkpoint, commit)
        print(f"[PAIRED] {seed}")
    image_report(root, seeds)
    report(root, seeds, checkpoint, commit)
    archive(root, seeds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("controlled", "resume", "status"))
    parser.add_argument("count", type=int, choices=START)
    parser.add_argument("checkpoint_root", nargs="?")
    parser.add_argument("host", nargs="?")
    args = parser.parse_args()
    first = START[args.count]
    seeds = list(range(first, first + args.count))
    root = Path(os.getenv("IK_W_V3_DIR") or REPO_ROOT / "results" / f"ik-w-v3-{args.count}").resolve()
    if args.action == "status":
        return status(root, seeds)
    require(args.checkpoint_root and Path(args.checkpoint_root).is_absolute(), "Expected an absolute checkpoint root")
    require(args.action != "resume" or (root / "manifest.json").is_file(), f"No run to resume at {root}")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    manifest = dict(
        seeds=seeds,
        rules=RULES,
        commit=commit,
        checkpoint=args.checkpoint_root.rstrip("/") + CHECKPOINT,
        protocol=PROTOCOL,
        launch="one_fresh_process_per_seed_and_rule",
        server_seed=2000,
        budget_wh=100,
    )
    root.mkdir(parents=True, exist_ok=True)
    print(f"RESULT_DIR={root}")
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another W evaluation is active in {root}.") from None
        try:
            run(root, manifest, args.host, lock.fileno())
        except subprocess.CalledProcessError as error:
            print(f"启动或仿真中断，退出码 {error.returncode}。恢复服务后使用相同参数续跑。")
            raise SystemExit(error.returncode) from None


if __name__ == "__main__":
    main()
