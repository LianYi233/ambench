# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Check process boundaries and forwarding without starting CUDA or SSH."""

from __future__ import annotations

import itertools
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[5]
SCRIPTS = ROOT / "scripts" / "flight_aware"


@pytest.fixture
def command_recorder(tmp_path):
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    recorder = """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

record = {
    "command": Path(sys.argv[0]).name,
    "args": sys.argv[1:],
    "gpus": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "jax": os.environ.get("JAX_PLATFORMS"),
    "unbuffered": os.environ.get("PYTHONUNBUFFERED"),
    "faulthandler": os.environ.get("PYTHONFAULTHANDLER"),
    "device_order": os.environ.get("CUDA_DEVICE_ORDER"),
}
with open(os.environ["JOINT_TEST_LOG"], "a") as stream:
    stream.write(json.dumps(record) + "\\n")
print("recorder stdout: " + " ".join(sys.argv[1:]), flush=True)
print("recorder stderr: " + " ".join(sys.argv[1:]), file=sys.stderr, flush=True)
raise SystemExit(7 if os.environ.get("JOINT_TEST_FAIL_SUBCOMMAND") in sys.argv[1:] else 0)
"""
    for name in ("python", "nvidia-smi", "ssh"):
        path = binary_dir / name
        path.write_text(recorder)
        path.chmod(0o755)
    log = tmp_path / "commands.jsonl"
    environment = {**os.environ, "PATH": str(binary_dir) + os.pathsep + os.environ["PATH"], "JOINT_TEST_LOG": str(log)}
    return environment, log


def invoke(script, arguments, recorder):
    environment, log = recorder
    result = subprocess.run(
        ["bash", str(SCRIPTS / script), *arguments],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    records = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return result, records


def test_training_uses_one_norm_one_check_then_four_ranks(command_recorder):
    result, records = invoke(
        "train_joint_4gpu.sh", ["--data-root", "/tmp/data with spaces", "--variant", "ee"], command_recorder
    )
    assert result.returncode == 0, result.stderr
    assert [record["command"] for record in records] == ["nvidia-smi", "python", "python", "python"]
    assert records[1]["args"][:2] == ["scripts/flight_aware/run.py", "norm"]
    assert records[2]["args"][:2] == ["scripts/flight_aware/run.py", "check"]
    training = records[3]["args"]
    assert training[:7] == [
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc_per_node=4",
        "scripts/flight_aware/run.py",
        "train",
    ]
    assert training[-2:] == ["--expected-world-size", "4"]
    for record in records[1:]:
        args = record["args"]
        assert args[args.index("--data-root") + 1] == "/tmp/data with spaces"
        assert args[args.index("--batch-size") + 1] == "8"
        assert [args[index + 1] for index, arg in enumerate(args) if arg == "--variant"] == ["ee-flight", "ee"]
        assert record["gpus"] == "0,1,2,3"
        assert record["jax"] == "cpu"


def test_resume_does_not_regenerate_normalization(command_recorder):
    result, records = invoke("train_joint_4gpu.sh", ["--resume"], command_recorder)
    assert result.returncode == 0, result.stderr
    assert len(records) == 3
    assert records[1]["args"][:2] == ["scripts/flight_aware/run.py", "check"]
    assert "--resume" in records[2]["args"]


def test_help_never_touches_gpus_or_starts_training(command_recorder):
    result, records = invoke("train_joint_4gpu.sh", ["--help"], command_recorder)
    assert result.returncode == 0, result.stderr
    assert len(records) == 1
    assert records[0]["args"] == ["scripts/flight_aware/run.py", "train", "--help"]


@pytest.mark.parametrize("failed_command,expected_calls", [("norm", 2), ("check", 3)])
def test_failed_preflight_stops_before_training(failed_command, expected_calls, command_recorder):
    environment, _ = command_recorder
    environment["JOINT_TEST_FAIL_SUBCOMMAND"] = failed_command
    result, records = invoke("train_joint_4gpu.sh", [], command_recorder)
    assert result.returncode == 7
    assert len(records) == expected_calls
    assert records[-1]["args"][:2] == ["scripts/flight_aware/run.py", failed_command]
    assert not any("torch.distributed.run" in record["args"] for record in records)


def test_server_uses_matching_dataset_and_existing_port(command_recorder):
    result, records = invoke("serve_joint.sh", ["--variant", "ee"], command_recorder)
    assert result.returncode == 0, result.stderr
    assert len(records) == 1
    args = records[0]["args"]
    assert args[:2] == ["scripts/flight_aware/run.py", "serve"]
    assert args[args.index("--dataset-id") + 1] == "am_bench/lemon_flight116"
    assert args[args.index("--port") + 1] == "8005"
    assert args[-2:] == ["--variant", "ee"]
    assert records[0]["gpus"] == "0"


def test_tunnel_reuses_loopback_forwarding_and_user_destination(command_recorder):
    result, records = invoke("open_joint_tunnel.sh", ["my-a100"], command_recorder)
    assert result.returncode == 0, result.stderr
    assert len(records) == 1
    assert records[0]["command"] == "ssh"
    args = records[0]["args"]
    assert args[args.index("-L") + 1] == "127.0.0.1:18005:127.0.0.1:8005"
    assert "ExitOnForwardFailure=yes" in args
    assert args[-1] == "my-a100"


@pytest.mark.parametrize("arguments", [[], ["-oProxyCommand=unexpected"], ["host", "extra"]])
def test_tunnel_rejects_invalid_destination_before_ssh(arguments, command_recorder):
    result, records = invoke("open_joint_tunnel.sh", arguments, command_recorder)
    assert result.returncode == 2
    assert not records


def test_two_gpu_retry_uses_devices_23_and_existing_norm(command_recorder, tmp_path):
    result, records = invoke(
        "train_joint_2gpu.sh",
        ["--reuse-norm", "--log-root", str(tmp_path / "logs with spaces"), "--data-root", "/tmp/data with spaces"],
        command_recorder,
    )
    assert result.returncode == 0, result.stderr
    assert [record["command"] for record in records] == ["nvidia-smi", "python", "python"]
    assert "--id=2,3" in records[0]["args"]
    assert records[1]["args"][:2] == ["scripts/flight_aware/run.py", "check"]
    training = records[2]["args"]
    assert training[:2] == ["-m", "torch.distributed.run"]
    assert "--nproc_per_node=2" in training
    assert training[-2:] == ["--expected-world-size", "2"]
    assert training[training.index("--tee") + 1] == "3"
    assert Path(training[training.index("--log-dir") + 1]).name == "ranks"
    for record in records[1:]:
        args = record["args"]
        assert args[args.index("--data-root") + 1] == "/tmp/data with spaces"
        assert args[args.index("--batch-size") + 1] == "8"
        assert args[args.index("--exp-name") + 1] == "joint116-2gpu-fullft-10000-seed0"
        assert "--reuse-norm" not in args and "--log-root" not in args
        assert record["gpus"] == "2,3"
        assert record["device_order"] == "PCI_BUS_ID"
        assert record["jax"] == "cpu"
        assert record["unbuffered"] == "1"
        assert record["faulthandler"] == "1"
    log_path = Path(next(line.split("=", 1)[1] for line in result.stdout.splitlines() if line.startswith("LOG_FILE=")))
    assert (tmp_path / "logs with spaces" / "latest_2gpu_log.txt").read_text().strip() == str(log_path)
    logged = log_path.read_text()
    assert "recorder stdout: scripts/flight_aware/run.py check" in logged
    assert "recorder stderr: scripts/flight_aware/run.py check" in logged
    assert "recorder stdout: -m torch.distributed.run" in logged
    assert "recorder stderr: -m torch.distributed.run" in logged


@pytest.mark.parametrize("resume,expected_calls", [(False, 4), (True, 3)])
def test_two_gpu_norm_and_resume_keep_process_boundaries(command_recorder, tmp_path, resume, expected_calls):
    args = ["--log-root", str(tmp_path / "logs")]
    if resume:
        args.append("--resume")
    result, records = invoke("train_joint_2gpu.sh", args, command_recorder)
    assert result.returncode == 0, result.stderr
    assert len(records) == expected_calls
    assert records[1]["args"][1] == ("check" if resume else "norm")


@pytest.mark.parametrize("failed_command", ["norm", "check", "torch.distributed.run"])
def test_two_gpu_failure_is_saved_and_exit_status_is_preserved(command_recorder, tmp_path, failed_command):
    environment, _ = command_recorder
    environment["JOINT_TEST_FAIL_SUBCOMMAND"] = failed_command
    args = ["--log-root", str(tmp_path / "logs")]
    if failed_command != "norm":
        args.append("--reuse-norm")
    result, records = invoke("train_joint_2gpu.sh", args, command_recorder)
    assert result.returncode == 7
    assert failed_command in records[-1]["args"]
    if failed_command in ("norm", "check"):
        assert not any("torch.distributed.run" in record["args"] for record in records)
    log_path = Path(next(line.split("=", 1)[1] for line in result.stdout.splitlines() if line.startswith("LOG_FILE=")))
    assert failed_command in log_path.read_text()
    assert "recorder stderr:" in log_path.read_text()


def test_two_gpu_help_and_invalid_log_argument_do_not_start_training(command_recorder):
    result, records = invoke("train_joint_2gpu.sh", ["--log-root"], command_recorder)
    assert result.returncode == 2 and not records
    result, records = invoke("train_joint_2gpu.sh", ["--help"], command_recorder)
    assert result.returncode == 0
    assert len(records) == 1
    assert records[0]["args"] == ["scripts/flight_aware/run.py", "train", "--help"]


def test_wholebody_two_gpu_and_checkpoint_isolation(command_recorder, tmp_path):
    private = tmp_path / "repo/scripts/flight_aware"
    private.mkdir(parents=True)
    for script in ("wholebody.sh", "train_joint_2gpu.sh"):
        shutil.copyfile(SCRIPTS / script, private / script)
    result, records = invoke(private / "wholebody.sh", ["train", "/data", "/ckpt"], command_recorder)
    assert result.returncode == 0, result.stderr
    assert records[0]["args"] == [
        "scripts/flight_aware/prepare_wholebody.py",
        "--verify-only",
        "--output",
        "/data/am_bench/lemon_wholebody116",
    ]
    assert records[1]["command"] == "nvidia-smi"
    assert len(records) == 5
    for cmd, record in zip(("norm", "check", "train"), records[2:], strict=True):
        args = record["args"]
        assert record["gpus"] == "2,3"
        assert args[args.index("scripts/flight_aware/run.py") + 1] == cmd
        options = {a: b for a, b in itertools.pairwise(args) if a.startswith("--")}
        assert options["--variant"] == "wholebody"
        assert options["--dataset-id"] == "am_bench/lemon_wholebody116"
        assert options["--exp-name"] == "wholebody116-2gpu-fullft-10000-seed0"
        assert options["--assets-base-dir"] == "/ckpt/assets"
        assert options["--checkpoint-base-dir"] == "/ckpt"
        assert options["--steps"] == "10000"
        assert options["--batch-size"] == "8"
    assert "--nproc_per_node=2" in records[-1]["args"]


def test_wholebody_bad_export_stops_before_gpu(command_recorder):
    command_recorder[0]["JOINT_TEST_FAIL_SUBCOMMAND"] = "--verify-only"
    result, records = invoke("wholebody.sh", ["train", "/data", "/ckpt"], command_recorder)
    assert result.returncode == 7
    assert len(records) == 1
