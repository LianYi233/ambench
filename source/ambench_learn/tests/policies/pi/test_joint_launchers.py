# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Check process boundaries and forwarding without starting CUDA or SSH."""

from __future__ import annotations

import json
import os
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
}
with open(os.environ["JOINT_TEST_LOG"], "a") as stream:
    stream.write(json.dumps(record) + "\\n")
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
