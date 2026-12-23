# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the W launcher, metadata preflight and real paired reports without SSH or Isaac."""

import os
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path

import pytest

CHECKPOINT = "/models/pi05_am_bench_lemon_ee_flight/joint116-2gpu-fullft-10000-seed0/10000"
Launch = Callable[..., subprocess.CompletedProcess[str]]


@pytest.fixture
def launch(tmp_path: Path) -> Launch:
    src = Path(__file__).resolve().parents[1]
    scripts = tmp_path / "scripts/flight_aware"
    shutil.copytree(src, scripts, ignore=shutil.ignore_patterns("tests", "__pycache__"))
    client = tmp_path / "ext/openpi/packages/openpi-client/src/openpi_client"
    client.mkdir(parents=True)
    (client / "__init__.py").touch()
    (client / "websocket_client_policy.py").write_text("""
import json
import os
from pathlib import Path


class WebsocketClientPolicy:
    def __init__(self, host, port):
        assert (host, port) == ("127.0.0.1", 18007)

    def get_server_metadata(self):
        Path("checked").touch()
        server = json.loads(Path("saved/W0/eval_summary.json").read_text())["metadata"]["Server metadata"]
        if os.environ["CASE"] == "stale":
            server["checkpoint"] = "/other-model"
        return server
""")
    commands = {
        "nvidia-smi": "exit 0",
        "git": "printf 'a%.0s' {1..40}",
        "curl": """
[[ ${!#} == http://127.0.0.1:18007/healthz && $* == *"--noproxy *"* ]]
if [[ $CASE == busy ]]; then echo 503; exit 0; fi
if [[ $CASE == create && ! -e opened ]]; then exit 7; fi
echo 200
""",
        "ss": '[[ $* == *":18007"* ]]; if [[ $CASE == busy ]]; then echo LISTEN; fi',
        "ssh": """
[[ $1 == -fN && $* == *"-o ExitOnForwardFailure=yes"* && ${!#} == test@host ]]
[[ $* == *"-L 127.0.0.1:18007:127.0.0.1:8007"* ]]
touch opened
""",
        "python": """
if [[ $1 == -u && $2 == scripts/flight_aware/run.py ]]; then
    [[ $CUDA_DEVICE_ORDER == PCI_BUS_ID && $CUDA_VISIBLE_DEVICES == 2 && $JAX_PLATFORMS == cpu ]]
    [[ $* == *"serve --variant ee-flight --dataset-id am_bench/lemon_flight116"* ]]
    [[ $* == *"--exp-name joint116-2gpu-fullft-10000-seed0 --checkpoint $CHECKPOINT"* ]]
    [[ $* == *"--port 8007 --device cuda:0 --serve-seed 2000 --paired-noise"* ]]
    touch served
    exit 0
fi
if [[ $1 == -u && $2 == scripts/flight_aware/ik_w_v3.py ]]; then
    exec "$REAL_PYTHON" "$@"
fi
if [[ $1 == -u ]]; then
    [[ -f checked && $2 == -m && $3 == ambench_learn.policies.pi.eval ]]
    out=${!#}
    v=${out##*/}
    [[ $* == *"--ee-only --flight-aware --battery --ik-w $v "* && $* != *--wholebody* ]]
    [[ $* == *"--evaluation-protocol energy_budget --battery-capacity-wh 100"* ]]
    [[ $* == *"--port 18007 --expected-checkpoint $CHECKPOINT "* ]]
    [[ $* == *"--num-envs 1 --num-rollouts $COUNT --seed $SEED"* ]]
    [[ $* == *"--policy-target-hz 20 --n-action-steps 25"* ]]
    [[ $* == *"--save-video --video-camera-names ee_camera scene_camera"* ]]
    [[ $PYTHONPATH == "$PWD/scripts/flight_aware:"* && $CUDA_VISIBLE_DEVICES == 0 ]]
    echo "$v" >> calls
    if [[ $CASE == crash && $v == W2 ]]; then exit 41; fi
    if [[ $CASE == controlled* ]]; then
        [[ $* == *"--ik-w $v --controlled-delivery"* ]]
        [[ $PYTHONPATH == *"openpi-client/src"* ]]
        if [[ $CASE == controlled-crash && $v == W2 ]]; then exit 41; fi
        cp saved/"$v"/{eval_summary.json,energy_summary.json,initialization.jsonl,energy_trials.jsonl,ik_weights.csv,initial_ee.npy,task_diagnostics.jsonl} "$out"
        exit 0
    fi
    cp saved/"$v"/{eval_summary.json,energy_summary.json,initialization.jsonl} "$out"
    echo '{}' > "$out/energy_trials.jsonl"
    echo trace > "$out/ik_weights.csv"
    touch "$out/private-video.mp4"
    exit 0
fi
if [[ $1 == - && $# == 1 ]]; then cat >/dev/null; exit 0; fi
exec "$REAL_PYTHON" "$@"
""",
    }
    for binary, body in commands.items():
        shim = tmp_path / binary
        shim.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
        shim.chmod(0o755)

    def run(case: str, *args: str) -> subprocess.CompletedProcess[str]:
        count = args[1] if len(args) > 1 else ""
        if args and args[0] == "compare" and case not in ("busy", "invalid"):
            from test_ik_w_report import _results

            fixture = tmp_path / "saved"
            fixture.mkdir()
            _results(fixture, int(args[1]))
        env = dict(
            os.environ,
            PATH=f"{tmp_path}:{os.environ['PATH']}",
            REAL_PYTHON=sys.executable,
            COUNT=count,
            SEED={"1": "2290", "5": "2300", "30": "2400"}.get(count, ""),
            CHECKPOINT=CHECKPOINT,
            CASE=case,
        )
        return subprocess.run(
            ["bash", str(scripts / "ik_w.sh"), *args],
            capture_output=True,
            text=True,
            cwd=tmp_path,
            env=env,
            timeout=30,
        )

    return run


def test_w_serve(launch: Launch, tmp_path: Path) -> None:
    run = launch("serve", "serve", "2", "/models/")
    assert run.returncode == 0 and (tmp_path / "served").exists(), run.stderr


@pytest.mark.parametrize("count,case", [(1, "create"), (5, "healthy"), (30, "healthy"), (1, "crash")])
def test_w_compare(launch: Launch, tmp_path: Path, count: int, case: str) -> None:
    run = launch(case, "compare", str(count), "/models", "test@host")
    assert run.returncode == (41 if case == "crash" else 0), run.stdout + run.stderr
    assert (tmp_path / "opened").exists() == (case == "create")
    out = Path((tmp_path / f"results/latest_ik_w{count}.txt").read_text().strip())
    archive = out / "ik_w_results.tar.gz"
    groups = [f"W{i}" for i in range(3 if case == "crash" else 5)]
    assert (tmp_path / "calls").read_text().splitlines() == groups
    if case == "crash":
        assert not archive.exists() and "IK_W_OK" not in run.stdout
        assert (out / "W1/energy_report.txt").is_file()
    else:
        assert f"IK_W_OK={5 * count}" in run.stdout and f"ARCHIVE={archive}" in run.stdout
        with tarfile.open(archive) as data:
            names = data.getnames()
            assert {"comparison.txt", "comparison.csv", "comparison.json"}.issubset(names)
            assert all(f"{v}/{f}" in names for v in groups for f in ("eval_summary.json", "ik_weights.csv"))
            assert not any(path.endswith(".mp4") for path in names)


@pytest.mark.parametrize("case", ["busy", "stale"])
def test_w_reject_incompatible_port(launch: Launch, tmp_path: Path, case: str) -> None:
    run = launch(case, "compare", "1", "/models", "test@host")
    assert run.returncode != 0
    assert (tmp_path / "checked").exists() == (case == "stale")
    assert not (tmp_path / "opened").exists() and not (tmp_path / "results").exists()


@pytest.mark.parametrize(
    "args", [(), ("serve", "-1", "/m"), ("compare", "1", "m"), ("compare", "3", "/m"), ("compare", "1", "/m", "-oX")]
)
def test_w_invalid_arguments(launch: Launch, args: tuple[str, ...]) -> None:
    assert launch("invalid", *args).returncode == 2
