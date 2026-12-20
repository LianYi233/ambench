# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Check the online C launcher with shimmed GPUs, simulator, HTTP probes and SSH."""

import os
import shutil
import subprocess
import tarfile
from collections.abc import Callable
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "wb_c.sh"
CHECKPOINT = "/checkpoints/test/10000"
Launch = Callable[..., subprocess.CompletedProcess[str]]


@pytest.fixture
def launch(tmp_path: Path) -> Launch:
    script = tmp_path / "scripts/flight_aware/wb_c.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(SCRIPT, script)
    dispatcher = script.with_name("wholebody.sh")
    shutil.copyfile(SCRIPT.with_name("wholebody.sh"), dispatcher)
    shims = {
        "git": '[[ $* == "rev-parse HEAD" ]] && echo abc123',
        "nvidia-smi": "[[ $1 == -i && $2 == 0 && $CASE != no_gpu ]]",
        "curl": """
[[ $* == *"--noproxy *"* && ${!#} == http://127.0.0.1:18006/healthz ]] || exit 9
case $CASE in
    busy) echo 503 ;;
    absent|unreachable|ssh_error) exit 7 ;;
    create) [[ -e opened ]] && echo 200 || exit 7 ;;
    *) echo 200 ;;
esac
""",
        "ss": '[[ $* == *":18006"* ]] || exit 9; if [[ $CASE == busy ]]; then echo LISTEN; fi',
        "ssh": """
[[ $* == *"-L 127.0.0.1:18006:127.0.0.1:8006"* && ${!#} == test@host ]]
[[ $1 == -fN && $* == *"-o ExitOnForwardFailure=yes"* ]]
if [[ $CASE == ssh_error ]]; then exit 255; fi
touch opened
""",
        "python": """
if [[ $2 == scripts/flight_aware/run.py ]]; then
    printf '%s\\n' "$CUDA_VISIBLE_DEVICES" "$@" > server
    exit 0
fi
[[ $CUDA_VISIBLE_DEVICES == 0 && $PYTHONPATH == "$PWD/ext/openpi/packages/openpi-client/src:prior" ]]
[[ $NO_PROXY == *127.0.0.1* && $no_proxy == *localhost* ]]
[[ $1 == -u && $2 == scripts/flight_aware/wb_c.py && $3 == --headless ]]
[[ $4 == --device && $5 == cuda:0 && $6 == --output-dir && -d $7 ]]
[[ $8 == --expected-checkpoint && $# == 9 ]]
echo "$9" > checkpoint
cd "$7"
echo "simulator stderr" >&2
mkdir initialization
for f in manifest.json initialization.jsonl initialization/trace.json trace.csv summary.csv \\
         windows.csv medians.json predictions.npz requests.jsonl; do
    echo test > "$f"
done
touch unrelated
if [[ $CASE == partial ]]; then echo WB_C_OK=120; exit 0; fi
if [[ $CASE == missing ]]; then rm predictions.npz; fi
if [[ $CASE == empty ]]; then : > requests.jsonl; fi
echo WB_C_OK=12
if [[ $CASE == crash ]]; then exit 42; fi
""",
    }
    for name, body in shims.items():
        binary = tmp_path / name
        binary.write_text(f"#!/usr/bin/env bash\nset -eu\necho {name} >> calls\n{body}\n")
        binary.chmod(0o755)

    def run(case: str, *args: str) -> subprocess.CompletedProcess[str]:
        entry = dispatcher if args and args[0] in ("compare-c", "serve-c") else script
        return subprocess.run(
            ["bash", str(entry), *args],
            cwd=tmp_path,
            env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "CASE": case, "PYTHONPATH": "prior"},
            timeout=8,
            text=True,
            capture_output=True,
            check=False,
        )

    return run


@pytest.mark.parametrize("case", ["healthy", "create"])
def test_online_comparison(launch: Launch, tmp_path: Path, case: str) -> None:
    result = launch(case, CHECKPOINT, "test@host")
    assert result.returncode == 0, result.stdout + result.stderr
    expected = ["nvidia-smi", "curl"]
    if case == "create":
        expected.extend(["ss", "ssh", "curl"])
    assert (tmp_path / "calls").read_text().splitlines() == expected + ["git", "python"]
    assert (tmp_path / "checkpoint").read_text().strip() == CHECKPOINT
    output = next((tmp_path / "results").iterdir())
    archive = output / "wb_c_results.tar.gz"
    assert f"RESULT_DIR={output}\n" in result.stdout
    assert f"ARCHIVE={archive}\n" in result.stdout
    with tarfile.open(archive) as files:
        assert set(files.getnames()) == {
            "run.log",
            "manifest.json",
            "initialization.jsonl",
            "initialization",
            "initialization/trace.json",
            "trace.csv",
            "summary.csv",
            "windows.csv",
            "medians.json",
            "predictions.npz",
            "requests.jsonl",
        }
    log = (output / "run.log").read_text()
    assert "SOURCE_COMMIT=abc123" in log and "simulator stderr" in log
    result = launch("healthy", CHECKPOINT)
    assert result.returncode == 0
    assert len(list((tmp_path / "results").glob("*/wb_c_results.tar.gz"))) == 2


@pytest.mark.parametrize("case", ["busy", "absent", "no_gpu", "unreachable", "ssh_error"])
def test_stop_before_simulation(launch: Launch, tmp_path: Path, case: str) -> None:
    dest = [] if case == "absent" else ["test@host"]
    result = launch(case, CHECKPOINT, *dest)
    assert result.returncode != 0
    calls = (tmp_path / "calls").read_text().splitlines()
    assert ("ssh" in calls) == (case in {"unreachable", "ssh_error"})
    assert "python" not in calls


@pytest.mark.parametrize(("case", "code"), [("crash", 42), ("partial", 1), ("missing", 1), ("empty", 1)])
def test_failed_run_retains_log_without_archive(launch: Launch, tmp_path: Path, case: str, code: int) -> None:
    result = launch(case, CHECKPOINT)
    assert result.returncode == code, result.stdout + result.stderr
    output = next((tmp_path / "results").iterdir())
    assert "simulator stderr" in (output / "run.log").read_text()
    assert not (output / "wb_c_results.tar.gz").exists()


@pytest.mark.parametrize("args", [(), ("relative",), (CHECKPOINT, "-oBadOption"), (CHECKPOINT, "host", "extra")])
def test_invalid_usage(launch: Launch, tmp_path: Path, args: tuple[str, ...]) -> None:
    assert launch("healthy", *args).returncode == 2
    assert not (tmp_path / "calls").exists()


@pytest.mark.parametrize("gpu", [(), ("3",)])
def test_wholebody_dispatch_matches_server(launch: Launch, tmp_path: Path, gpu: tuple[str, ...]) -> None:
    server = launch("healthy", "serve-c", "/models", *gpu)
    assert server.returncode == 0, server.stderr
    args = (tmp_path / "server").read_text().splitlines()
    assert args[0] == (gpu[0] if gpu else "2")
    assert args[args.index("--port") + 1] == "8006"
    assert "--paired-noise" in args
    result = launch("create", "compare-c", "/models/", "test@host")
    assert result.returncode == 0, result.stdout + result.stderr
    checkpoint = (tmp_path / "checkpoint").read_text().strip()
    assert checkpoint == args[args.index("--checkpoint") + 1]
    assert checkpoint == "/models/pi05_am_bench_lemon_wholebody/wholebody116-2gpu-fullft-10000-seed0/10000"
