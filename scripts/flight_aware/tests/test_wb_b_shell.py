# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Run the B0–B3 launcher with no real GPUs, simulator, or SSH connections."""

import os
import shutil
import subprocess
import tarfile
from collections.abc import Callable
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
CHECKPOINT = "/checkpoints/test/10000"
Launch = Callable[..., subprocess.CompletedProcess[str]]


@pytest.fixture
def launch(tmp_path: Path) -> Launch:
    scripts = tmp_path / "scripts/flight_aware"
    scripts.mkdir(parents=True)
    for name in ("wb_b.sh", "open_joint_tunnel.sh", "wholebody.sh"):
        shutil.copyfile(SCRIPTS / name, scripts / name)
    shims = {
        "nvidia-smi": "[[ $1 == -i && $2 == 0 && $CASE != no_gpu ]]",
        "curl": """
[[ $* == *"--noproxy *"* && ${!#} == http://127.0.0.1:18005/healthz ]] || exit 9
if [[ $CASE == busy ]]; then echo 503
elif [[ $CASE == healthy || ( $CASE == create && -e opened ) ]]; then echo 200
else exit 7
fi
""",
        "ss": '[[ $* == *":18005"* ]] || exit 9; if [[ $CASE == busy ]]; then echo LISTEN; fi',
        "ssh": """
[[ $* == *"-L 127.0.0.1:18005:127.0.0.1:8005"* && ${!#} == test@host ]] || exit 9
touch opened
""",
        "python": """
[[ $CUDA_VISIBLE_DEVICES == 0 && $PYTHONPATH == "$PWD/ext/openpi/packages/openpi-client/src:prior" ]]
[[ $NO_PROXY == *127.0.0.1* && $no_proxy == *localhost* ]]
[[ $1 == -u && $2 == scripts/flight_aware/wb_b.py && $3 == --headless ]]
[[ $4 == --device && $5 == cuda:0 && $6 == --output-dir && -d $7 && $# == 9 ]]
printf '%s\\n' "$8" "$9" > args
cd "$7"
echo "simulator stderr" >&2
if [[ $CASE == partial ]]; then echo WB_B_OK=120; exit 0; fi
mkdir initialization
for f in capture.json frozen-93000.npz frozen-93001.npz frozen-93002.npz initialization.jsonl \\
         initialization/trace.json trace.csv summary.csv phases.csv medians.json; do
    echo test > "$f"
done
touch unrelated
if [[ $CASE == missing ]]; then rm medians.json; fi
echo WB_B_OK=12
if [[ $CASE == crash ]]; then exit 42; fi
""",
    }
    for name, body in shims.items():
        binary = tmp_path / name
        binary.write_text(f"#!/usr/bin/env bash\nset -eu\necho {name} >> calls\n{body}\n")
        binary.chmod(0o755)

    def run(case: str, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(scripts / ("wholebody.sh" if args[0] in ("compare-b", "replay-b") else "wb_b.sh")), *args],
            cwd=tmp_path,
            env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "CASE": case, "PYTHONPATH": "prior"},
            timeout=8,
            text=True,
            capture_output=True,
            check=False,
        )

    return run


@pytest.mark.parametrize("case", ["healthy", "create"])
def test_capture_and_offline_replay(launch: Launch, tmp_path: Path, case: str) -> None:
    result = launch(case, "run", CHECKPOINT, "test@host")
    assert result.returncode == 0, result.stdout + result.stderr
    calls = tmp_path / "calls"
    expected = ["nvidia-smi", "curl"]
    if case == "create":
        expected.extend(["ss", "ssh", "curl"])
    assert calls.read_text().splitlines() == expected + ["python"]
    assert (tmp_path / "args").read_text().splitlines() == ["--expected-checkpoint", CHECKPOINT]
    output = next((tmp_path / "results").iterdir())
    assert f"RESULT_DIR={output}\n" in result.stdout
    archive = output / "wb_b_results.tar.gz"
    original = archive.read_bytes()
    with tarfile.open(archive) as files:
        assert set(files.getnames()) == {
            "run.log",
            "capture.json",
            "frozen-93000.npz",
            "frozen-93001.npz",
            "frozen-93002.npz",
            "initialization.jsonl",
            "initialization",
            "initialization/trace.json",
            "trace.csv",
            "summary.csv",
            "phases.csv",
            "medians.json",
        }
    assert "simulator stderr" in (output / "run.log").read_text()
    calls.unlink()
    result = launch("offline", "replay", str(output.relative_to(tmp_path)))
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls.read_text().splitlines() == ["nvidia-smi", "python"]
    assert (tmp_path / "args").read_text().splitlines() == ["--from-capture", str(output)]
    assert len(list((tmp_path / "results").glob("*/wb_b_results.tar.gz"))) == 2
    assert archive.read_bytes() == original


@pytest.mark.parametrize("case", ["busy", "absent", "no_gpu", "unreachable"])
def test_stop_before_simulation(launch: Launch, tmp_path: Path, case: str) -> None:
    dest = [] if case == "absent" else ["test@host"]
    result = launch(case, "run", CHECKPOINT, *dest)
    assert result.returncode != 0
    assert (tmp_path / "opened").exists() == (case == "unreachable")
    assert "python" not in (tmp_path / "calls").read_text()


@pytest.mark.parametrize(("case", "code"), [("crash", 42), ("partial", 1), ("missing", 1)])
def test_failed_replay_retains_log_without_archive(launch: Launch, tmp_path: Path, case: str, code: int) -> None:
    (tmp_path / "capture.json").write_text("{}")
    result = launch(case, "replay", str(tmp_path))
    assert result.returncode == code, result.stdout + result.stderr
    output = next((tmp_path / "results").iterdir())
    assert "simulator stderr" in (output / "run.log").read_text()
    assert not (output / "wb_b_results.tar.gz").exists()


def test_wholebody_dispatch(launch: Launch, tmp_path: Path) -> None:
    result = launch("healthy", "compare-b", "/model/")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "args").read_text().splitlines() == [
        "--expected-checkpoint",
        "/model/pi05_am_bench_lemon_wholebody/wholebody116-2gpu-fullft-10000-seed0/10000",
    ]
    first = next((tmp_path / "results").iterdir())
    result = launch("offline", "replay-b", str(first))
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "args").read_text().splitlines() == ["--from-capture", str(first)]
