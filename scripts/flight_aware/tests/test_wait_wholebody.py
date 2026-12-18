# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the waiting launcher with deterministic GPU snapshots and no actual training."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "wait_wholebody.sh"


@pytest.fixture
def launch(tmp_path):
    binary = tmp_path / "ext/openpi/.venv/bin"
    binary.mkdir(parents=True)
    entry = tmp_path / "scripts/flight_aware/run.py"
    entry.parent.mkdir(parents=True)
    entry.touch()
    shims = {
        "tmux": """if [[ $1 == has-session ]]; then exit 1; fi
[[ $1 == new-session && $4 == wb116_wait && $6 == "$PWD" ]] || exit 77
shift 6
exec "$@"
""",
        "python": """echo "$CUDA_VISIBLE_DEVICES|$*" >> calls
[[ $2 == check && $CASE == bad_stats ]] && exit 8
exit 0
""",
        "pgrep": '[[ "$CASE" == duplicate ]]',
        "sleep": """[[ $1 == 5 ]] || exit 88
echo poll >> polls
[[ $(wc -l < polls) -lt 3 ]]
""",
        "nvidia-smi": """case "$*" in
  *--query-gpu=index,uuid*)
    echo "$2" >> queries
    if [[ $CASE == specific ]]; then
        echo '0, GPU-zero, 80000, 0'
        echo '1, GPU-one, 79000, 0'
    elif [[ ! -s polls ]]; then
        echo '0, GPU-zero, N/A, 0'
        echo '1, GPU-one, 80000, 20'
        echo '2, GPU-two, 12000, 0'
        echo '3, GPU-three, 80000, 0'
    else
        echo '0, GPU-zero, 80000, 0'
        echo '1, GPU-one, 80000, 0'
        echo '2, GPU-two, 11000, 1'
        echo '3, GPU-three, 79000, 1'
    fi ;;
  *--query-gpu=index*) printf '0\\n1\\n' ;;
  *--query-compute-apps=*)
    if [[ $CASE == mixed ]]; then echo GPU-zero; fi
    if [[ $CASE == race && $(wc -l <queries) == 3 ]]; then echo GPU-zero; fi ;;
  *) exit 11 ;;
esac
""",
    }
    for name, body in shims.items():
        path = binary / name
        path.write_text("#!/usr/bin/env bash\n" + body + "\n")
        path.chmod(0o755)

    def run(case, *extra):
        result = subprocess.run(
            ["bash", "-s", "--", "/data", "/ckpt", *extra],
            cwd=tmp_path,
            env={**os.environ, "PATH": f"{binary}:{os.environ['PATH']}", "CASE": case},
            timeout=8,
            text=True,
            input=SCRIPT.read_text(),
            capture_output=True,
            check=False,
        )
        calls = tmp_path / "calls"
        return result, calls.read_text().splitlines() if calls.exists() else []

    return run


@pytest.mark.parametrize(
    ("case", "pair", "waits"),
    [("specific", "zero,GPU-one", 0), ("mixed", "one,GPU-three", 1), ("race", "zero,GPU-one", 2)],
)
def test_wait_and_submit(launch, tmp_path, case, pair, waits):
    pool = "0,1" if case == "specific" else "0,1,2,3"
    result, calls = launch(case, pool)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(calls) == 3
    assert calls[0].startswith("|scripts/flight_aware/prepare_wholebody.py --verify-only")
    assert calls[1].startswith("|scripts/flight_aware/run.py check")
    assert calls[2].startswith("GPU-" + pair + "|-m torch.distributed.run")
    assert "--nproc_per_node=2" in calls[2]
    assert "--variant wholebody" in calls[2]
    assert "--assets-base-dir /ckpt/assets --checkpoint-base-dir /ckpt/auto2gpu/" in calls[2]
    assert "--steps 10000 --batch-size 8 --seed 0 --expected-world-size 2" in calls[2]
    assert (tmp_path / "queries").read_text().splitlines() == [pool] * (2 + waits + (case == "race"))
    assert "TRAIN_EXIT_CODE=0" in result.stdout


@pytest.mark.parametrize(("case", "code"), [("duplicate", 1), ("bad_stats", 8)])
def test_no_submission_on_failure(launch, case, code):
    result, calls = launch(case)
    assert result.returncode == code
    assert len(calls) == 2
    assert "torch.distributed.run" not in result.stdout
