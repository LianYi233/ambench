# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Test the D launcher with the real v2 summary and archive checks, without running Isaac."""

import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
from test_wb_d_report import _results


@pytest.mark.parametrize("count,seed,crash", [(5, 2100, False), (30, 2200, False), (5, 2100, True)])
def test_d_launch(tmp_path, count, seed, crash):
    src = Path(__file__).resolve().parents[1]
    scripts = tmp_path / "scripts/flight_aware"
    scripts.parent.mkdir()
    shutil.copytree(src, scripts, ignore=shutil.ignore_patterns("tests", "__pycache__"))
    fixture = tmp_path / "saved"
    fixture.mkdir()
    _results(fixture, count)

    commands = {
        "nvidia-smi": "exit 0",
        "git": "echo abc123",
        "curl": "[[ ${!#} == http://127.0.0.1:18006/healthz ]]; echo 200",
        "python": """
if [[ $1 == -u ]]; then
    [[ $2 == -m && $3 == ambench_learn.policies.pi.eval ]]
    [[ $* == *"--ee-only --flight-aware --battery --wholebody --wholebody-d "* ]]
    [[ $* == *"--port 18006 --expected-checkpoint /models/pi05_am_bench_lemon_wholebody/wholebody116-2gpu-fullft-10000-seed0/10000"* ]]
    [[ $* == *"--num-envs 1 --num-rollouts $COUNT --seed $SEED"* ]]
    [[ $* == *"--policy-target-hz 20 --n-action-steps 25"* ]]
    [[ $* == *"--save-video --video-camera-names ee_camera scene_camera"* ]]
    [[ $PYTHONPATH == "$PWD/scripts/flight_aware:"* && $CUDA_VISIBLE_DEVICES == 0 ]]
    out=${!#}
    v=${out##*/}
    [[ $* == *"--wholebody-d $v "* ]]
    echo "$v" >> calls
    if [[ $CRASH == yes && $v == D1 ]]; then exit 41; fi
    cp saved/"$v"/{eval_summary.json,energy_summary.json,initialization.jsonl} "$out"
    echo '{}' > "$out/energy_trials.jsonl"
    touch "$out/private-video.mp4"
    exit 0
fi
if [[ $1 == - ]]; then cat >/dev/null; exit 0; fi
exec "$REAL_PYTHON" "$@"
""",
    }
    for binary, body in commands.items():
        shim = tmp_path / binary
        shim.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
        shim.chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        REAL_PYTHON=sys.executable,
        COUNT=str(count),
        SEED=str(seed),
        CRASH="yes" if crash else "no",
    )
    run = subprocess.run(
        ["bash", str(scripts / "wholebody.sh"), "compare-d", str(count), "/models/", "a@b"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=30,
    )
    assert run.returncode == (41 if crash else 0), run.stdout + run.stderr
    out = Path((tmp_path / f"results/latest_wb_d{count}.txt").read_text().strip())
    archive = out / "wb_d_results.tar.gz"
    assert (tmp_path / "calls").read_text().splitlines() == (["D0", "D1"] if crash else ["D0", "D1", "D2"])
    if crash:
        assert not archive.exists() and "WB_D_OK" not in run.stdout
        assert (out / "D0/energy_report.txt").is_file()
    else:
        assert f"WB_D_OK={count*3}" in run.stdout and f"ARCHIVE={archive}" in run.stdout
        with tarfile.open(archive) as data:
            assert "comparison.csv" in data.getnames()
            assert all(f"D{i}/eval_summary.json" in data.getnames() for i in range(3))
            assert not any(path.endswith(".mp4") for path in data.getnames())
