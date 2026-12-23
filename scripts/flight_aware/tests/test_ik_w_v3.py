# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Run the v3 launcher, termination hook, replay, interruption and resume without Isaac."""

import csv
import fcntl
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from test_controlled_delivery import FAR, FREE, GRIP, IN, OVER
from test_ik_w import scene
from test_ik_w_shell import launch as launch
from test_ik_w_v3_report import _results

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ik_w_v3 as driver
import wb_c_noise as paired
from ik_w import RULES, Trial


def frame(v, step, steps):
    pickup = v in ("W0", "W2", "W3") and step >= 240
    release = 401 if v == "W2" else steps - 36
    free = step >= release or v in ("W1", "W4")
    inside = free and pickup and (v != "W2" or step > release)
    verified = inside and step >= (438 if v == "W2" else steps)
    return dict(
        pose_valid=True,
        pickup_verified=pickup,
        gripper_contact_force_n=FREE if free else GRIP,
        gripper_width_m=0.05 if free else 0.044,
        lemon_center_container=list(IN if inside else FAR if v == "W2" else OVER),
        container_goal_min_m=[-0.195, -0.145, 0.0],
        container_goal_max_m=[0.195, 0.145, 0.17],
        lemon_in_bin=inside,
        lemon_released=free,
        delivery_confirmed=verified,
        gripper_command=0.2 if free else -1.0,
    )


def fixture(root, seed=2290):
    folder = _results(root, seed)
    for v in RULES:
        path = folder / v
        data = driver.read_json(path / "eval_summary.json")
        row = data["rollouts"][0]
        image = np.full((3, 3, 3), int(v[-1]), dtype=np.uint8)
        np.save(path / "initial_ee.npy", image)
        row["ik_w"]["image_sha256"] = paired.digest(image)
        steps = row["executed_steps"]
        with (path / "task_diagnostics.jsonl").open("w") as out:
            for i in range(1, steps + 1):
                final = i == steps
                sample = frame(v, i, steps)
                sample.update(
                    terminal=final,
                    task_success=final and row["success"],
                    battery_depleted=final and not row["success"],
                    controlled_delivery_confirmed=final and v in ("W0", "W3"),
                    rollout_idx=0,
                    env_index=0,
                    timestep=i,
                    time_s=i / 120 + 1e-11,
                )
                out.write(json.dumps(sample) + "\n")
        row["terminal_task_diagnostics"] = sample
        driver.write_json(path / "eval_summary.json", data)
        with (path / "ik_weights.csv").open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["variant", "seed", "start_step", "end_step"])
            for i in range(0, steps, 6):
                writer.writerow([v, seed, i, min(i + 6, steps)])
    return folder


@pytest.mark.parametrize("variant", ["W0", "W2"])
def test_scoped_termination_hook(tmp_path, variant):
    ik, env, obs, actions = scene()
    env.unwrapped = env
    trial = Trial(variant, 2290, obs, env, tmp_path, controlled=True)
    client = paired.PairedPolicy(NS(infer=lambda x, noise: {"actions": actions}))
    trial.infer(client, {"am_bench/ee_image": np.zeros((2, 2, 3))}, 0)
    assert (tmp_path / "initial_ee.npy").is_file()

    def do_step(commands):
        assert env.controlled_delivery_check is not None
        ok = env.controlled_delivery_check(values)
        assert values["gripper_command"][0] == command
        return (ok,)

    env.step = do_step
    for i in range(1, 451):
        d = frame(variant, i, 450)
        command = d.pop("gripper_command")
        values = {k: np.array([value]) for k, value in d.items()}
        cmd = np.zeros((1, 8))
        cmd[0, -1] = -2 if command == -1 else command
        assert trial.step(env, cmd, obs, i - 1) == (i == 450 and variant == "W0",)
        assert not hasattr(env, "controlled_delivery_check")
    assert trial.delivery.summary()["controlled"] is (variant == "W0")


def test_missing_or_failed_hook(tmp_path):
    ik, env, obs, actions = scene()
    original = ik.config
    env.unwrapped = env
    trial = Trial("W2", 2290, obs, env, tmp_path, controlled=True)
    trial.actions = actions
    env.step = lambda commands: (False,)
    with pytest.raises(ValueError, match="Missing pre-reset"):
        trial.step(env, actions[:1], obs, 0)
    assert not hasattr(env, "controlled_delivery_check") and ik.config is original


def test_interrupt_resume_and_recovery(launch, tmp_path):
    fixture(tmp_path).rename(tmp_path / "saved")
    root = tmp_path / "results/ik-w-v3-1"
    args = ("1", "/models", "test@host")
    first = launch("controlled-crash", "controlled", *args)
    assert first.returncode == 41, first.stdout + first.stderr
    assert not (root / driver.ARCHIVE).exists()
    assert "2/5" in launch("invalid", "status", "1").stdout
    directory = root / "seed-2290"
    # Recover a completed, zero-exit failure even when the driver died before sealing it.
    (directory / "W1/done.json").unlink()
    (directory / "W1/energy_report.txt").unlink()
    mismatch = launch("invalid", "resume", "1", "/other-model")
    assert mismatch.returncode and "settings or git commit" in mismatch.stderr
    with (root / ".lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        assert "active" in launch("invalid", "resume", *args).stderr
    resumed = launch("controlled", "resume", *args)
    assert resumed.returncode == 0 and "IK_W_V3_OK=5" in resumed.stdout, resumed.stdout + resumed.stderr
    assert list(directory.glob("interrupted-W2-*/launcher_exit_code.txt"))
    assert (tmp_path / "calls").read_text().splitlines() == ["W0", "W1", "W2", "W2", "W3", "W4"]
    with tarfile.open(root / driver.ARCHIVE) as tar:
        names = tar.getnames()
        assert sum(name.endswith("done.json") for name in names) == 5
        assert sum(name.endswith("release_evidence.npz") for name in names) == 5
        with np.load(directory / "W2/release_evidence.npz", allow_pickle=False) as data:
            assert data["delivery_confirmed"].any() and not data["controlled_delivery_confirmed"].any()
            assert np.array_equal(data["timestep"], np.arange(1, 452))
        assert "image_differences.csv" in names and "comparison.json" in names
        assert not any("interrupted" in x or "task_diagnostics" in x for x in names)
    # Report-only replay needs neither a live tunnel nor a second inference run.
    (tmp_path / "checked").unlink()
    again = launch("busy", "controlled", *args)
    assert again.returncode == 0 and not (tmp_path / "checked").exists(), again.stderr
    (directory / "W2/ik_weights.csv").write_text("corrupt")
    assert "Completed result changed" in launch("invalid", "resume", *args).stderr


def test_physical_replay_rejects_post_slip_opening(tmp_path):
    path = fixture(tmp_path) / "W0"
    trial = driver.read_json(path / "eval_summary.json")["rollouts"][0]
    file = path / "task_diagnostics.jsonl"
    lines = file.read_text().splitlines()
    release = trial["controlled_delivery"]["last_release"]["step"] - 1
    lines[release] = json.dumps(dict(json.loads(lines[release]), gripper_command=-1))
    file.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="Release mismatch"):
        driver.verify_trace(path, trial, "W0", 2290)
