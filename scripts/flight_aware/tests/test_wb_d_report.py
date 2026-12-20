# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Test paired D reports, including unequal lengths, rejected resets and no successes."""

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wb_c_noise as paired
from wb_d_report import MOTION, STATE, VARIANTS, report


def _results(root: Path, count: int = 5) -> None:
    start = 2100 if count == 5 else 2200
    for v, controller in VARIANTS.items():
        path = root / v
        path.mkdir()
        (path / "source_commit.txt").write_text("a" * 40)
        (path / "launcher_exit_code.txt").write_text("0")
        meta = {
            "Seed": start,
            "Requested rollouts": count,
            "WholeBody D": dict(variant=v, controller=controller),
            "Task": "LemonHarvesting-Am-FAHexa-Abs-PID-Direct-v0",
            "Prompt": "pick the yellow lemon and place it in the bin",
            "Num envs": 1,
            "Disturbance": False,
            "Whole-body": True,
            "Battery model": {},
            "Eval overrides": dict(action_execution_stride=6, policy_target_hz=20, n_action_steps=25),
            "Server metadata": dict(
                checkpoint="/root/pi05_am_bench_lemon_wholebody/wholebody116-2gpu-fullft-10000-seed0/10000",
                dataset_id="am_bench/lemon_wholebody116",
                serve_seed=2000,
                paired_noise_protocol=paired.PROTOCOL,
                state_dim=25,
                physical_action_dim=12,
            ),
            "Evaluation protocol": dict(
                name="energy_budget",
                pickup_rule="outside_bin_bilateral_after_co_motion_v2",
                initialization_check=dict(duration_s=0.5, max_attempts=3),
                grasp_history_requirement=True,
                delivery_confirm_s=0.3,
                release_force_threshold_n=0.05,
                episode_time_limit_s=None,
            ),
        }
        rows, logs = [], []
        for i in range(count):
            seed = start + i
            reset = dict(
                rollout_idx=i,
                seed=seed,
                passed=True,
                duration_s=0.5,
                accepted=True,
                attempt=1,
                layout_xyz_m=[[1, i, 0], [1, 2, 3]],
            )
            if i == 0 and v == "D1":
                logs.append(dict(reset, passed=False, accepted=False))
                reset["attempt"] = 2
            logs.append(reset)
            success = (v, i) in (("D0", 0), ("D2", 1))
            steps = 450 if success else 451
            n = (steps + 149) // 150
            pickup = success or i == 2
            state = {k: [0.0] * dim for k, dim in STATE.items()}
            state["base_quat"][0] = 1 if v == "D0" else -1
            rows.append(
                dict(
                    rollout_idx=i,
                    success=success,
                    completed=True,
                    executed_steps=steps,
                    termination_reason="success" if success else "battery_depleted",
                    terminal_task_diagnostics=dict(
                        terminal=True,
                        battery_depleted=not success,
                        task_success=success,
                        lemon_in_bin=success,
                        lemon_released=True,
                        delivery_confirmed=success,
                        pickup_verified=pickup,
                    ),
                    wholebody_d=dict(
                        seed=seed,
                        variant=v,
                        first_contact_s=1,
                        milestones={
                            name: dict(elapsed_s=sec, energy_used_j=sec * 1200, rotor_energy_j=sec * 1050)
                            for name, sec in [("first_3s", 3), ("first_contact", 1), ("first_pickup", 2)]
                            if name != "first_pickup" or pickup
                        },
                        first_contact_ee_to_lemon_root_mm=30,
                        first_pickup_s=2 if pickup else None,
                        motion=dict(dict.fromkeys(MOTION, i), steps=steps - 1, first_3s=dict.fromkeys(MOTION, 1)),
                        first_xyz_correction_mm=[0] + [int(v == "D2")] * (n - 1),
                        initial_state=state,
                        image_sha256=v[-1] * 64,
                        noise_sha256=[paired.digest(paired.draw_noise(seed, k)) for k in range(n)],
                    ),
                    battery=dict(
                        elapsed_s=steps / 120,
                        energy_score=0.9 * success,
                        remaining_energy_fraction=0.9 * success,
                        initial_energy_wh=100,
                        energy_used_j=36000 if success else 360000,
                        depleted=not success,
                    ),
                )
            )
        (path / "initialization.jsonl").write_text("".join(json.dumps(x) + "\n" for x in logs))
        (path / "eval_summary.json").write_text(
            json.dumps(dict(metadata=meta, rollouts=rows[::-1], status="completed"))
        )
        (path / "energy_summary.json").write_text(
            json.dumps(dict(completed_trials=count, successful_trials=int(v != "D1")))
        )


@pytest.mark.parametrize("count", [5, 30])
def test_d_report(tmp_path, capsys, count):
    _results(tmp_path, count)
    report(tmp_path)
    console = capsys.readouterr().out
    assert f"WB_D_OK={3*count}" in console and "NA" in console
    results = json.loads((tmp_path / "comparison.json").read_text())["results"]
    assert results["D1"]["energy_per_success_j"] is None
    assert results["D2"]["mean_score"] == pytest.approx(90 / count)
    assert results["D2"]["energy_per_success_j"] == 360000 * (count - 1) + 36000
    assert results["D2"]["wins_vs_D0"] == [2101 if count == 5 else 2201]
    assert results["D2"]["losses_vs_D0"] == [2100 if count == 5 else 2200]
    assert results["D2"]["pickups"] == 2 and results["D1"]["initial_image_differences"] == count
    with (tmp_path / "comparison.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 * count and rows[0]["requests"] == "3" and rows[1]["requests"] == "4"


@pytest.mark.parametrize(
    "issue",
    "seed prompt commit controller retry identity noise count steps pickup state checkpoint blend termination v2 contact milestone".split(),
)
def test_malformed_d_run(tmp_path, capsys, issue):
    _results(tmp_path)
    path = tmp_path / "D1"
    data = json.loads((path / "eval_summary.json").read_text())
    meta, r = data["metadata"], data["rollouts"][0]
    d = r["wholebody_d"]
    if issue == "seed":
        d["seed"] += 1
    elif issue == "prompt":
        meta["Prompt"] = "wrong"
    elif issue == "commit":
        (path / "source_commit.txt").write_text("wrong")
    elif issue == "controller":
        meta["WholeBody D"]["controller"] = "C2"
    elif issue == "retry":
        logs = path / "initialization.jsonl"
        logs.write_text(logs.read_text().replace("[1, 0, 0]", "[2, 0, 0]", 1))
    elif issue == "identity":
        r["rollout_idx"] = 0
    elif issue == "noise":
        d["noise_sha256"][1] = d["noise_sha256"][0]
    elif issue == "count":
        d["noise_sha256"].pop()
    elif issue == "steps":
        r["executed_steps"] -= 1
    elif issue == "pickup":
        d["first_pickup_s"] = 1
    elif issue == "state":
        d["initial_state"]["ee_pos"][1] = 0.003
    elif issue == "checkpoint":
        meta["Server metadata"]["checkpoint"] = "/else" + meta["Server metadata"]["checkpoint"]
    elif issue == "blend":
        d["first_xyz_correction_mm"][1] = 3
    elif issue == "termination":
        r["termination_reason"] = "timeout"
    elif issue == "milestone":
        d["milestones"]["first_3s"]["elapsed_s"] = 3.1
    elif issue == "contact":
        d["first_contact_s"] = -1
    elif issue == "v2":
        meta["Evaluation protocol"]["grasp_history_requirement"] = False
    (path / "eval_summary.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        report(tmp_path)
    assert not (tmp_path / "comparison.json").exists()
    assert "WB_D_OK" not in capsys.readouterr().out
