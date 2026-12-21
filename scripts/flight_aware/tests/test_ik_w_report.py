# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Audit EE-Flight allocation, grasp evidence, paired starts, and common random numbers."""

import csv
import json
import math
import sys
from pathlib import Path

import pytest
from test_wb_d_report import _results as _d_results

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wb_c_noise as paired
from ik_w import RULES
from ik_w_report import report


def _results(root: Path, count: int = 5) -> None:
    # Use the same v2 evidence, varying request counts and rejected resets as D.
    fixture = root / "fixture"
    fixture.mkdir()
    _d_results(fixture, count)
    start = {1: 2290, 5: 2300, 30: 2400}[count]
    for variant, rule in RULES.items():
        path = root / variant
        path.mkdir()
        src = fixture / ("D" + variant[1] if variant == "W0" or (count > 1 and variant == "W2") else "D1")
        for name in ("source_commit.txt", "launcher_exit_code.txt", "energy_summary.json"):
            (path / name).write_text((src / name).read_text())
        resets = [json.loads(line) for line in (src / "initialization.jsonl").read_text().splitlines()]
        (path / "initialization.jsonl").write_text(
            "".join(json.dumps(dict(x, seed=start + x["rollout_idx"])) + "\n" for x in resets)
        )
        data = json.loads((src / "eval_summary.json").read_text())
        meta = data["metadata"]
        del meta["WholeBody D"]
        meta.update({
            "Seed": start,
            "IK W": dict(variant=variant, rule=rule),
            "Whole-body": False,
            "Force-aware": False,
            "Flight-aware": True,
        })
        meta["Server metadata"].update(
            checkpoint="/models/pi05_am_bench_lemon_ee_flight/joint116-2gpu-fullft-10000-seed0/10000",
            dataset_id="am_bench/lemon_flight116",
            input_variant="ee-flight",
            action_representation="ee_local_relative",
            state_dim=21,
            physical_action_dim=8,
            force_aware=False,
            flight_aware=True,
        )
        for row in data["rollouts"]:
            log = row["ik_w"] = row.pop("wholebody_d")
            del log["first_xyz_correction_mm"]
            seed = start + row["rollout_idx"]
            log["initial_state"]["ee_quat"][0] = 1
            r = {"W0": 0, "W1": -1, "W2": 1, "W3": -0.45, "W4": 0.32}[variant]
            spread = 0.1 if variant in ("W3", "W4") else 0
            log.update(
                seed=seed,
                variant=variant,
                noise_sha256=[paired.digest(paired.draw_noise(seed, k)) for k in range(len(log["noise_sha256"]))],
                allocation=dict(
                    steps=row["executed_steps"],
                    min_r=r - spread,
                    mean_r=r,
                    max_r=r + spread,
                    first_3s_mean_r=r,
                    mean_base_weight=6 * math.exp(r) * math.cosh(spread),
                    mean_joint_weight=0.1 * math.exp(-r) * math.cosh(spread),
                    base_path_m=1.2,
                    arm_path_rad=0.9,
                    first_3s_base_path_m=0.5,
                    first_3s_arm_path_rad=0.3,
                ),
            )
        (path / "eval_summary.json").write_text(json.dumps(data))


@pytest.mark.parametrize("count", [1, 5, 30])
def test_w_report(tmp_path, capsys, count):
    _results(tmp_path, count)
    report(tmp_path)
    assert f"IK_W_OK={5*count}" in capsys.readouterr().out
    results = json.loads((tmp_path / "comparison.json").read_text())["results"]
    assert results["W1"]["energy_per_success_j"] is None
    assert results["W2"]["allocation"]["mean_r"] == 1
    assert results["W3"]["initial_image_differences"] == count
    assert results["W3"]["mean_r_span"] == pytest.approx(0.2)
    if count == 5:
        assert results["W2"]["wins_vs_W0"] == results["W2"]["pickup_wins_vs_W0"] == [2301]
        assert results["W2"]["losses_vs_W0"] == results["W2"]["pickup_losses_vs_W0"] == [2300]
    with (tmp_path / "comparison.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5 * count
    assert rows[-1]["first_3s_arm_path_rad"] == "0.3"


@pytest.mark.parametrize(
    "issue",
    "variant rule seeds dimensions checkpoint controller noise contact state weight range mean count path".split(),
)
def test_malformed_w(tmp_path, capsys, issue):
    _results(tmp_path)
    path = tmp_path / "W1" / "eval_summary.json"
    data = json.loads(path.read_text())
    meta, log = data["metadata"], data["rollouts"][0]["ik_w"]
    a = log["allocation"]
    if issue == "variant":
        log["variant"] = "W3"
    elif issue == "rule":
        meta["IK W"]["rule"] = RULES["W2"]
    elif issue == "seeds":
        meta["Seed"] = 2100
    elif issue == "dimensions":
        meta["Server metadata"]["state_dim"] = 25
    elif issue == "checkpoint":
        meta["Server metadata"]["checkpoint"] = "/models/wrong"
    elif issue == "controller":
        meta["Whole-body"] = True
    elif issue == "noise":
        log["noise_sha256"].pop()
    elif issue == "contact":
        log["first_contact_s"] = -1
    elif issue == "state":
        log["initial_state"]["arm_joint_pos"][0] += 0.1
    elif issue == "weight":
        a["mean_joint_weight"] = 0.1
    elif issue == "range":
        a["max_r"] = 0.5
    elif issue == "mean":
        a["first_3s_mean_r"] = float("nan")
    elif issue == "count":
        a["steps"] -= 1
    elif issue == "path":
        a["first_3s_base_path_m"] = 2
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        report(tmp_path)
    assert not (tmp_path / "comparison.json").exists()
    assert "IK_W_OK" not in capsys.readouterr().out
