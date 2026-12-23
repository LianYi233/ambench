# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Verify one-seed resume validation and complete paired W0–W4 reporting."""

import csv
import json
import sys
from pathlib import Path

import pytest
from test_controlled_delivery import FAR, FREE, IN, OVER, sample
from test_ik_w_report import _results as _v2_results

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wb_c_noise as paired
from controlled_delivery import PROTOCOL, ControlledDelivery
from ik_w import CHECKPOINT, RULES
from ik_w_v3_report import audit_seed, report, validate_trial

CKPT = "/models" + CHECKPOINT
COMMIT = "a" * 40


def _delivery(row: dict, variant: str) -> None:
    # W0 succeeds. W2 slips outside the bin and later lands in it. W3 confirms
    # delivery exactly as the battery empties. W1 and W4 never pick up.
    steps = row["executed_steps"]
    metric = ControlledDelivery()
    if variant in ("W0", "W2", "W3"):
        log = row["ik_w"]
        log["first_pickup_s"] = 2
        log["milestones"]["first_pickup"] = dict(elapsed_s=2, energy_used_j=2400, rotor_energy_j=2100)
        release = 401 if variant == "W2" else steps - 36
        for step in range(1, release):
            sample(metric, pickup=step >= 240, center=FAR if variant == "W2" else OVER)
        for step in range(release, steps + 1):
            sample(
                metric,
                center=FAR if variant == "W2" and step == release else IN,
                width=0.05,
                command=0.2,
                forces=FREE,
                confirmed=step >= (438 if variant == "W2" else steps),
            )
    row["controlled_delivery"] = d = metric.summary()
    row["terminal_task_diagnostics"].update(
        pickup_verified=d["first_pickup_s"] is not None,
        controlled_delivery_confirmed=d["controlled"],
        lemon_in_bin=d["first_v2_s"] is not None,
        delivery_confirmed=d["first_v2_s"] is not None,
    )


def _results(root: Path, seed: int) -> Path:
    target = root / f"seed-{seed}"
    target.mkdir()
    _v2_results(target, count=1)
    for variant in RULES:
        path = target / variant
        data = json.loads((path / "eval_summary.json").read_text())
        meta, row = data["metadata"], data["rollouts"][0]
        meta["Seed"] = seed
        meta["Evaluation protocol"].update(success=PROTOCOL["name"], controlled_delivery=PROTOCOL)
        log = row["ik_w"]
        log.update(
            seed=seed,
            noise_sha256=[paired.digest(paired.draw_noise(seed, k)) for k in range(len(log["noise_sha256"]))],
        )
        _delivery(row, variant)
        (path / "eval_summary.json").write_text(json.dumps(data))
        records = (path / "initialization.jsonl").read_text().splitlines()
        (path / "initialization.jsonl").write_text(
            "".join(json.dumps(dict(json.loads(x), seed=seed)) + "\n" for x in records)
        )
        energy = {k: row[k] for k in ("completed", "success", "termination_reason", "executed_steps", "battery")}
        energy.update(trial_id=0, env_index=0, energy_score=row["battery"]["energy_score"])
        (path / "energy_trials.jsonl").write_text(json.dumps(energy) + "\n")
    return target


def test_combined_report(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    seeds = [2402, 2401]
    for seed in seeds:
        folder = _results(tmp_path, seed)
        for v in RULES:
            validate_trial(folder / v, v, seed, CKPT, COMMIT)
    report(tmp_path, seeds, CKPT, COMMIT)
    assert "IK_W_V3_OK=10" in capsys.readouterr().out
    assert "滑落入盒" in (tmp_path / "comparison.txt").read_text()
    summary = json.loads((tmp_path / "comparison.json").read_text())
    assert summary["settings"]["Seeds"] == seeds and "Seed" not in summary["settings"]
    results = summary["results"]
    assert results["W0"]["successes"] == results["W0"]["v2_successes"] == 2
    assert results["W1"]["delivery_status_counts"]["no_pickup"] == 2
    slip = results["W2"]
    assert slip["v2_only_seeds"] == slip["losses_vs_W0"] == slip["v2_earlier_stop_seeds"] == seeds
    assert slip["v2_successes"] == slip["delivery_status_counts"]["accidental_in_bin"] == 2
    assert slip["energy_per_success_j"] is None and slip["mean_score"] == 0
    ties = results["W3"]
    assert ties["controlled_depletion_ties"] == ties["v2_confirmations"] == 2
    assert ties["successes"] == ties["v2_successes"] == ties["mean_score"] == 0
    with (tmp_path / "comparison.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10
    assert [(int(r["rollout_idx"]), int(r["seed"])) for r in rows if r["variant"] == "W4"] == list(enumerate(seeds))
    assert all(r["source_rollout_idx"] == "0" for r in rows)


def test_staged_attempt(tmp_path: Path) -> None:
    path = (_results(tmp_path, 2400) / "W0").rename(tmp_path / "staging")
    validate_trial(path, "W0", 2400, CKPT, COMMIT)
    with pytest.raises(ValueError):
        validate_trial(path, "W0", 2400, CKPT, "b" * 40)
    with pytest.raises(ValueError):
        validate_trial(path, "W0", 2400, "/other" + CHECKPOINT, COMMIT)
    with pytest.raises(ValueError):
        validate_trial(path, "W0", 2401, CKPT, COMMIT)
    with pytest.raises(ValueError):
        validate_trial(path, "W1", 2400, CKPT, COMMIT)


def test_single_seed_start_and_clock_checks(tmp_path: Path) -> None:
    folder = _results(tmp_path, 2400)
    file = folder / "W0" / "eval_summary.json"
    data = json.loads(file.read_text())
    log = data["rollouts"][0]["ik_w"]
    log["first_pickup_s"] += 1e-8
    file.write_text(json.dumps(data))
    reference, groups = audit_seed(folder, 2400, CKPT, COMMIT)
    assert reference["Seed"] == 2400 and len(groups) == 5
    with pytest.raises(ValueError):
        audit_seed(folder, 2400, CKPT, "b" * 40)
    log["initial_state"]["arm_joint_pos"][0] = 0.1
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Unmatched initial"):
        audit_seed(folder, 2400, CKPT, COMMIT)


@pytest.mark.parametrize(
    "issue",
    "v2 criteria energy noise terminal status command zone hold timing confirmation pickup counts".split(),
)
def test_reject_invalid_attempt(tmp_path: Path, capsys: pytest.CaptureFixture, issue: str) -> None:
    path = _results(tmp_path, 2400) / "W0"
    file = path / "eval_summary.json"
    data = json.loads(file.read_text())
    p, row = data["metadata"]["Evaluation protocol"], data["rollouts"][0]
    d = row["controlled_delivery"]
    if issue == "v2":
        p["success"] = "old"
    elif issue == "criteria":
        p["controlled_delivery"]["hold_s"] = 0
    elif issue == "energy":
        file2 = path / "energy_trials.jsonl"
        file2.write_text(file2.read_text() * 2)
    elif issue == "noise":
        row["ik_w"]["noise_sha256"][0] = "a" * 64
    elif issue == "terminal":
        row["terminal_task_diagnostics"]["controlled_delivery_confirmed"] = False
    elif issue == "status":
        d["status"] = "early_slip"
    elif issue == "command":
        d["last_release"]["command_rise"] = 0.0
    elif issue == "zone":
        d["last_release"]["in_zone"] = False
    elif issue == "hold":
        d["first_hold_s"] = 2.01
    elif issue == "timing":
        d["release_s"] = d["last_release"]["time_s"] = d["confirmed_s"] - 0.1
    elif issue == "confirmation":
        d["confirmed_s"] = None
    elif issue == "pickup":
        d["first_pickup_s"] = None
    elif issue == "counts":
        d["release_count"] = 99
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        validate_trial(path, "W0", 2400, CKPT, COMMIT)
    with pytest.raises(ValueError):
        report(tmp_path, [2400], CKPT, COMMIT)
    assert not list(tmp_path.glob("comparison.*"))
    assert "IK_W_V3_OK" not in capsys.readouterr().out


def test_reject_mixed_or_duplicate_seeds(tmp_path: Path) -> None:
    _results(tmp_path, 2400)
    folder = _results(tmp_path, 2401)
    for variant in RULES:
        file = folder / variant / "eval_summary.json"
        data = json.loads(file.read_text())
        data["metadata"]["Battery model"]["idle_power_w"] = 42
        file.write_text(json.dumps(data))
    for seeds in ([], [2400, 2400], [2400, 2401]):
        with pytest.raises(ValueError):
            report(tmp_path, seeds, CKPT, COMMIT)
    assert not list(tmp_path.glob("comparison.*"))
