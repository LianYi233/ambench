# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Offline regression tests using the evaluation writers without Isaac Lab or Torch."""

import csv
import json
import math
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
SOURCE = SCRIPTS.parents[1] / "source"
sys.path.insert(0, str(SCRIPTS))
import wb_diagnose as diag

EnergyLog = runpy.run_path(str(SOURCE / "ambench/ambench/energy_logging.py"))["EnergyLog"]
TaskDiagnosticsLog = runpy.run_path(str(SOURCE / "ambench_learn/ambench_learn/eval/protocol.py"))["TaskDiagnosticsLog"]


def snapshot(t: float) -> dict:
    """Change power at first contact (1 s) and the 10 s reporting boundary."""
    rotor = 100 * t + 100 * max(t - 0.5, 0) + 300 * max(t - 10, 0)
    arm = 30 * t + 20 * max(t - 10, 0)
    total = rotor + arm + 10 * t
    return dict(
        rotor_energy_j=[rotor],
        arm_energy_j=[arm],
        idle_energy_j=[10 * t],
        energy_used_j=[total],
        energy_used_wh=[total / 3600],
        remaining_wh=[100 - total / 3600],
        soc=[1 - total / 360000],
        elapsed_s=[t],
        depleted=[False],
        power_w=[0],
        rotor_power_w=[0],
        arm_power_w=[0],
        idle_power_w=[0],
    )


def make_run(root: Path, wholebody: bool) -> None:
    energy = EnergyLog(root, model={})
    task = TaskDiagnosticsLog(root / "task_diagnostics.jsonl")
    metadata = {
        "Requested rollouts": 6,
        "Whole-body": wholebody,
        "Server metadata": {"input_variant": "wholebody" if wholebody else "ee-flight"},
        "Tracking sampling": {"stride": 2, "criteria_and_battery_rate_hz": 2},
        "Evaluation protocol": {
            "name": "energy_budget",
            "grasp_history_requirement": True,
            "release_force_threshold_n": 0.05,
        },
    }
    rows = []
    tracking = []
    for i in range(6):
        success = i == 4
        energy.start(i, 0, snapshot(0))
        for step in range(1, 25):
            t = step / 2
            energy.sample(i, snapshot(t))
            final = step == 24
            if i == 5 and step == 2:
                continue
            forces = [0.1 if i else 0.05, 0.2 if i >= 2 else 0] if 2 <= step <= 6 else [0, 0]
            last = task.sample(
                rollout_idx=i,
                env_index=0,
                timestep=step,
                time_s=t,
                terminal=final,
                task_success=success and final,
                battery_depleted=not success and final,
                snapshot=dict(
                    gripper_contact_force_n=[forces],
                    pickup_verified=[i in (3, 4) and step >= 4],
                    lemon_grasped_and_detached=[i in (3, 4) and step >= 3],
                    pose_valid=[True],
                    lemon_in_bin=[i in (0, 4) and step >= 12],
                ),
            )
            if not final and (step == 1 or step % 2 == 0):
                control = dict(
                    base_cmd_step_rot_rad=math.pi / 180 if step > 1 else None,
                    motor_thrust_limits=[0, 23],
                    motor_thrusts=[-1 if step == 2 else 0, 23, 1, 1, 1, 1],
                )
                tracking.append(
                    json.dumps(
                        dict(event="timestep", rollout_idx=i, record=dict(timestep=step, dt=0.5, control=control))
                    )
                )
        b = energy.finish(
            i, success=success, termination_reason="success" if success else "battery_depleted", completed=True
        )
        rows.append(dict(rollout_idx=i, success=success, executed_steps=24, terminal_task_diagnostics=last, battery=b))
    energy.close()
    task.close()
    (root / "tracking").mkdir()
    (root / "tracking/tracking.jsonl").write_text("\n".join(tracking), encoding="utf-8")
    (root / "eval_summary.json").write_text(
        json.dumps(dict(metadata=metadata, status="completed", rollouts=rows)), encoding="utf-8"
    )


def test_evidence_and_power(tmp_path: Path) -> None:
    make_run(tmp_path, True)
    rows, _ = diag.read_run(tmp_path, "wholebody")
    assert [r["stage"] for r in rows] == list(diag.STAGES)
    assert rows[0]["final_in_bin"] and "first_contact_s" not in rows[0]
    assert "first_both_s" not in rows[1] and rows[2]["first_both_s"] == 1
    assert rows[3]["first_pickup_s"] == 2
    assert "post10_fail_w" not in rows[4]
    assert "first_contact_s" not in rows[5] and "outside_pct" not in rows[5]
    assert rows[2]["precontact_w"] == 140
    assert rows[2]["rotor10_w"] == 195 and rows[2]["arm10_w"] == 30 and rows[2]["p10_w"] == 235
    assert rows[2]["post10_fail_rotor_w"] == 500 and rows[2]["post10_fail_arm_w"] == 50
    assert rows[2]["post10_fail_w"] == 560
    assert rows[2]["cmd_rot_deg"] == pytest.approx(1)
    assert rows[2]["outside_pct"] == pytest.approx(100 / 11)


def test_missing_fields_and_reversed_roles(tmp_path: Path) -> None:
    make_run(tmp_path, False)
    with pytest.raises(ValueError, match="不匹配"):
        diag.read_run(tmp_path, "wholebody")
    file = tmp_path / "task_diagnostics.jsonl"
    records = file.read_text().splitlines()
    first = json.loads(records[0])
    del first["pose_valid"]
    records[0] = json.dumps(first)
    file.write_text("\n".join(records))
    rows, _ = diag.read_run(tmp_path, "ee-flight")
    assert rows[0]["stage"] == diag.STAGES[-1]


def test_cli_and_missing_logs(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    make_run(old, False)
    make_run(new, True)
    (old / "task_diagnostics.jsonl").unlink()
    (old / "energy_steps.csv").unlink()
    (new / "tracking/tracking.jsonl").unlink()
    out = tmp_path / "details.csv"
    cmd = [
        sys.executable,
        "-I",
        "-S",
        str(SCRIPTS / "wb_diagnose.py"),
        "--old",
        str(old),
        "--new",
        str(new),
        "--csv",
        str(out),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert "日志不足，无法细分  4" in result.stdout
    with out.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12 and rows[1]["p10_w"] == "NA" and rows[10]["outside_pct"] == "NA"
    assert rows[1]["first_both_s"] == "NA" and rows[10]["first_pickup_s"] == "2.0"
    saved = out.read_bytes()
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    assert out.read_bytes() == saved


def test_simulation_and_tracking_rates(tmp_path: Path) -> None:
    """Reproduce the evaluation launcher's 120 Hz logging and stride of 12."""
    rows = {
        0: dict(
            first_contact_s=5.0,
            first_contact_step=600,
            success=False,
            elapsed_s=20,
            energy_used_j=40000,
            rotor_energy_j=38000,
            arm_energy_j=1800,
        )
    }
    path = tmp_path / "energy_steps.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("trial_id", "step", "elapsed_s", "energy_used_j", "rotor_energy_j", "arm_energy_j"))
        for step in range(1201):
            t = step / 120
            writer.writerow((0, step, t, 1200 * t if step < 600 else 1500 * t, 1400 * t, 90 * t))
    diag.energy(path, rows, 120)
    assert rows[0]["p3_w"] == 1200
    assert rows[0]["precontact_w"] == pytest.approx(1200)
    assert rows[0]["post10_fail_w"] == 2500
    path = tmp_path / "tracking.jsonl"
    with path.open("w") as stream:
        for step in [1, *range(12, 1213, 12)]:
            record = dict(
                timestep=step, dt=1 / 120, control=dict(base_cmd_step_rot_rad=0.01), error=dict(base_pos_norm_m=0.003)
            )
            print(json.dumps(dict(event="timestep", rollout_idx=0, record=record)), file=stream)
    diag.tracking(path, rows, 12)
    assert rows[0]["n_tracking10"] == 101
    assert rows[0]["cmd_rot_deg"] == pytest.approx(math.degrees(0.01))
    assert rows[0]["err_pos_mm"] == 3
