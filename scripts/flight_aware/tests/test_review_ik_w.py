# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Check v2 historical review, command alignment, evidence gaps and manual slip overrides."""

import csv
import json
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review_ik_w import GROUPS, ControlledDelivery, review


def _pilot(root: Path, *, full: bool = True) -> None:
    for group in GROUPS:
        folder = root / group
        folder.mkdir(parents=True)
        meta = {
            "IK W": {"variant": group},
            "Action semantics": "ee_absolute",
            "Seed": 2300,
            "Num envs": 1,
            "Requested rollouts": 5,
            "Evaluation protocol": {
                "success": "verified_pickup_then_lemon_inside_bin_and_released",
                "pickup_rule": "outside_bin_bilateral_after_co_motion_v2",
                "delivery_confirm_s": 0.3,
                "release_force_threshold_n": 0.05,
            },
            "Eval overrides": dict(action_execution_stride=6, policy_target_hz=20, n_action_steps=25),
        }
        records, logs = [], []
        windows = ["variant,seed,start_step,end_step,gripper_cmd"]
        for i in range(5):
            success = i != 4
            steps = 107
            for step in range(1, steps + 1):
                held = success and 5 <= step <= 60
                final = step == steps
                frame = dict(
                    rollout_idx=i,
                    env_index=0,
                    timestep=step,
                    time_s=step / 120,
                    pose_valid=True,
                    pickup_verified=success and step >= 5,
                    lemon_grasped_and_detached=success and step >= 5,
                    lemon_center_container=[0, 0, 0.21 if step < 71 or not success else 0.09],
                    container_goal_min_m=[-0.2, -0.14, 0],
                    container_goal_max_m=[0.2, 0.14, 0.17],
                    lemon_in_bin=success and step >= 71,
                    gripper_contact_force_n=[1.1, 1.2] if held else [0.0, 0.0],
                    gripper_width_m=0.042 + min(0.035, max(0, step - 54) * 0.001),
                    lemon_released=not held,
                    delivery_confirmed=success and final,
                    task_success=success and final,
                    terminal=final,
                    battery_depleted=not success and final,
                )
                logs.append(json.dumps(frame))
            for start in range(0, steps, 6):
                command = -0.97 if start < 48 or i == 0 else 0.78
                windows.append(f"{group},{2300+i},{start},{min(start+6,steps)},{command}")
            records.append(
                dict(
                    rollout_idx=i,
                    completed=True,
                    success=success,
                    terminal_task_diagnostics=frame,
                    executed_steps=steps,
                    ik_w=dict(variant=group, seed=2300 + i, first_pickup_s=5 / 120 if success else None),
                    termination_reason="success" if success else "battery_depleted",
                )
            )
        data = dict(metadata=meta, rollouts=records[::-1], status="completed")
        (folder / "eval_summary.json").write_text(json.dumps(data))
        (folder / "ik_weights.csv").write_text("\n".join(windows))
        if full:
            (folder / "task_diagnostics.jsonl").write_text("\n".join(logs))


def test_archive_is_read_only_and_missing_data_is_unknown(tmp_path):
    old, archive = tmp_path / "old", tmp_path / "ik_w_results.tar.gz"
    _pilot(old, full=False)
    with tarfile.open(archive, "w:gz") as bundle:
        for f in old.glob("*/*"):
            bundle.add(f, arcname=f.relative_to(old))
    out = tmp_path / "review"
    result = review(archive, out, ["W2:2300"])
    assert not result["full_logs"] and result["count"] == 25
    assert result["groups"]["W2"]["confirmed_slip"] == 1
    assert result["groups"]["W2"]["missing_diagnostics"] == 3
    assert result["groups"]["W2"]["v2_failure"] == 1
    assert json.loads((out / "review.json").read_text())["confirmed_slips"] == ["W2:2300"]
    with (out / "review.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 25 and rows[10]["review"] == "confirmed_slip"
    assert rows[10]["open_crossings"] == "0" and rows[11]["open_crossings"] == "1"
    with pytest.raises(FileExistsError):
        review(archive, out, [])


def test_per_step_replay(tmp_path, monkeypatch):
    old = tmp_path / "old"
    _pilot(old)
    captured = []
    update = ControlledDelivery.update

    def capture(self, row, command):
        if row["rollout_idx"] == 1:
            captured.append(command)
        return update(self, row, command)

    monkeypatch.setattr(ControlledDelivery, "update", capture)
    result = review(old, tmp_path / "review", ["W2:2300"])
    assert captured[48:54] == pytest.approx([-0.97 + (0.78 + 0.97) * i / 6 for i in range(1, 7)])
    assert result["full_logs"] and result["count"] == 25
    assert result["trials"][0]["review"] == "unverified"
    assert result["trials"][1]["review"] == "supported"
    assert result["trials"][1]["first_open_s"] == 48 / 120
    assert result["trials"][4]["review"] == "v2_failure"
    assert result["trials"][10]["review"] == "confirmed_slip"
    assert result["trials"][10]["replay"]["controlled"] is False


@pytest.mark.parametrize("slips", [["W5:2301"], ["W2:2299"], ["W2:2304"], ["W2:2301", "W2:2301"]])
def test_bad_override(tmp_path, slips):
    _pilot(tmp_path / "old", full=False)
    with pytest.raises(ValueError):
        review(tmp_path / "old", tmp_path / "new", slips)
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("file", ["task_diagnostics.jsonl", "ik_weights.csv"])
@pytest.mark.parametrize("problem", ["gap", "extra", "truncated"])
def test_invalid_trace(tmp_path, file, problem):
    old = tmp_path / "old"
    _pilot(old)
    path = old / "W1" / file
    rows = path.read_text().splitlines()
    if problem == "gap":
        rows.pop(12)
    elif problem == "extra":
        rows.append(rows[-1])
    else:
        rows.pop()
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError):
        review(old, tmp_path / "new", [])
    assert not (tmp_path / "new").exists()
