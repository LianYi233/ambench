# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise paired 120 Hz logs and phase summaries without an Isaac Lab installation."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wb_b_metrics
from wb_b_plans import make_plans
from wb_replay_sim import metrics


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture()
def logs() -> tuple[list[dict], list[dict]]:
    trace = []
    summary = []
    linear = np.zeros((360, 12), dtype=np.float32)
    linear[:, 3] = 1
    linear[:, 7] = np.sin(np.arange(360) / 50)
    linear[:, 0] = np.maximum(0, np.arange(360) - 149) / 1024
    for name, cmd in make_plans(linear).items():
        tag = dict(episode=0, seed=2000, variant=name)
        power = np.full(360, 10.0)
        power[::6] = 20.0
        power[[0, 6]] = [100, 200]
        power[[150, 156, 300, 306]] = [100, 200, 300, 400]
        dv = np.linspace(0.002, 0.013, 360, dtype=np.float32).astype(np.float64)
        summary.append(
            dict(
                tag,
                **metrics(power, dv),
                base_tracking_p95_mm=4,
                base_angular_dv_p95_rad_s=0.15,
                joint_dv_p95_rad_s=0.04,
                ee_dv_p95_m_s=0.011,
            )
        )
        for i in range(360):
            row = dict(
                tag, step=i + 1, time_s=(i + 1) / 120, phase=i % 6 + 1, rotor_w=power[i], dv_m_s=dv[i], base_pos_0=0.3
            )
            row.update({f"cmd_{j}": x for j, x in enumerate(cmd[i])})
            trace.append(row)
    return trace, summary


def test_phases_and_medians(tmp_path, logs, capsys):
    trace, summary = logs
    _write(tmp_path / "trace.csv", trace)
    _write(tmp_path / "summary.csv", summary)
    wb_b_metrics.report(tmp_path)
    assert "B3" in capsys.readouterr().out
    with (tmp_path / "phases.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 16
    b0 = {row["phase"]: row for row in rows if row["variant"] == "B0"}
    assert {k: int(v["steps"]) for k, v in b0.items()} == dict(start=2, replan=4, interior=54, rest=300)
    assert [int(row["cmd_steps"]) for row in b0.values()] == [1, 4, 54, 299]
    assert [float(row["rotor_mean_w"]) for row in b0.values()] == [150, 250, 20, 10]
    assert sum(float(row["rotor_energy_j"]) for row in b0.values()) == pytest.approx(summary[0]["rotor_mean_w"] * 3)
    # At step 151 a slope change should be detected despite the chunk boundary.
    assert float(b0["replan"]["cmd_dv_mean_mm_s"]) == pytest.approx(120000 / 1024 / 4)
    assert float(b0["interior"]["cmd_dv_mean_mm_s"]) == 0
    result = json.loads((tmp_path / "medians.json").read_text())
    assert result["scene_count"] == 1
    assert result["median"]["B1"]["phase_replan_w"] == 250
    wb_b_metrics.report(tmp_path)  # CLI re-check is idempotent.


@pytest.mark.parametrize(
    "issue",
    ["seed", "missing", "duplicate", "phase", "time", "nonfinite", "summary", "knot", "gripper", "arm", "no_treatment"],
)
def test_invalid_replay_fails_before_reporting(tmp_path, logs, issue):
    trace, summary = logs
    if issue == "seed":
        summary[0]["seed"] += 1
    elif issue == "missing":
        trace.pop()
    elif issue == "duplicate":
        summary.append(summary[-1])
    elif issue == "phase":
        trace[2]["phase"] = 2
    elif issue == "time":
        trace[27]["time_s"] = 1
    elif issue == "nonfinite":
        trace[50]["base_pos_0"] = np.nan
    elif issue == "summary":
        summary[-1]["rotor_first_w"] += 1
    elif issue == "no_treatment":
        for i in range(360, len(trace)):
            for j in range(12):
                trace[i][f"cmd_{j}"] = trace[i % 360][f"cmd_{j}"]
    elif issue == "knot":
        trace[360 + 11]["cmd_0"] += 0.01
    elif issue == "gripper":
        trace[-3]["cmd_11"] = 1
    else:
        trace[360 + 7]["cmd_7"] += 0.1
    _write(tmp_path / "trace.csv", trace)
    _write(tmp_path / "summary.csv", summary)
    with pytest.raises(ValueError):
        wb_b_metrics.report(tmp_path)
    assert not (tmp_path / "phases.csv").exists()


def test_paired_differences_use_same_scene_before_median():
    scenes = {(i, i + 2000) for i in range(3)}
    summaries = {}
    for ep, seed in scenes:
        for name in ("B0", "B1", "B2", "B3"):
            value = [100, 200, 500][ep] if name == "B0" else [90, 400, 190][ep]
            summaries[ep, seed, name] = np.full((1, 10), value)
    result = wb_b_metrics._paired(summaries, scenes)["B3"]
    assert result["median_delta"]["rotor_mean_w"] == -10
    assert result["lower_count"]["rotor_mean_w"] == 2
