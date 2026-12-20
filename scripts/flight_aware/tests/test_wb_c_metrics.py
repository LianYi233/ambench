# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Test paired closed-loop reports without a simulator or policy server."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wb_c_metrics import report
from wb_replay_sim import metrics


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture()
def logs(tmp_path):
    traces, summaries = [], []
    for ep in range(3):
        for j in range(4):
            tag = dict(episode=ep, seed=93000 + ep, variant=f"C{j}")
            power = np.full(360, (90, 400, 190)[ep] if j else (100, 200, 500)[ep], dtype=float)
            # Peaks include the last step BEFORE each new plan and the final step in the window.
            power[[11, 149, 161, 299, 311, 312]] += [120, 240, 360, 480, 600, 720]
            speed = np.full(360, 0.1, dtype=np.float32)
            if j == 2:
                speed[149:152] = 0.04
            dv = np.abs(np.diff(speed, prepend=speed[:1])).astype(float)
            summaries.append(
                dict(
                    tag,
                    **metrics(power, dv),
                    base_tracking_p95_mm=4,
                    base_angular_dv_p95_rad_s=0.1,
                    joint_dv_p95_rad_s=0.05,
                    ee_dv_p95_m_s=0.01,
                )
            )
            for i in range(360):
                row = dict(tag, step=i + 1, time_s=(i + 1) / 120, phase=i % 6 + 1, rotor_w=power[i], dv_m_s=dv[i])
                row.update({f"cmd_{k}": 0 for k in range(12)})
                row.update(cmd_0=(j + 1) * i / 1000, cmd_3=1)
                for field in ("base_lin_vel", "ee_pos", "lemon_pos"):
                    row.update({f"{field}_{k}": 0 for k in range(3)})
                row.update(base_lin_vel_2=speed[i], ee_pos_0=(j + 1) * i / 1000, lemon_pos_0=0.659, lemon_pos_1=0.4)
                traces.append(row)
    _write(tmp_path / "trace.csv", traces)
    _write(tmp_path / "summary.csv", summaries[::-1])
    return traces, summaries


def test_windows_and_paired_progress(tmp_path, logs, capsys):
    raw = (tmp_path / "summary.csv").read_bytes()
    report(tmp_path)
    assert "相对 C0" in capsys.readouterr().out
    assert (tmp_path / "summary.csv").read_bytes() == raw
    with (tmp_path / "windows.csv").open() as stream:
        windows = list(csv.DictReader(stream))
    assert len(windows) == 48
    scene = {row["window"]: row for row in windows if row["variant"] == "C0" and row["episode"] == "0"}
    assert [int(r["steps"]) for r in scene.values()] == [12, 18, 18, 312]
    assert [float(r["rotor_energy_j"]) for r in scene.values()] == [11, 20, 24, 266]
    payload = json.loads((tmp_path / "medians.json").read_text())
    assert payload["scene_count"] == 3
    assert payload["median"]["C0"]["ee_end_distance_mm"] == pytest.approx(500)
    assert payload["median"]["C1"]["ee_path_mm"] == pytest.approx(718)
    assert payload["median"]["C2"]["seam_base_slow_ms"] == 25
    assert payload["median"]["C2"]["seam_base_dv_peak_mm_s"] == pytest.approx(60)
    assert payload["median"]["C2"]["seam_base_dv_rms_mm_s"] == pytest.approx(60 * np.sqrt(2 / 36))
    # Pair each seed before reducing, even when summary rows are in reverse order.
    pair = payload["paired_vs_C0"]["C1"]
    assert pair["median_delta"]["rotor_energy_j"] == -30
    assert pair["lower_count"]["rotor_energy_j"] == 2
    for row in payload["scenes"]:
        m = row["metrics"]
        assert m["start_energy_j"] + m["seam_energy_j"] + m["rest_energy_j"] == pytest.approx(m["rotor_energy_j"])


@pytest.mark.parametrize("issue", ["seed", "missing", "nonfinite", "summary", "duplicate"])
def test_invalid_logs_rejected_before_writing(tmp_path, logs, issue):
    trace, summaries = logs
    if issue == "seed":
        for row in [*trace, *summaries]:
            row["seed"] += 1
    elif issue == "missing":
        trace.pop(305)
    elif issue == "nonfinite":
        trace[-1]["ee_pos_2"] = np.nan
    elif issue == "summary":
        summaries[0]["rotor_mean_w"] += 1
    else:
        summaries.append(summaries[-1])
    _write(tmp_path / "trace.csv", trace)
    _write(tmp_path / "summary.csv", summaries)
    with pytest.raises(ValueError):
        report(tmp_path)
    assert not (tmp_path / "windows.csv").exists()
    assert not (tmp_path / "medians.json").exists()
