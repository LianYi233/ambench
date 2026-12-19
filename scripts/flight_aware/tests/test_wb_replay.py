# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the WholeBody command comparison and matched replay."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wb_replay as replay


def _raw(n: int = 365) -> np.ndarray:
    commands = np.zeros((n, 12), dtype=np.float32)
    commands[:, 0] = np.arange(n) / 512
    commands[:, 3] = 1
    commands[:, 7] = np.arange(n) / 1024
    commands[:, 11] = np.where(np.arange(n) < 60, 1, -1)
    return commands


def test_constant_speed_separates_delay_and_has_no_chunk_reset():
    raw = _raw()
    paths = replay.aligned_paths(raw)
    # The last incomplete 5 frames and the last 5 frames past the last knot have no eligible endpoint.
    assert paths["A0"].shape == (355, 12)
    for m in paths.values():
        np.testing.assert_allclose(m[::6], raw[:360:6])
        np.testing.assert_allclose(m[:, :3], raw[:355, :3])
    metrics = replay.measure(raw)
    for key in ("A1", "A2"):
        assert metrics[key]["all_dv_rms_mm_s"] < 1e-8
        assert metrics[key]["base_aligned_p95_mm"] == pytest.approx(0)
        assert metrics[key]["base_clock_p95_mm"] == pytest.approx(5 * 1000 / 512)
        assert metrics[key]["ee_aligned_p95_mm"] == pytest.approx(0)


def test_pchip_changes_only_position_and_retains_knots():
    raw = _raw()
    raw[:, 1] = np.sin(np.arange(len(raw)) * 0.04)
    raw[6::12, 3] = -1
    paths = replay.aligned_paths(raw)
    a1, a2 = paths["A1"], paths["A2"]
    np.testing.assert_array_equal(a1[:, 3:], a2[:, 3:])
    np.testing.assert_allclose(np.abs(a1[:, 3]), 1)
    np.testing.assert_array_equal(a1[::6], a2[::6])
    np.testing.assert_allclose(a1[55:61, 11], np.linspace(1, -1, 7)[1:])
    for i in range(0, len(a2) - 1, 6):
        lo, hi = sorted(a1[[i, i + 6], 1])
        assert np.all((lo <= a2[i : i + 7, 1]) & (a2[i : i + 7, 1] <= hi))
    m = replay.measure(raw)
    assert m["A1"]["first_dv_rms_mm_s"] > m["A0"]["first_dv_rms_mm_s"] * 4
    assert m["A1"]["other_dv_rms_mm_s"] < 1e-7
    assert m["A2"]["first_dv_rms_mm_s"] < m["A1"]["first_dv_rms_mm_s"]
    assert m["A2"]["all_dv_rms_mm_s"] < m["A1"]["all_dv_rms_mm_s"]


def _dataset(tmp_path: Path) -> tuple[Path, dict]:
    root = tmp_path / "lemon_wholebody116"
    (root / "meta").mkdir(parents=True)
    (root.parent / ".lemon_wholebody116-ik").mkdir()
    rows = []
    for i in range(116):
        rows.append(
            dict(
                output_episode_index=i,
                source_id="original80" if i < 80 else "supplement36",
                source_episode_index=i if i < 80 else i - 80,
                condition="stable" if i >= 80 else "original_scripted",
                trial_id=i,
                raw_frames=365,
                logical_frames=60,
                wholebody_ik={"raw_steps": 365, "max_target_fk_m": i * 1e-5},
            )
        )
    m = dict(
        status="ready",
        repo_id=replay.DATASET,
        action_semantics="base_joint_absolute",
        label_method="kinematic_replay",
        target_hz=20,
        total_episodes=116,
        episode_mapping=rows,
        export_content_sha256="fixture",
    )
    replay.write_json(root / "joint_training_manifest.json", m)
    replay.write_json(root / "meta/info.json", dict(fps=20, features={"actions": {"shape": [12]}}, total_episodes=116))
    return root, m


def _save(root: Path, row: dict, commands: np.ndarray) -> None:
    cache = root.parent / ".lemon_wholebody116-ik" / f"{row['output_episode_index']:03d}.npz"
    np.savez(cache, commands=commands, report=json.dumps(row["wholebody_ik"]))


def test_manifest_provenance_and_invalid_cache(tmp_path):
    root, m = _dataset(tmp_path)
    row = replay.load_manifest(root)["episode_mapping"][80]
    with pytest.raises(FileNotFoundError, match="080.npz"):
        replay.load_commands(root, row)
    _save(root, row, _raw())
    np.testing.assert_array_equal(replay.load_commands(root, row), _raw())
    with pytest.raises(ValueError, match="mismatch"):
        replay.load_commands(root, {**row, "wholebody_ik": {}})
    for col, value in [(3, 0), (0, np.nan)]:
        commands = _raw()
        commands[9, col] = value
        _save(root, row, commands)
        with pytest.raises(ValueError, match="Invalid 120 Hz"):
            replay.load_commands(root, row)
    m["episode_mapping"][80]["source_episode_index"] = 1
    replay.write_json(root / "joint_training_manifest.json", m)
    with pytest.raises(ValueError, match="mapping"):
        replay.load_manifest(root)


def test_cli_and_bad_downsample(tmp_path, monkeypatch, capsys):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    root, m = _dataset(tmp_path)
    folder = root / "data/chunk-000"
    folder.mkdir(parents=True)
    raw = _raw()
    for idx in (0, 80):
        _save(root, m["episode_mapping"][idx], raw)
        table = pa.table(dict(frame_index=np.arange(60), episode_index=np.full(60, idx), actions=raw[:360:6].tolist()))
        pq.write_table(table, folder / f"episode_{idx:06d}.parquet")
    monkeypatch.setattr(replay, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["wb_replay", "--root", str(root), "--episodes", "0", "80"])
    replay.main()
    assert "OFFLINE_OK=2" in capsys.readouterr().out
    out = next((tmp_path / "results").iterdir())
    assert set(replay.read_json(out / "summary.json")["by_source"]) == {"original80", "supplement36"}
    assert len((out / "episodes.csv").read_text().splitlines()) == 7
    raw[12, 0] += 1
    _save(root, m["episode_mapping"][0], raw)
    with pytest.raises(ValueError, match="disagree"):
        replay.main()


def test_stable_trial_matching_rejects_changed_log_and_perturbation(tmp_path):
    import wb_replay_sim as sim

    root, m = _dataset(tmp_path)
    row = m["episode_mapping"][80]
    row.update(trial_id=4, pair_seed=6543, scene_signature="layout_X")
    trial = dict(
        trial_id=4,
        saved_episode_index=0,
        condition="stable",
        pair_seed=6543,
        scene_signature="layout_X",
        success=True,
        intervention={"applied": False},
        initial_scene={"lemon_pos": [0, 0, 1]},
    )
    path = root / "diversity_trials.jsonl"
    path.write_text(json.dumps({"trial_id": 0}) + "\n" + json.dumps(trial) + "\n")
    m["raw_session_paths"] = {"supplement36": str(root)}
    files = {path.name: sim.file_digest(path)}
    m["source_pools"] = [{"source_id": "supplement36", "source_files": files}]
    assert sim.stable_cases(m, 1) == [(row, trial["initial_scene"])]
    trial["intervention"]["applied"] = True
    path.write_text(json.dumps(trial) + "\n")
    with pytest.raises(ValueError, match="differs"):
        sim.stable_cases(m, 1)
    files[path.name] = sim.file_digest(path)
    with pytest.raises(ValueError, match="mapping"):
        sim.stable_cases(m, 1)


def test_matched_physics_phase_and_first_interval():
    import wb_replay_sim as sim

    raw = _raw()
    linear = np.vstack([np.tile(raw[0], (5, 1)), replay.aligned_paths(raw)["A1"]]).astype(np.float32)
    linear[:5, 0] = np.arange(-5, 0)
    plans = sim.plans(raw, linear)
    for name in ("A0_delay", "A1", "A2"):
        np.testing.assert_array_equal(plans[name][:6], linear[:6])
        np.testing.assert_allclose(plans[name][5::6], raw[:360:6])
    np.testing.assert_array_equal(plans["A0_delay"][5:], raw[:355])
    np.testing.assert_array_equal(plans["A0"], raw[:360])
    power = np.tile([7, 1, 1, 1, 1, 1], 60)
    result = sim.metrics(power, power / 100)
    assert result["rotor_first_w"] == 7
    assert result["rotor_rest_w"] == 1
    assert result["rotor_mean_w"] == 2
    assert result["dv_p95_m_s"] == pytest.approx(0.07)


def test_state_and_layout_guards(tmp_path):
    from types import SimpleNamespace

    import wb_replay_sim as sim

    class Tensor:
        def __init__(self, values):
            self.values = np.asarray(values)

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    scene = dict(
        base_pos=[0, 0, 1],
        base_quat=[-1, 0, 0, 0],
        arm_joint_pos=[0] * 4,
        lemon_pos=[1, 0, 1],
        container_pos=[2, 0, 0],
        lime_positions=[[1, 1, 1]],
    )
    log = dict(accepted=True, seed=123, layout_xyz_m=[[1, 0, 1], [2, 0, 0], [1, 1, 1]])
    (tmp_path / "initialization.jsonl").write_text(json.dumps(log) + "\n")
    env = SimpleNamespace(
        scene=SimpleNamespace(env_origins=[Tensor([0, 0, 0])]), actions=[Tensor([0, 0, 1, 1] + [0] * 8)]
    )
    start = {"base_pos": np.array(scene["base_pos"])}
    sim._check_start(env, tmp_path, scene, start, None)
    with pytest.raises(RuntimeError, match="Unmatched"):
        sim._check_start(env, tmp_path, scene, {"base_pos": np.zeros(3)}, start)
    scene["lemon_pos"][0] += 0.1
    with pytest.raises(RuntimeError, match="layout"):
        sim._check_start(env, tmp_path, scene, start, start)


def test_replay_samples_cumulative_power_and_aborts_on_contact(monkeypatch):
    import csv
    import io
    from types import SimpleNamespace

    import wb_replay_sim as sim

    state = {k: np.zeros(3) for k in sim.FIELDS}
    state["base_lin_vel"] = np.zeros(3)
    app = SimpleNamespace(is_running=lambda: True, is_exiting=lambda: False)
    battery = SimpleNamespace(snapshot=lambda: {"rotor_energy_j": [0]})
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(as_tensor=lambda x, **kwargs: x, float32=np.float32))
    monkeypatch.setattr(sim, "_state", lambda obs: obs)
    tick = 0
    force = np.zeros((1, 2))

    def step(action):
        nonlocal tick
        tick += 1
        obs = {**state, "base_pos": action[0, :3], "base_lin_vel": np.array([0.001 * tick, 0, 0])}
        info = {
            "battery": {"rotor_energy_j": [tick * 2.0]},
            "task_diagnostics": {"pose_valid": [True], "gripper_contact_force_n": force},
        }
        return obs, None, np.array([False]), np.array([False]), info

    env = SimpleNamespace(battery=battery, device="cpu", sim=SimpleNamespace(is_stopped=lambda: False), step=step)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=[])
    result = sim._run(env, app, state, _raw(360), {"variant": "A0"}, writer)
    assert result["rotor_first_w"] == result["rotor_rest_w"] == 240
    assert result["base_tracking_p95_mm"] == 0
    assert result["dv_p95_m_s"] == pytest.approx(0.001)
    assert len(stream.getvalue().splitlines()) == 361
    force[0, 1] = 0.06
    with pytest.raises(RuntimeError, match="contact"):
        sim._run(env, app, state, _raw(360), {"variant": "A0"}, writer)
