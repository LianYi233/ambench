# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Replay and tail the evaluator's CSV and JSONL layouts without starting Isaac."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from telemetry import Telemetry

_HEADER = "trial_id,env_index,step,energy_used_wh,remaining_wh,soc,power_w,elapsed_s\r\n"
_METADATA = {
    "Num envs": 1,
    "Requested rollouts": 3,
    "Battery model": {"capacity_wh": 100},
    "Server metadata": {"checkpoint": "/tmp/experiment/10000"},
}


def _line(**fields) -> str:
    return json.dumps(fields) + "\n"


def _tracking(episode: int, step: int) -> str:
    return _line(
        event="timestep",
        rollout_idx=episode,
        batch_env_index=0,
        record={
            "timestep": step,
            "dt": 1 / 120,
            "actual": {"base_pos": [0.0, 0.1, 1.23 + episode], "gripper_width_m": 0.087},
            "control": {"base_tilt_rad": math.pi / 12},
            "error": {"ee_pos_norm_m": 0.014},
            "gripper_contacts": {"gripper_contact_force_n": [0, 0]},
        },
    )


class TelemetryTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "tracking").mkdir()
        self.tracking = self.root / "tracking" / "tracking.jsonl"
        self.steps = self.root / "energy_steps.csv"
        self.trials = self.root / "energy_trials.jsonl"
        self.summary = self.root / "eval_summary.json"
        self.diagnostics = self.root / "task_diagnostics.jsonl"
        self.store = Telemetry(self.root)

    def test_delivery_and_score(self) -> None:
        # The battery starts at 80% of rated capacity, while the score uses
        # the fraction of *initial usable* energy. Do not conflate the two.
        self.tracking.write_text(_line(event="run_metadata", metadata=_METADATA) + _tracking(0, 1))
        self.steps.write_text(_HEADER + "".join(f"0,0,{i},0,80,0.8,1234,{i / 120}\r\n" for i in range(121)), newline="")
        self.diagnostics.write_text(
            "".join(
                _line(
                    rollout_idx=0,
                    time_s=i / 120,
                    gripper_contact_force_n=[2.1 if 3 <= i <= 70 else 0, 2.2 if 4 <= i <= 70 else 0],
                    gripper_width_m=0.045,
                    lemon_grasped_and_detached=i >= 5,
                    lemon_in_bin=i >= 72,
                    lemon_released=i < 3 or i > 70,
                    delivery_confirmed=i == 120,
                )
                for i in range(1, 121)
            )
        )
        self.trials.write_text(
            _line(
                trial_id=0,
                success=True,
                completed=True,
                termination_reason="success",
                battery={"soc": 0.72, "remaining_wh": 72, "energy_used_wh": 8, "elapsed_s": 1, "energy_score": 0.9},
            )
            + _line(trial_id=1, success=False, completed=True, termination_reason="battery_depleted", energy_score=0)
            + _line(trial_id=2, success=False, completed=False, termination_reason="interrupted", energy_score=0)
        )
        overview = self.store.overview()
        self.assertEqual((overview["requested"], overview["completed"], overview["successes"]), (3, 2, 1))
        self.assertEqual((overview["capacity_wh"], overview["score"], overview["model"]), (100, 45, "experiment/10000"))
        self.assertIsNone(overview["episodes"][2]["score"])

        episode = self.store.episode(0)
        samples = episode["samples"]
        self.assertLessEqual(len(samples), 22)
        self.assertEqual(samples[0]["soc"], 80)
        contact = next(s for s in samples if s["t"] == 0.025)
        self.assertEqual((contact["left"], contact["right"], contact["width"]), (2.1, 0, 45))
        both = next(s for s in samples if s["t"] == 0.033333)
        self.assertEqual((both["left"], both["right"]), (2.1, 2.2))
        self.assertAlmostEqual(contact["tilt"], 15)
        self.assertEqual((contact["height"], contact["error"], contact["power"]), (1.23, 14, 1234))
        end = samples[-1]
        self.assertTrue(end["confirmed"])
        self.assertEqual((end["soc"], end["wh"], end["remaining_wh"], episode["score"]), (72, 8, 72, 90))
        self.assertEqual(
            [(e["type"], e["t"]) for e in episode["events"]],
            [
                ("contact", 0.025),
                ("bilateral", 0.033333),
                ("grasped", 0.041667),
                ("released", 0.591667),
                ("in_bin", 0.6),
                ("success", 1),
            ],
        )
        json.dumps(episode, allow_nan=False)

    def test_running_partial_tails_and_rollover(self) -> None:
        self.assertEqual(self.store.overview()["status"], "waiting")
        self.steps.write_text(_HEADER + "0,0,0,0,100,1,0,0\r\n0,0,1,0.5,99.")
        self.diagnostics.write_text('{"rollout_idx":0,"time_s":')
        first = self.store.episode(0)
        self.assertEqual(first["status"], "running")
        self.assertEqual([s["t"] for s in first["samples"]], [0])
        with self.steps.open("a") as stream:
            stream.write("5,0.995,1200,0.05\r\n")
        with self.diagnostics.open("a") as stream:
            stream.write('0.05,"gripper_width_m":0.043}\n')
        (sample,) = self.store.episode(0, since=0)["samples"]
        self.assertEqual((sample["t"], sample["soc"], sample["width"]), (0.05, 99.5, 43))
        self.assertEqual(self.store.episode(0, since=0.05)["samples"], [])
        self.trials.write_text(_line(trial_id=0, completed=True, success=False, termination_reason="battery_depleted"))
        with self.steps.open("a") as stream:
            stream.write("1,0,0,0,100,1,0,0\r\n")
        self.assertEqual(self.store.episode(0)["status"], "battery_depleted")
        self.assertEqual(self.store.episode(1)["samples"][0]["soc"], 100)

    def test_legacy_summary_only_terminal_battery(self) -> None:
        record = {
            "rollout_idx": 0,
            "success": False,
            "termination_reason": "timeout",
            "battery": {"soc": 0.89, "elapsed_s": 30},
        }
        self.summary.write_text(_line(status="completed", metadata=_METADATA, rollouts=[record]))
        self.tracking.write_text(_tracking(0, 1) + _tracking(0, 3598))
        episode = self.store.episode(0)
        self.assertIsNone(episode["score"])
        self.assertIsNone(episode["samples"][0]["soc"])
        self.assertIsNone(episode["samples"][0]["in_bin"])
        self.assertEqual(episode["samples"][-1]["soc"], 89)
        self.assertEqual(episode["events"], [{"type": "timeout", "t": 30}])

    def test_select_nonconsecutive_episodes_without_mixing_data(self) -> None:
        self.steps.write_text(
            _HEADER + "".join(f"{i},0,{s},1,99,0.99,{i * 100 + s},{s}\n" for i in range(30) for s in range(4))
        )
        self.tracking.write_text(
            _line(event="run_metadata", metadata=_METADATA)
            + "".join(_tracking(i, s * 120) for i in range(30) for s in range(1, 4))
            + _line(event="run_summary")
        )
        self.trials.write_text("".join(_line(trial_id=i, completed=True, success=True) for i in range(30)))
        for i in (29, 0, 18, 9, 1):
            samples = self.store.episode(i)["samples"]
            self.assertEqual([row["power"] for row in samples], [i * 100 + s for s in range(4)])
            self.assertAlmostEqual(samples[1]["height"], 1.23 + i)
        with self.assertRaises(KeyError):
            self.store.episode(30)

    def test_resolve_video_paths_and_reject_parallel_runs(self) -> None:
        videos = self.root / "videos"
        videos.mkdir()
        scene = videos / "pi-eval-scene_camera-env0-eps5-TRUE.mp4"
        scene.touch()
        (videos / "pi-eval-ee_camera-env0-eps5.mp4").touch()
        (videos / "pi-eval-branch_camera-env0-eps5.mp4").symlink_to(scene)
        (videos / "pi-eval-scene_camera-env1-eps6-FALSE.mp4").touch()
        (videos / ".pi-eval-ee_camera-env0-xxx.partial.mp4").touch()
        (videos / "other.mp4").touch()
        entries = self.store.overview()["episodes"]
        self.assertEqual([(e["id"], e["cameras"]) for e in entries], [(5, ["scene_camera", "ee_camera"])])
        self.assertEqual(self.store.video(5, "scene_camera"), scene)
        with self.assertRaises(KeyError):
            self.store.video(5, "../../other")
        self.summary.write_text(_line(metadata={"Num envs": 2}))
        with self.assertRaises(ValueError):
            self.store.overview()
