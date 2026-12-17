# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise preview encoding without importing Isaac's recording package."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

_SOURCE = Path(__file__).resolve().parents[2] / "ambench" / "recording" / "live_preview.py"
_SPEC = importlib.util.spec_from_file_location("live_preview", _SOURCE)
_PREVIEW = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_PREVIEW)


class TestLivePreview(unittest.TestCase):
    def setUp(self) -> None:
        output = TemporaryDirectory()
        self.addCleanup(output.cleanup)
        self.preview = _PREVIEW.LivePreview(Path(output.name))
        self.addCleanup(self.preview.close)
        self.images = {
            "scene_camera": np.full((48, 64, 3), (255, 0, 0), dtype=np.uint8),
            "ee_camera": np.full((48, 64, 3), (0, 255, 0), dtype=np.uint8),
        }
        self.obs = {"policy": [{"base_pos": np.array([1.0, 2.0, 3.0])}]}
        self.info = {
            "battery": {"elapsed_s": np.array([1.5]), "soc": [0.93], "depleted": [False]},
            "task_diagnostics": {"gripper_contact_force_n": [[1.0, 1.1]], "lemon_in_bin": [False]},
            "task_success": [False],
        }

    def snapshot(self) -> dict:
        self.preview._pending.result(timeout=5.0)
        return json.loads(self.preview.path.read_text(encoding="utf-8"))

    def test_camera_and_measurements_are_copied_from_one_step(self) -> None:
        self.preview.update(2, self.images, self.obs, self.info, terminal=False)
        self.images["scene_camera"].fill(0)
        self.obs["policy"][0]["base_pos"].fill(0)
        self.info["battery"]["elapsed_s"].fill(0)
        frame = self.snapshot()
        self.assertEqual(frame["episode_id"], 2)
        self.assertEqual(frame["step"], 1)
        self.assertEqual(frame["time_s"], 1.5)
        self.assertEqual(frame["image_time_s"], 1.5)
        self.assertEqual(frame["flight"]["base_pos"], [1.0, 2.0, 3.0])
        self.assertEqual(frame["task_diagnostics"]["gripper_contact_force_n"], [1.0, 1.1])
        for channel, camera in enumerate(("scene_camera", "ee_camera")):
            encoded = frame["images"][camera]
            self.assertTrue(encoded.startswith("data:image/jpeg;base64,"))
            jpeg = base64.b64decode(encoded.split(",")[1])
            with Image.open(io.BytesIO(jpeg)) as decoded:
                self.assertGreater(decoded.getpixel((0, 0))[channel], 240)
        self.assertEqual(list(self.preview.path.parent.iterdir()), [self.preview.path])

    def test_terminal_uses_final_measurements_and_avoids_reset_frames(self) -> None:
        self.preview.update(0, self.images, self.obs, self.info, terminal=False)
        first = self.snapshot()
        self.info["battery"]["elapsed_s"][0] = 1.6
        self.info["task_success"] = [True]
        self.images["ee_camera"].fill(0)
        self.preview.update(0, self.images, {}, self.info, terminal=True)
        end = self.snapshot()
        self.assertEqual(end["images"], first["images"])
        self.assertEqual(end["image_time_s"], 1.5)
        self.assertEqual(end["time_s"], 1.6)
        self.assertTrue(end["task_success"] and end["terminal"])
        self.assertEqual(end["flight"], {})
        self.preview.update(1, self.images, {}, self.info, terminal=True)
        other = self.snapshot()
        self.assertEqual(other["step"], 1)
        self.assertFalse(other["images"])
        self.assertIsNone(other["image_time_s"])

    def test_malformed_sample_does_not_break_recording_or_replace_good_snapshot(self) -> None:
        self.preview.update(0, self.images, self.obs, self.info, terminal=False)
        original = self.snapshot()
        with self.assertLogs("live_preview", level="WARNING"):
            self.preview.update(1, self.images, self.obs, {"battery": {"soc": None}}, terminal=False)
        self.assertEqual(self.snapshot(), original)


if __name__ == "__main__":
    unittest.main()
