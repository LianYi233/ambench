# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Check that the local export works without serving files or interpreting metadata."""

import base64
import tempfile
import unittest
from pathlib import Path

from export import export_replay


class ExportTest(unittest.TestCase):
    def test_self_contained_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            video = folder / "clip.mp4"
            video.write_bytes(b"test clip")
            dest = folder / "demo.html"
            config = {"overview": {"name": "camera </script><script>broken()"}}
            export_replay(dest, config, {23: {"scene_camera": video}})
            html = dest.read_text(encoding="utf-8")
            self.assertNotIn('src="app.js"', html)
            self.assertNotIn('href="style.css"', html)
            self.assertIn("<style>", html)
            self.assertIn(r"camera \u003c/script>", html)
            self.assertIn('video[23]["scene_camera"]', html)
            self.assertIn(base64.b64encode(video.read_bytes()).decode(), html)
            with self.assertRaises(FileExistsError):
                export_replay(dest, {}, {})
            with self.assertRaises(FileNotFoundError):
                export_replay(folder / "missing.html", {}, {0: {"ee_camera": folder / "absent"}})
            self.assertFalse((folder / "missing.html").exists())
