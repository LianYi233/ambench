# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise the dashboard's HTTP endpoints on an ephemeral loopback port."""

import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

import serve

_VIDEO = "/api/video/0/scene_camera"


class DashboardServerTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.run = self.root / "results/run0"
        (self.run / "videos").mkdir(parents=True)
        self.video = self.run / "videos/pi-eval-scene_camera-env0-eps0-TRUE.mp4"
        self.video.write_bytes(b"0123456789")
        self.live = self.run / ".dashboard/live.json"
        self.live.parent.mkdir()
        self.enterContext(patch.object(serve._Handler, "log_request"))
        server = self.enterContext(serve.DashboardServer(self.run, port=0))
        self.assertEqual(server.server_address[0], "127.0.0.1")
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.client = HTTPConnection(*server.server_address, timeout=3)
        self.addCleanup(self.client.close)

    def request(self, path: str, status: int = 200, method: str = "GET", **headers: str) -> tuple[dict, bytes]:
        self.client.request(method, path, headers=headers)
        response = self.client.getresponse()
        data = response.read()
        self.assertEqual(response.status, status, path)
        if method == "HEAD" or status == 204:
            self.assertEqual(data, b"")
        else:
            self.assertEqual(int(response.headers["Content-Length"]), len(data))
        return dict(response.headers), data

    def test_results_directory(self) -> None:
        self.enterContext(patch.object(serve, "_ROOT", self.root))
        pointer = self.root / "results/latest_energy_eval_dir.txt"
        for name in ("results/run0", str(self.run)):
            pointer.write_text(name + "\n")
            self.assertEqual(serve.results_directory(None), self.run)
        pointer.write_text("")
        with self.assertRaises(ValueError):
            serve.results_directory(None)
        link = self.root / "link"
        link.symlink_to(self.run)
        with self.assertRaises(ValueError):
            serve.results_directory(link)

    def test_overview_and_incremental_samples(self) -> None:
        steps = self.run / "energy_steps.csv"
        steps.write_text("trial_id,elapsed_s,soc,power_w\n0,0,1,0\n0,1,.99,1350\n")
        _, overview = self.request("/api/overview")
        self.assertEqual(json.loads(overview)["episodes"][0]["cameras"], ["scene_camera"])
        _, episode = self.request("/api/episode/0?since=0")
        (sample,) = json.loads(episode)["samples"]
        self.assertEqual((sample["t"], sample["soc"], sample["power"]), (1, 99, 1350))
        self.request("/api/episode/1", 404)
        for cursor in ("nan", "inf", "", "0&since=1"):
            self.request(f"/api/episode/0?since={cursor}", 400)
        (self.run / "eval_summary.json").write_text('{"metadata":{"Num envs":2}}')
        self.request("/api/overview", 422)

    def test_live_poll(self) -> None:
        self.request("/api/live", 204)
        payload = {"episode_id": 0, "updated_at": 123.456, "battery": {"soc": 0.95}}
        self.live.write_text(json.dumps(payload))
        _, snapshot = self.request("/api/live?after=123")
        self.assertEqual(json.loads(snapshot), payload)
        self.request("/api/live?after=123.456", 204)
        self.request("/api/live?after=124", 204)
        self.request("/api/live?after=abc", 400)
        self.live.write_text("{")
        self.request("/api/live", 422)

    def test_video_playback_and_seeking(self) -> None:
        headers, raw = self.request(_VIDEO)
        self.assertEqual(raw, self.video.read_bytes())
        self.assertEqual(headers["Content-Type"], "video/mp4")
        self.assertEqual(headers["Accept-Ranges"], "bytes")
        headers, _ = self.request(_VIDEO, method="HEAD")
        self.assertEqual(headers["Content-Length"], "10")
        for requested, expected, content in [
            ("0-0", "0-0", b"0"),
            ("2-4", "2-4", b"234"),
            ("5-", "5-9", b"56789"),
            ("8-1000", "8-9", b"89"),
            ("-3", "7-9", b"789"),
            ("-99", "0-9", b"0123456789"),
        ]:
            headers, body = self.request(_VIDEO, 206, Range=f"bytes={requested}")
            self.assertEqual(body, content)
            self.assertEqual(headers["Content-Range"], f"bytes {expected}/10")
        headers, _ = self.request(_VIDEO, 206, "HEAD", Range="bytes=8-")
        self.assertEqual(headers["Content-Length"], "2")
        for invalid in ("10-", "3-1", "-0", "-", "0-1,3-4", "invalid"):
            headers, _ = self.request(_VIDEO, 416, Range=f"bytes={invalid}")
            self.assertEqual(headers["Content-Range"], "bytes */10")
        self.video.write_bytes(b"")
        self.request(_VIDEO, 416, Range="bytes=0-")

    def test_whitelist_and_symlinks(self) -> None:
        self.enterContext(patch.object(serve, "_ASSETS", self.root))
        for path, filename in (("/", "index.html"), ("/app.js", "app.js"), ("/style.css", "style.css")):
            (self.root / filename).write_text(filename)
            headers, data = self.request(path)
            self.assertEqual(data.decode(), filename)
            self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.request("/", 403, Host="untrusted.example")
        for path in ("/serve.py", "/videos/", "/../app.js", "/api/video/0/%2e%2e", "/api/video/0/../app.js"):
            self.request(path, 404)
        self.request(_VIDEO)
        self.video.unlink()
        self.video.symlink_to(self.root / "index.html")
        self.request(_VIDEO, 404)
        self.live.symlink_to(self.root / "app.js")
        self.request("/api/live", 204)
        (self.root / "style.css").unlink()
        (self.root / "style.css").symlink_to(self.root / "app.js")
        self.request("/style.css", 404)
