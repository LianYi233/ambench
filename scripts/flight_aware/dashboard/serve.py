# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Read-only loopback server for one AM-Bench evaluation directory."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import BinaryIO
from urllib.parse import parse_qs

if __package__:
    from .telemetry import Telemetry
else:
    from telemetry import Telemetry

_ASSETS = Path(__file__).resolve().parent
_ROOT = _ASSETS.parents[2]
_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
_JSON = "application/json; charset=utf-8"


def results_directory(directory: Path | None) -> Path:
    """Pin the evaluation at startup so videos cannot silently switch runs."""
    if directory is None:
        with _open_file(_ROOT / "results/latest_energy_eval_dir.txt") as pointer:
            name = pointer.read().decode().strip()
        if not name or "\n" in name:
            raise ValueError("无效的评测路径，请用 --results 指定评测目录。")
        directory = _ROOT / name
    directory = Path(os.path.abspath(directory.expanduser()))
    if not directory.is_dir() or directory.resolve() != directory:
        raise ValueError(f"请指定存在且不含符号链接的评测目录 {directory}")
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description="AM-Bench 柠檬采摘监测台")
    parser.add_argument("--results", type=Path, help="评测目录，默认为 results/latest_energy_eval_dir.txt 指向的目录")
    parser.add_argument("--port", type=int, default=8765, help="本地端口，默认 8765")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port 必须在 1 到 65535 之间")
    try:
        with DashboardServer(args.results, args.port) as server:
            print(f"评测目录  {server.data.root}\n监测页面  http://127.0.0.1:{args.port}/", flush=True)
            server.serve_forever()
    except FileNotFoundError:
        parser.error("找不到最近一次评测，请用 --results 指定评测目录。")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        pass


class DashboardServer(ThreadingHTTPServer):
    """Serialize access to the incremental log reader, leaving network writes independent."""

    def __init__(self, results: Path | None, port: int = 8765) -> None:
        self.data = Telemetry(results_directory(results))
        self.lock = threading.Lock()
        super().__init__(("127.0.0.1", port), _Handler)


def _open_file(path: Path) -> BinaryIO:
    """Open a regular file without following symlinks, including the camera folder."""
    if not path.is_file() or path.resolve() != path:
        raise FileNotFoundError(path)
    folder = os.open(path.parent, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
    finally:
        os.close(folder)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise FileNotFoundError(path)
    return os.fdopen(fd, "rb")


def _byte_range(header: str, size: int) -> tuple[int, int] | None:
    """Parse a single inclusive HTTP byte range, including open ends and suffixes."""
    match = re.fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})", header.strip(), re.IGNORECASE)
    if not match or size == 0 or not any(match.groups()):
        return None
    first, last = match.groups()
    if not first:
        start, end = max(0, size - int(last)), size - 1
    else:
        start, end = int(first), min(int(last), size - 1) if last else size - 1
    return (start, end) if start <= end else None


class _Handler(BaseHTTPRequestHandler):
    server: DashboardServer
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 30

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        # Live polls run several times per second.
        if isinstance(code, int) and code >= 400:
            super().log_request(code, size)

    def _headers(self, status: int, mime: str, length: int, content_range: str = "") -> None:
        self.send_response(status)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self' blob:; "
            "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        if status != 204:
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(length))
        if mime == "video/mp4":
            self.send_header("Accept-Ranges", "bytes")
        if content_range:
            self.send_header("Content-Range", content_range)
        self.end_headers()

    def _respond(self, status: int, body: bytes = b"", mime: str = _JSON) -> None:
        self._headers(status, mime, len(body))
        if self.command != "HEAD" and body:
            self.wfile.write(body)

    def _json(self, data: dict, status: int = 200) -> None:
        self._respond(status, json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode())

    def _video(self, path: Path) -> None:
        with _open_file(path) as video:
            size = os.fstat(video.fileno()).st_size
            start, count, status, content_range = 0, size, 200, ""
            if "Range" in self.headers:
                bounds = _byte_range(",".join(self.headers.get_all("Range")), size)
                if bounds is None:
                    self._headers(416, "video/mp4", 0, f"bytes */{size}")
                    return
                start, end = bounds
                count, status, content_range = end - start + 1, 206, f"bytes {start}-{end}/{size}"
            self._headers(status, "video/mp4", count, content_range)
            if self.command != "HEAD" and count:
                # Scrubbing or switching cameras can cancel an in-flight request.
                try:
                    sent = self.connection.sendfile(video, offset=start, count=count)
                    if sent < count:
                        self.close_connection = True
                except OSError:
                    self.close_connection = True

    def handle(self) -> None:
        # Browsers cancel keep-alive connections when switching recordings.
        try:
            super().handle()
        except ConnectionError:
            self.close_connection = True

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        if "Transfer-Encoding" in self.headers or any(n != "0" for n in self.headers.get_all("Content-Length", [])):
            self.close_connection = True
            self._json({"error": "只接受不带请求体的读取请求。"}, 400)
            return
        if not re.fullmatch(r"(?:localhost|127\.0\.0\.1)(?::[0-9]{1,5})?", self.headers.get("Host", ""), re.I):
            self._json({"error": "仅限本机访问。"}, 403)
            return
        route, _, query = self.path.partition("?")
        try:
            params = parse_qs(query, keep_blank_values=True, max_num_fields=8)
            key = "after" if route == "/api/live" else "since"
            (value,) = params.get(key, ["-1"])
            cursor = float(value)
            if not math.isfinite(cursor):
                raise ValueError
        except ValueError:
            self._json({"error": "无效的时间参数。"}, 400)
            return

        try:
            if route in _FILES:
                name, mime = _FILES[route]
                with _open_file(_ASSETS / name) as asset:
                    self._respond(200, asset.read(), mime)
            elif route == "/api/live":
                try:
                    with _open_file(self.server.data.root / ".dashboard/live.json") as live:
                        snapshot = json.load(live)
                except FileNotFoundError:
                    self._respond(204)
                    return
                if snapshot["updated_at"] <= cursor:
                    self._respond(204)
                else:
                    self._json(snapshot)
            elif route == "/api/overview":
                with self.server.lock:
                    overview = self.server.data.overview()
                self._json(overview)
            elif episode := re.fullmatch(r"/api/episode/([0-9]{1,9})", route):
                with self.server.lock:
                    data = self.server.data.episode(int(episode[1]), cursor)
                self._json(data)
            elif video := re.fullmatch(r"/api/video/([0-9]{1,9})/([a-z_]{1,32})", route):
                with self.server.lock:
                    path = self.server.data.video(int(video[1]), video[2])
                self._video(path)
            else:
                self._json({"error": "找不到请求的资源。"}, 404)
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except (KeyError, FileNotFoundError):
            self._json({"error": "没有对应的回合或文件。"}, 404)
        except (OSError, ValueError, TypeError, AttributeError, OverflowError, csv.Error):
            self._json({"error": "无法读取评测数据，请检查单环境评测的日志格式。"}, 422)


if __name__ == "__main__":
    main()
