# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Bundle selected rollouts into an offline HTML file with embedded MP4 tracks."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

if __package__:
    from .serve import results_directory
    from .telemetry import Telemetry
else:
    from serve import results_directory
    from telemetry import Telemetry

_ASSETS = Path(__file__).resolve().parent


def export_replay(output: Path, data: dict, videos: dict[int, dict[str, Path]]) -> None:
    """Copy video data in chunks and escape all embedded log strings."""
    if output.suffix.lower() != ".html":
        raise ValueError("请指定 .html 输出文件。")
    page = (_ASSETS / "index.html").read_text(encoding="utf-8")
    css = (_ASSETS / "style.css").read_text(encoding="utf-8")
    code = (_ASSETS / "app.js").read_text(encoding="utf-8")
    page = page.replace('<link rel="stylesheet" href="style.css" />', f"<style>{css}</style>")
    head, tail = page.split('<script src="app.js"></script>')
    config = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    with output.open("x", encoding="utf-8") as stream:
        try:
            stream.write(head + "<script>window.__REPLAY__=" + config + ";\n")
            stream.write("window.__REPLAY__.video={};\n")
            for index, cameras in videos.items():
                stream.write(f"window.__REPLAY__.video[{index}]={{}};\n")
                for name, path in cameras.items():
                    stream.write(f'window.__REPLAY__.video[{index}][{json.dumps(name)}]="')
                    with path.open("rb") as video:
                        while chunk := video.read(3 * 1024 * 1024):
                            stream.write(base64.b64encode(chunk).decode("ascii"))
                    stream.write('";\n')
            stream.write("</script>\n<script>" + code + "</script>" + tail)
        except (OSError, KeyboardInterrupt):
            output.unlink(missing_ok=True)
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description="导出可离线播放的单文件 HTML")
    parser.add_argument("--results", type=Path, help="评测目录，默认选最近一次能耗评测")
    parser.add_argument("--episodes", nargs="+", type=int, required=True, help="原始回合编号，从 0 开始")
    parser.add_argument("--out", type=Path, required=True, help="新建的 .html 文件路径")
    args = parser.parse_args()
    try:
        store = Telemetry(results_directory(args.results))
        overview = store.overview()
        overview["episodes"] = [row for row in overview["episodes"] if row["id"] in args.episodes]
        episodes = {}
        videos = {}
        for index in dict.fromkeys(args.episodes):
            episode = store.episode(index)
            if episode["status"] == "running" or not episode["cameras"]:
                raise ValueError(f"回合 {index} 尚未结束或没有可用的录像。")
            episodes[index] = episode
            videos[index] = {key: store.video(index, key) for key in episode["cameras"]}
        export_replay(args.out, {"overview": overview, "episodes": episodes}, videos)
        print(args.out.resolve())
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"请检查回合编号、录像和输出路径。{exc}")


if __name__ == "__main__":
    main()
