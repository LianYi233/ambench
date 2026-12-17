# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise the actual video writer without loading Isaac recording imports."""

from __future__ import annotations

import ast
import gc
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import imageio.v2 as imageio
import numpy as np
import pytest


def _writer_type():
    source = Path(__file__).resolve().parents[2] / "ambench" / "recording" / "video.py"
    module = ast.parse(source.read_text(encoding="utf-8"))
    writer = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "_EpisodeVideoWriter")
    namespace = {
        "gc": gc,
        "logger": logging.getLogger(__name__),
        "Callable": Callable,
        "Path": Path,
        "Any": Any,
        "uuid4": uuid4,
        "np": np,
        "DEPTH_SUFFIX": "_depth",
    }
    exec(compile(ast.Module(body=[writer], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["_EpisodeVideoWriter"]


def test_streaming_encodes_decodable_mp4_without_retaining_frames(tmp_path: Path) -> None:
    writer = _writer_type()(tmp_path, output_format="mp4", streaming=True, frame_skip=2)
    for step in range(120):
        frame = np.full((32, 48, 3), step, dtype=np.uint8)
        writer.add_step({"scene_camera": frame})
        assert not writer._frames
        assert len(writer._streams) == 1
    assert writer.has_data
    writer.finalize_episode(7)
    assert not writer.has_data
    video_path = tmp_path / "video-scene_camera-env0-eps7.mp4"
    with imageio.get_reader(video_path, format="FFMPEG") as reader:
        assert reader.count_frames() == 60
        assert reader.get_data(0).shape == (32, 48, 3)
    assert not list(tmp_path.glob("*.partial.mp4"))
    writer.add_step({"scene_camera": np.zeros((32, 48, 3), dtype=np.uint8)})
    writer.finalize_episode(8)
    assert (tmp_path / "video-scene_camera-env0-eps8.mp4").is_file()


def test_streaming_keeps_existing_episode_and_closes_encoders_on_conflict(tmp_path: Path) -> None:
    target = tmp_path / "video-scene_camera-env0-eps2.mp4"
    target.write_bytes(b"existing")
    writer = _writer_type()(tmp_path, output_format="mp4", streaming=True)
    writer.add_step({"scene_camera": np.zeros((32, 48, 3), dtype=np.uint8)})
    with pytest.raises(RuntimeError, match="finalize"):
        writer.finalize_episode(2)
    assert target.read_bytes() == b"existing"
    assert not writer._streams
    assert list(tmp_path.glob("*.partial.mp4"))


def test_streaming_rejects_buffered_only_format(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mp4"):
        _writer_type()(tmp_path, output_format="gif", streaming=True)
