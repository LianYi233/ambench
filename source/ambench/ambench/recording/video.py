# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Public video recording wrapper for rollout and evaluation scripts."""

from __future__ import annotations

import gc
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import gymnasium as gym
import numpy as np
import torch

from ambench.utils.image_processing import depth_to_preview_rgb

from .live_preview import LivePreview
from .utils import (
    DEPTH_SUFFIX,
    capture_camera_frames,
    resolve_camera_names,
)

logger = logging.getLogger(__name__)


class RecordVideo(gym.Wrapper):
    """Thin wrapper that records rollout videos from Isaac Lab environments."""

    def __init__(
        self,
        env: gym.Env,
        video_folder: str,
        camera_names: str | list[str] | None = None,
        name_prefix: str = "video",
        fps: int = 30,
        frame_skip: int = 1,
        output_format: str = "gif",
        gc_trigger: Callable[[int], bool] | None = lambda episode: True,
        streaming: bool = False,
    ) -> None:
        super().__init__(env)
        self.video_folder = Path(video_folder).resolve()
        self.video_folder.mkdir(parents=True, exist_ok=True)

        if isinstance(camera_names, str):
            requested_camera_names = [camera_names]
        else:
            requested_camera_names = list(camera_names or [])

        self.camera_names = resolve_camera_names(self.env, requested_camera_names, require_any=True)
        self.name_prefix = name_prefix
        self.num_envs = getattr(self.env.unwrapped, "num_envs", 1)
        self.episode_ids = [-1 for _ in range(self.num_envs)]
        self.recording = False
        self._preview = None
        if os.environ.get("AMBENCH_LIVE_PREVIEW") == "1" and self.num_envs == 1 and streaming:
            self._preview = LivePreview(self.video_folder.parent)
        self._writers = [
            _EpisodeVideoWriter(
                self.video_folder,
                env_id=env_id,
                name_prefix=self.name_prefix,
                fps=fps,
                frame_skip=frame_skip,
                output_format=output_format,
                gc_trigger=gc_trigger,
                streaming=streaming,
            )
            for env_id in range(self.num_envs)
        ]

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.start_recording_episode()
        return obs, info

    def start_recording_episode(self) -> None:
        """Capture frame zero after a reset or an unrecorded initialization hold."""
        was_recording = self.recording
        self.recording = True
        for env_id, writer in enumerate(self._writers):
            if was_recording and writer.has_data:
                writer.finalize_episode(self.episode_ids[env_id])
                self.episode_ids[env_id] += 1
            elif not was_recording:
                self.episode_ids[env_id] += 1
            writer.reset()

        self._capture_frame()

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        if self.recording:
            terminated_np = terminated.detach().cpu().numpy() if torch.is_tensor(terminated) else np.asarray(terminated)
            truncated_np = truncated.detach().cpu().numpy() if torch.is_tensor(truncated) else np.asarray(truncated)
            done_mask = np.logical_or(terminated_np, truncated_np).reshape(-1)

            # Capture the post-step frame before finalizing done envs so the
            # terminal frame stays with the current episode instead of creating
            # a one-frame "next episode" clip.
            images = self._capture_frame()
            if self._preview is not None:
                self._preview.update(self.episode_ids[0], images, obs, info, terminal=bool(done_mask[0]))

            for env_id, writer in enumerate(self._writers):
                if env_id < len(done_mask) and done_mask[env_id]:
                    writer.finalize_episode(self.episode_ids[env_id])
                    self.episode_ids[env_id] += 1
                    writer.reset()

        return obs, reward, terminated, truncated, info

    def close(self):
        if self._preview is not None:
            self._preview.close()
        if self.recording:
            for env_id, writer in enumerate(self._writers):
                if writer.has_data:
                    writer.finalize_episode(self.episode_ids[env_id])
        super().close()

    # AMBENCH_VIDEO_SUCCESS_LABEL
    def label_episode(self, env_id, episode_idx, success):
        if self.episode_ids[env_id] == episode_idx:
            writer = self._writers[env_id]
            writer.finalize_episode(episode_idx)
            self.episode_ids[env_id] += 1
            writer.reset()

        label = "TRUE" if success else "FALSE"
        pattern = f"{self.name_prefix}-*-env{env_id}-eps{episode_idx}.*"

        for src in self.video_folder.glob(pattern):
            if src.suffix not in (".mp4", ".gif"):
                continue

            dst = src.with_name(f"{src.stem}-{label}{src.suffix}")

            if dst.exists():
                raise FileExistsError(dst)

            src.rename(dst)
            logger.info("Labeled video: %s", dst)

    def _capture_frame(self) -> dict[str, np.ndarray]:
        captured_any = False
        first_camera_frames = {}
        for env_id, writer in enumerate(self._writers):
            images = capture_camera_frames(self.env, env_id, self.camera_names, data_types=("rgb", "depth"))
            if env_id == 0:
                first_camera_frames = images
            if images:
                captured_any = True
            writer.add_step(images)

        if not captured_any:
            raise RuntimeError(
                "No video frames were captured from environment sensors."
                f" Requested camera names: {self.camera_names}."
                " Video recording requires at least one valid camera sensor."
            )
        return first_camera_frames


class _EpisodeVideoWriter:
    """Persist one episode, optionally encoding MP4 frames as they arrive."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        env_id: int = 0,
        name_prefix: str = "video",
        fps: int = 30,
        frame_skip: int = 1,
        output_format: str = "gif",
        gc_trigger: Callable[[int], bool] | None = lambda episode: True,
        streaming: bool = False,
    ) -> None:
        self.output_dir = Path(output_dir).resolve()
        self.env_id = env_id
        self.name_prefix = name_prefix
        self.fps = fps
        self.frame_skip = max(1, frame_skip)
        self.output_format = output_format
        self.gc_trigger = gc_trigger
        self.streaming = streaming
        if streaming and output_format != "mp4":
            raise ValueError("Streaming video recording requires output_format='mp4'.")

        self._frames: dict[str, list[np.ndarray]] = {}
        self._streams: dict[str, Any] = {}
        self._stream_paths: dict[str, Path] = {}
        self._step_count = 0

        self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def has_data(self) -> bool:
        return bool(self._streams) or any(frames for frames in self._frames.values())

    def add_step(self, images: dict[str, Any] | None) -> None:
        if not images:
            self._step_count += 1
            return

        should_capture = self._step_count == 0 or (self._step_count % self.frame_skip == 0)
        if should_capture:
            for stream_name, image in images.items():
                preview = depth_to_preview_rgb(image) if stream_name.endswith(DEPTH_SUFFIX) else np.asarray(image)
                if self.streaming:
                    if stream_name not in self._streams:
                        import imageio.v2 as imageio

                        # Each incomplete clip has a unique path, so an interrupted
                        # run never replaces a completed episode's evidence.
                        partial_path = (
                            self.output_dir
                            / f".{self.name_prefix}-{stream_name}-env{self.env_id}-{uuid4().hex}.partial.mp4"
                        )
                        self._stream_paths[stream_name] = partial_path
                        self._streams[stream_name] = imageio.get_writer(
                            str(partial_path),
                            format="FFMPEG",
                            mode="I",
                            fps=self.fps,
                            codec="libx264",
                            macro_block_size=2,
                        )
                    self._streams[stream_name].append_data(preview)
                else:
                    self._frames.setdefault(stream_name, []).append(preview)

        self._step_count += 1

    def finalize_episode(self, episode_idx: int) -> None:
        if not self.has_data:
            self.reset()
            return

        if self.streaming:
            errors = []
            for camera_name, writer in self._streams.items():
                file_path = self.output_dir / f"{self.name_prefix}-{camera_name}-env{self.env_id}-eps{episode_idx}.mp4"
                try:
                    writer.close()
                    if file_path.exists():
                        raise FileExistsError(file_path)
                    self._stream_paths[camera_name].rename(file_path)
                    logger.info("Saved video to %s", file_path)
                except Exception as error:
                    errors.append(error)
                    logger.exception("Failed to finalize video to %s", file_path)
            self._streams = {}
            self._stream_paths = {}
            self.reset()
            if errors:
                raise RuntimeError("Could not finalize streamed episode video.") from errors[0]
            return

        for camera_name, frames in self._frames.items():
            if not frames:
                continue

            file_path = (
                self.output_dir
                / f"{self.name_prefix}-{camera_name}-env{self.env_id}-eps{episode_idx}.{self.output_format}"
            )
            try:
                if self.output_format == "gif":
                    import imageio

                    imageio.mimsave(file_path, frames, fps=self.fps, loop=0)
                elif self.output_format == "mp4":
                    from moviepy.video.io.ImageSequenceClip import ImageSequenceClip

                    clip = ImageSequenceClip(frames, fps=self.fps)
                    clip.write_videofile(str(file_path), logger=None)
                else:
                    logger.error("Unsupported video format: %s", self.output_format)
                    continue

                logger.info("Saved video to %s", file_path)
            except Exception:
                logger.exception("Failed to save video to %s", file_path)

        if self.gc_trigger and self.gc_trigger(episode_idx):
            gc.collect()

        self.reset()

    def reset(self) -> None:
        for writer in self._streams.values():
            writer.close()
        self._streams = {}
        self._stream_paths = {}
        self._frames = {}
        self._step_count = 0
