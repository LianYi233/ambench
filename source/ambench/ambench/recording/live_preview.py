# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Best-effort dashboard snapshots from one streaming evaluation environment."""

from __future__ import annotations

import base64
import io
import json
import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class LivePreview:
    """Write the latest synchronized camera pair and telemetry off the simulator thread.

    A slow encoder drops intermediate previews. Recording, control and evaluation
    continue independently. Only detached copies of camera frames and CPU values
    cross the thread boundary.
    """

    def __init__(self, output_dir: Path) -> None:
        self.path = output_dir / ".dashboard" / "live.json"
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-preview")
        self._pending: Future | None = None
        self._pending_terminal = False
        self._disabled = False
        self._next_capture = 0.0
        self._episode = -1
        self._step = 0
        self._last_image_time: float | None = None
        self._last_images: dict[str, str] = {}
        self._last_image_episode = -1

    def update(
        self,
        episode_id: int,
        images: dict[str, np.ndarray],
        obs: dict[str, Any],
        info: dict[str, Any],
        *,
        terminal: bool,
    ) -> None:
        """Sample up to five previews per wall-clock second plus terminal telemetry."""
        if self._disabled:
            return
        if episode_id != self._episode:
            self._episode = episode_id
            self._step = 0
            self._next_capture = 0.0
        self._step += 1
        now = time.monotonic()
        if not terminal and now < self._next_capture:
            return
        try:
            if self._pending is not None:
                if not self._pending.done():
                    # Do not queue a backlog of images when disk or JPEG encoding is slow.
                    if not terminal or self._pending_terminal:
                        return
                else:
                    self._pending.result()
            self._next_capture = now + 0.2
            battery = {k: _cpu_value(v[0]) for k, v in info.get("battery", {}).items()}
            diagnostics = {k: _cpu_value(v[0]) for k, v in info.get("task_diagnostics", {}).items()}
            snapshot = {
                "episode_id": int(episode_id),
                "step": self._step,
                "time_s": battery.get("elapsed_s", diagnostics.get("simulation_time_s")),
                "updated_at": time.time(),
                "terminal": terminal,
                "task_success": _cpu_value(info["task_success"][0]) if "task_success" in info else None,
                "battery_depleted": battery.get("depleted"),
                "battery": battery,
                "task_diagnostics": diagnostics,
                "flight": {},
            }
            copies = {}
            if not terminal:
                # At a terminal step, Isaac's returned observations and cameras can
                # already belong to the next episode. Use only the pre-reset info.
                policy = obs["policy"][0]
                fields = ("base_pos", "base_quat", "base_lin_vel", "base_ang_vel", "ee_pos", "arm_joint_pos")
                snapshot["flight"] = {k: _cpu_value(policy[k]) for k in fields if k in policy}
                copies = {k: v.copy() for k, v in images.items() if k in ("scene_camera", "ee_camera")}
            self._pending = self._executor.submit(self._write, snapshot, copies)
            self._pending_terminal = terminal
        except Exception:
            self._disabled = True
            logger.warning("Live dashboard preview disabled. Recording will continue.", exc_info=True)

    def _write(self, snapshot: dict[str, Any], images: dict[str, np.ndarray]) -> None:
        from PIL import Image

        if self._last_image_episode != snapshot["episode_id"]:
            self._last_images = {}
            self._last_image_time = None
            self._last_image_episode = snapshot["episode_id"]
        if images:
            previews = {}
            for name, rgb in images.items():
                image = Image.fromarray(rgb)
                image.thumbnail((960, 540), Image.Resampling.BILINEAR)
                stream = io.BytesIO()
                image.save(stream, "JPEG", quality=78)
                previews[name] = "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
            self._last_images = previews
            self._last_image_time = snapshot["time_s"]
        snapshot["images"] = self._last_images
        snapshot["image_time_s"] = self._last_image_time
        self.path.parent.mkdir(parents=True, exist_ok=True)
        target = NamedTemporaryFile(dir=self.path.parent, delete=False, mode="w", encoding="utf-8")
        temporary = Path(target.name)
        try:
            with target:
                json.dump(snapshot, target, allow_nan=False, separators=(",", ":"))
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def close(self) -> None:
        """Flush an outstanding snapshot before the evaluation exits."""
        self._executor.shutdown(wait=True)
        if self._pending is not None and not self._disabled:
            try:
                self._pending.result()
            except Exception:
                logger.warning("Failed to save a live preview. Evaluation files are unaffected.", exc_info=True)


def _cpu_value(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return value.tolist() if hasattr(value, "tolist") else value
