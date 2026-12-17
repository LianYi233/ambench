# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Read single-environment AM-Bench replay and live telemetry without Isaac Lab.

Logs are append-only and grouped by rollout. Binary search jumps straight to
the selected rollout, then subsequent polls read only complete appended lines.
Only one downsampled rollout is retained. All time values are simulation seconds.
"""

from __future__ import annotations

import bisect
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, BinaryIO

_CAMERAS = ("scene_camera", "ee_camera", "branch_camera", "base_camera")
_VIDEO = re.compile(r"pi-eval-(" + "|".join(_CAMERAS) + r")-env0-eps(\d+)(?:-(?:TRUE|FALSE))?\.mp4")
_LOGS = ("energy_steps.csv", "tracking/tracking.jsonl", "task_diagnostics.jsonl")
_FIELDS = "soc remaining_wh wh power height width left right tilt error in_bin released confirmed grasped".split()
_NO_SAMPLE = dict.fromkeys(_FIELDS)
_PARALLEL_ERROR = "当前仅支持单环境评测，避免并行回合与相机编号错配。"


def _number(value: Any, factor: float = 1.0) -> float | None:
    try:
        number = float(value) * factor
    except (ValueError, TypeError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _safe_file(root: Path, name: str) -> Path | None:
    path = root / name
    if path.is_file() and path.resolve() == path:
        return path
    return None


def _json_file(root: Path, name: str) -> dict:
    path = _safe_file(root, name)
    if path is None:
        return {}
    try:
        return json.loads(path.read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError):
        # The evaluator may be in the middle of writing a summary.
        return {}


def _last_record(path: Path) -> bytes:
    """Ignore a partial last line while the recording process is writing."""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 65536))
        lines = stream.read().split(b"\n")
        return lines[-2] if len(lines) > 1 else b""


def _rollout_start(stream: BinaryIO, episode: int, is_csv: bool) -> int:
    """Lower bound by rollout ID in sorted CSV / JSONL, without a full scan."""
    low, high = stream.tell(), stream.seek(0, 2)
    if episode == 0:
        return low
    while low < high:
        mid = (low + high) // 2
        stream.seek(mid)
        stream.readline()
        line = stream.readline()
        if not line.endswith(b"\n"):
            high = mid
            continue
        if is_csv:
            index = int(line.partition(b",")[0])
        else:
            obj = json.loads(line)
            # run_summary, if present, follows the last rollout.
            index = obj.get("rollout_idx", math.inf)
        if index < episode:
            low = stream.tell()
        else:
            high = mid
    return low


def _energy(row: dict) -> dict:
    return {
        "soc": _number(row.get("soc"), 100) if row.get("soc") is not None else _number(row.get("soc_percent")),
        "wh": _number(row.get("energy_used_wh")),
        "remaining_wh": _number(row.get("remaining_wh")),
        "power": _number(row.get("power_w")),
    }


def _contacts(row: dict) -> dict:
    forces = row.get("gripper_contact_force_n")
    if isinstance(forces, list) and len(forces) == 2:
        return {"left": _number(forces[0]), "right": _number(forces[1])}
    return {}


def _sample(source: str, row: dict) -> tuple[float | None, dict]:
    if source == "energy_steps.csv":
        return _number(row.get("elapsed_s")), _energy(row)
    if source == "task_diagnostics.jsonl":
        return _number(row.get("time_s")), {
            "width": _number(row.get("gripper_width_m"), 1000),
            "in_bin": row.get("lemon_in_bin"),
            "released": row.get("lemon_released"),
            "confirmed": row.get("delivery_confirmed"),
            "grasped": row.get("lemon_grasped_and_detached"),
            **_contacts(row),
        }
    record = row.get("record", {})
    stamp = _number(record.get("timestep"))
    dt = _number(record.get("dt"))
    if stamp is None or not dt:
        return None, {}
    actual = record.get("actual") or {}
    base_pos = actual.get("base_pos")
    return stamp * dt, {
        "height": _number(base_pos[2]) if isinstance(base_pos, list) and len(base_pos) == 3 else None,
        "width": _number(actual.get("gripper_width_m"), 1000),
        "tilt": _number(record.get("control", {}).get("base_tilt_rad"), 180 / math.pi),
        "error": _number(record.get("error", {}).get("ee_pos_norm_m"), 1000),
        **_contacts(record.get("gripper_contacts", {})),
    }


class _Series:
    """Incremental reader for one log, limited to one episode."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.offset: int | None = None
        self.times: list[float] = []
        self.values: list[dict] = []
        self.last: tuple[float, dict] | None = None
        self.interval = 1 / 15
        self.events: dict[str, float] = {}

    def update(self, path: Path, episode: int, force_threshold: float) -> None:
        if self.offset == path.stat().st_size:
            return
        with path.open("rb") as stream:
            is_csv = self.source == "energy_steps.csv"
            if is_csv:
                header = stream.readline()
                if not header.endswith(b"\n"):
                    return
                fields = next(csv.reader([header.decode("utf-8-sig")]))
            if self.offset is None:
                self.offset = _rollout_start(stream, episode, is_csv)
            stream.seek(self.offset)
            while (line := stream.readline()).endswith(b"\n"):
                if is_csv:
                    row = dict(zip(fields, next(csv.reader([line.decode()]))))
                    index = int(row["trial_id"])
                else:
                    row = json.loads(line)
                    index = row.get("rollout_idx", -1)
                if index > episode:
                    break
                self.offset = stream.tell()
                if index != episode:
                    continue
                t, values = _sample(self.source, row)
                if t is None:
                    continue
                self._append(round(t, 6), values, force_threshold)

    def _append(self, t: float, values: dict, force_threshold: float) -> None:
        # Detect event times before downsampling. At reset, a gripper that has
        # never touched the target is not a release event.
        previous = len(self.events)
        fingers = (values.get("left"), values.get("right"))
        touches = sum(force is not None and force > force_threshold for force in fingers)
        if touches:
            self.events.setdefault("contact", t)
        if touches == 2:
            self.events.setdefault("bilateral", t)
        for key in ("grasped", "in_bin"):
            if values.get(key):
                self.events.setdefault(key, t)
        if values.get("released") and "contact" in self.events:
            self.events.setdefault("released", t)
        self.last = t, values
        # Keep data streams on one simulation-time grid even if their reset
        # records, logging rates or event boundaries differ.
        bucket = math.floor((t + 1e-6) / self.interval)
        if (
            self.times
            and self.times[-1] > 0
            and self.times[-1] >= bucket * self.interval - 1e-6
            and len(self.events) == previous
        ):
            return
        self.times.append(t)
        self.values.append(values)
        if len(self.times) > 8192:
            # Keep the actual measurements at contact/release boundaries.
            keep = [i for i, stamp in enumerate(self.times) if i % 2 == 0 or stamp in self.events.values()]
            self.times = [self.times[i] for i in keep]
            self.values = [self.values[i] for i in keep]
            self.interval *= 2

    def at(self, t: float) -> dict:
        """Hold the last measured sample briefly across different logging rates."""
        if self.last is not None and self.last[0] <= t:
            stamp, values = self.last
        else:
            index = bisect.bisect_right(self.times, t) - 1
            if index < 0:
                return {}
            stamp, values = self.times[index], self.values[index]
        return values if t - stamp <= max(0.2, 2 * self.interval) else {}


class Telemetry:
    """Serial-access store for one evaluation directory. No writes or sidecars."""

    def __init__(self, directory: Path) -> None:
        self.root = Path(directory).resolve()
        self._episode: int | None = None
        self._series: dict[str, _Series] = {}
        self._videos: dict[tuple[int, str], Path] = {}
        self._metadata: dict = {}
        self._records: dict[int, dict] = {}
        self._summary: dict = {}
        self._summary_version: tuple[int, int] | None = None

    def _refresh(self) -> None:
        summary_path = _safe_file(self.root, "eval_summary.json")
        if summary_path is not None:
            stat = summary_path.stat()
            version = stat.st_mtime_ns, stat.st_size
            if version != self._summary_version:
                summary = _json_file(self.root, "eval_summary.json")
                if summary:
                    self._summary, self._summary_version = summary, version
                    self._metadata = summary.get("metadata", {})
        tracking = _safe_file(self.root, "tracking/tracking.jsonl")
        if not self._metadata and tracking:
            with tracking.open("rb") as stream:
                first = stream.readline()
            if first.endswith(b"\n"):
                self._metadata = json.loads(first).get("metadata", {})
        if (self._metadata.get("Num envs") or 1) != 1:
            raise ValueError(_PARALLEL_ERROR)
        self._records = {}
        trials = _safe_file(self.root, "energy_trials.jsonl")
        if trials:
            with trials.open("rb") as stream:
                for line in stream:
                    if line.endswith(b"\n"):
                        row = json.loads(line)
                        if row.get("env_index"):
                            raise ValueError(_PARALLEL_ERROR)
                        self._records[row["trial_id"]] = row
        for row in self._summary.get("rollouts", []):
            if row.get("batch_env_index"):
                raise ValueError(_PARALLEL_ERROR)
            self._records[row["rollout_idx"]] = row
        self._videos = {}
        folder = self.root / "videos"
        if folder.is_dir() and folder.resolve() == folder:
            for video in folder.iterdir():
                match = _VIDEO.fullmatch(video.name)
                if match and not video.is_symlink() and video.is_file():
                    self._videos[int(match[2]), match[1]] = video

    def video(self, episode: int, camera: str) -> Path:
        """Resolve a recognized final MP4 only. Never trust paths stored in logs."""
        if (episode, camera) not in self._videos:
            self._refresh()
        path = self._videos[episode, camera]
        if not path.is_file() or path.resolve() != path:
            raise KeyError((episode, camera))
        return path

    def overview(self) -> dict:
        """Return lightweight run metadata without scanning any per-step log."""
        self._refresh()
        ids = set(self._records) | {i for i, _ in self._videos}
        active = None
        current_time = None
        energy_path = _safe_file(self.root, "energy_steps.csv")
        if not self._summary and energy_path:
            last = _last_record(energy_path)
            if last and last.partition(b",")[0].isdigit():
                with energy_path.open("rb") as stream:
                    header = stream.readline().decode("utf-8-sig")
                row = next(csv.DictReader([header, last.decode()]))
                if int(row.get("env_index", 0)):
                    raise ValueError(_PARALLEL_ERROR)
                active, current_time = int(row["trial_id"]), _number(row.get("elapsed_s"))
                ids.add(active)
        episodes = []
        scores = []
        completed = successes = 0
        for index in sorted(ids):
            row = self._records.get(index, {})
            battery = row.get("battery") or {}
            done = bool(row) and row.get("completed", True)
            status = row.get("termination_reason") or ("running" if index == active else "unknown")
            if done:
                completed += 1
                if row.get("success"):
                    status = "success"
                    successes += 1
            score = _number(battery.get("energy_score", row.get("energy_score")), 100) if done else None
            if score is not None:
                scores.append(score)
            duration = _number(battery.get("elapsed_s"))
            if duration is None and index == active:
                duration = current_time
            episodes.append(
                {
                    "id": index,
                    "status": status,
                    "duration": duration,
                    "score": score,
                    "cameras": [name for name in _CAMERAS if (index, name) in self._videos],
                }
            )
        model = (self._metadata.get("Server metadata") or {}).get("checkpoint") or self._metadata.get("Policy")
        battery_model = self._metadata.get("Battery model") or _json_file(self.root, "energy_model.json")
        return {
            "name": self.root.name,
            "model": "/".join(Path(model).parts[-2:]) if model else "",
            "status": self._summary.get("status", "running" if active is not None else "waiting"),
            "requested": self._metadata.get("Requested rollouts"),
            "completed": completed,
            "successes": successes,
            "score": sum(scores) / completed if completed and len(scores) == completed else None,
            "capacity_wh": _number(battery_model.get("capacity_wh")),
            "episodes": episodes,
        }

    def episode(self, episode: int, since: float = -1.0) -> dict:
        """Return synchronized samples after ``since``, all detected events and video keys."""
        info = next((row for row in self.overview()["episodes"] if row["id"] == episode), None)
        if not info:
            raise KeyError(episode)
        if episode != self._episode:
            self._episode = episode
            self._series = {name: _Series(name) for name in _LOGS}
        threshold = (self._metadata.get("Evaluation protocol") or {}).get("release_force_threshold_n", 0.05)
        for name, channel in self._series.items():
            path = _safe_file(self.root, name)
            if path:
                channel.update(path, episode, threshold)

        channels = list(self._series.values())
        energy, tracking, diagnostics = channels
        primary = next((c for c in (diagnostics, energy, tracking) if c.last), energy)
        times = set(primary.times[bisect.bisect_right(primary.times, since) :])
        if energy.times and energy.times[0] == 0.0:
            times.add(0.0)
        events = dict(diagnostics.events if diagnostics.last else tracking.events)
        times.update(events.values())
        latest = max((c.last[0] for c in channels if c.last), default=0.0)
        duration = round(info.get("duration") or latest, 6)
        info["duration"] = duration
        if latest:
            times.add(latest)
        record = self._records.get(episode)
        if record and duration:
            if record.get("completed", True):
                events[info["status"]] = duration
            times.add(duration)
        samples = []
        for t in sorted(times):
            if t <= since:
                continue
            sample = {"t": t, **_NO_SAMPLE}
            for channel in channels:
                sample.update({key: value for key, value in channel.at(t).items() if value is not None})
            if record and t == duration:
                if record.get("battery"):
                    sample.update(
                        {key: value for key, value in _energy(record["battery"]).items() if value is not None}
                    )
                if record.get("terminal_task_diagnostics"):
                    _, final = _sample("task_diagnostics.jsonl", record["terminal_task_diagnostics"])
                    sample.update({key: value for key, value in final.items() if value is not None})
            samples.append(sample)
        return {
            **info,
            "contact_threshold_n": threshold,
            "samples": samples,
            "events": [{"t": t, "type": key} for key, t in sorted(events.items(), key=lambda x: x[1])],
        }
