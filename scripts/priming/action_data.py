"""Image-free SAP data reader for the existing exported Compliant80 dataset."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from openpi import transforms
from openpi.policies.am_bench_policy import _to_ee_local_relative


class ActionWindows(torch.utils.data.Dataset):
    """Use the same episode-local 20 Hz action windows and action normalizer.

    Each anchor is the measured EE pose at the start of the chunk, not the
    commanded pose. Terminal padding repeats the last action, as LeRobot does;
    it is excluded from SAP attention and loss. No image or language is read.
    """

    def __init__(self, root: Path, stats, horizon=50, action_dim=32):
        info = json.loads((root / "meta/info.json").read_text())
        if (info["total_episodes"], info["total_frames"], info["fps"]) != (80, 23120, 20):
            raise ValueError("Expected the existing 80-episode Compliant80 export.")
        paths = sorted(root.glob("data/chunk-*/episode_*.parquet"))
        if len(paths) != 80:
            raise ValueError(f"Expected 80 episode parquet files, got {len(paths)}.")
        self.actions = []
        self.valid = []
        normalizer = transforms.Normalize({"actions": stats["actions"]}, use_quantiles=True)
        for episode, path in enumerate(paths):
            table = pq.read_table(path, columns=["episode_index", "frame_index", "ee_pos", "ee_quat",
                                                 "gripper_width", "actions"]).to_pydict()
            n = len(table["actions"])
            ep = np.asarray(table["episode_index"]).reshape(-1)
            frames = np.asarray(table["frame_index"]).reshape(-1)
            if not np.array_equal(frames, np.arange(n)) or not np.all(ep == episode):
                raise ValueError(f"Unordered or invalid episode {path}")
            state = np.concatenate([
                np.asarray(table["ee_pos"], dtype=np.float32).reshape(n, 3),
                np.asarray(table["ee_quat"], dtype=np.float32).reshape(n, 4),
                np.asarray(table["gripper_width"], dtype=np.float32).reshape(n, 1),
            ], axis=-1)
            actions = np.asarray(table["actions"], dtype=np.float32).reshape(n, 8)
            if not np.isfinite(state).all() or not np.isfinite(actions).all():
                raise ValueError(f"Invalid state or actions: {path}")
            indices = np.arange(n)[:, None] + np.arange(horizon)[None, :]
            valid = indices < n
            absolute = actions[np.minimum(indices, n - 1)]
            relative = _to_ee_local_relative(absolute, state)
            normalized = np.asarray(normalizer({"actions": relative})["actions"], dtype=np.float32)
            padded = np.pad(normalized, ((0, 0), (0, 0), (0, action_dim - 8)))
            self.actions.append(padded)
            self.valid.append(valid)
        self.actions = torch.from_numpy(np.concatenate(self.actions))
        self.valid = torch.from_numpy(np.concatenate(self.valid))
        if len(self.actions) != info["total_frames"] or not torch.isfinite(self.actions).all():
            raise ValueError("Action window count or finite check failed.")

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, i):
        return self.actions[i], self.valid[i]
