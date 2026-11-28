# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Inspect the actual gripper contact telemetry in raw or exported LeRobot data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ambench.gripper_contacts import CONTACT_FEATURE_NAMES, present_contact_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--expected_episodes", type=int, default=None)
    parser.add_argument("--contact_threshold_n", type=float, default=0.1)
    args = parser.parse_args()
    if not np.isfinite(args.contact_threshold_n) or args.contact_threshold_n < 0:
        raise ValueError("Contact threshold must be finite and nonnegative.")
    root = args.dataset_root.expanduser()
    if not (root / "meta/info.json").is_file():
        root = root / "lerobot"
    info = json.loads((root / "meta/info.json").read_text())
    prefix = "observation." if "observation.gripper_contact_force_n" in info["features"] else ""
    if not present_contact_features(info["features"], prefix):
        raise ValueError("Dataset does not contain gripper contact telemetry.")
    names = list(CONTACT_FEATURE_NAMES)
    columns = ["episode_index", "frame_index"] + [prefix + name for name in names]
    per_episode = {}
    fps = float(info["fps"])
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path, columns=columns)
        ids = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
        frames = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
        arrays = {}
        for name in names:
            arr = np.asarray(table[prefix + name].to_pylist(), dtype=np.float32)
            if arr.shape != (len(ids), len(CONTACT_FEATURE_NAMES[name])) or not np.isfinite(arr).all():
                raise ValueError(f"Invalid field {name} in {path}: {arr.shape}")
            arrays[name] = arr
        force = arrays["gripper_contact_force_n"]
        if not np.allclose(force, np.linalg.norm(arrays["gripper_contact_force_w"].reshape(-1, 2, 3), axis=-1), atol=1e-5):
            raise ValueError(f"Contact vector/magnitude mismatch: {path}")
        for ep in np.unique(ids):
            mask = ids == ep
            per_episode.setdefault(int(ep), []).append((frames[mask], force[mask]))
    if not per_episode:
        raise ValueError("No episode data found.")
    if len(per_episode) != info["total_episodes"]:
        raise ValueError("Episode count differs from metadata.")
    if args.expected_episodes is not None and len(per_episode) != args.expected_episodes:
        raise ValueError("Unexpected number of episodes.")
    all_peaks, total = [], 0
    missing_dual = []
    for ep, chunks in sorted(per_episode.items()):
        idx = np.concatenate([c[0] for c in chunks])
        f = np.concatenate([c[1] for c in chunks])[np.argsort(idx)]
        if not np.array_equal(np.sort(idx), np.arange(len(idx))):
            raise ValueError(f"Frame index discontinuity in episode {ep}")
        total += len(f)
        peaks = f.max(axis=0)
        all_peaks.append(peaks)
        dual = (f > args.contact_threshold_n).all(axis=1)
        if not dual.any():
            missing_dual.append(ep)
        runs = np.diff(np.r_[False, dual, False].astype(np.int8))
        start, end = np.flatnonzero(runs == 1), np.flatnonzero(runs == -1)
        longest_s = float((end - start).max() / fps) if len(start) else 0.0
        print(f"Episode {ep:03d}: frames={len(f)} peak_L/R={peaks[0]:.3f}/{peaks[1]:.3f} N dual_longest={longest_s:.3f}s")
    if total != info["total_frames"]:
        raise ValueError("Frame count differs from metadata.")
    peaks = np.stack(all_peaks).max(axis=0)
    if (peaks <= args.contact_threshold_n).any():
        raise RuntimeError(f"No meaningful contact on one or both fingers: peaks={peaks}")
    print(f"\nEpisodes: {len(per_episode)} | Frames: {total} | FPS: {fps:g}")
    print(f"Global peak L/R: {peaks[0]:.3f}/{peaks[1]:.3f} N")
    print(f"Episodes without simultaneous contact > {args.contact_threshold_n:g} N: {missing_dual}")
    if len(missing_dual) == len(per_episode):
        raise RuntimeError("No simultaneous bilateral contact in any episode; inspect sensor filters and videos.")
    print("[OK] Gripper telemetry schema, alignment and nonzero contact validated")


if __name__ == "__main__":
    main()
