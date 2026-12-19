# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compare 120 Hz reconstructed WholeBody targets with two 20 Hz reconstructions, without Isaac or a policy."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
from prepare_joint_data import REPO_ROOT, read_json, require, write_json

HZ = 120
STRIDE = 6
LAG = STRIDE - 1
DATASET = "am_bench/lemon_wholebody116"
DEFAULT_ROOT = REPO_ROOT / "datasets/openpi" / DATASET


def load_manifest(root: Path) -> dict:
    """Validate the 80+36 mapping without reading any images or loading the solver."""
    manifest = read_json(root / "joint_training_manifest.json")
    info = read_json(root / "meta/info.json")
    rows = manifest["episode_mapping"]
    require(
        manifest["status"] == "ready"
        and manifest["repo_id"] == DATASET
        and manifest["action_semantics"] == "base_joint_absolute"
        and manifest["label_method"] == "kinematic_replay"
        and info["fps"] == manifest["target_hz"] == HZ // STRIDE
        and info["features"]["actions"]["shape"] == [12]
        and info["total_episodes"] == manifest["total_episodes"] == len(rows) == 116,
        f"Expected the verified WholeBody 116 export at {root}",
    )
    for idx, row in enumerate(rows):
        source, episode = ("original80", idx) if idx < 80 else ("supplement36", idx - 80)
        require(
            (row["output_episode_index"], row["source_id"], row["source_episode_index"]) == (idx, source, episode)
            and row["raw_frames"] // STRIDE == row["logical_frames"] >= 4,
            f"Invalid episode mapping for {idx}",
        )
    return manifest


def load_commands(root: Path, row: dict) -> np.ndarray:
    """Read IK setpoints and check the episode-specific reconstruction report against the training manifest."""
    idx = row["output_episode_index"]
    path = root.parent / f".{root.name}-ik" / f"{idx:03d}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path}。请在转换数据的工作站检查隐藏的 IK 缓存。仅有 20 Hz 导出无法恢复 A0。")
    with np.load(path, allow_pickle=False) as data:
        commands = data["commands"]
        require(json.loads(str(data["report"])) == row["wholebody_ik"], f"Cache/manifest mismatch at {path}")
    require(
        commands.shape == (row["raw_frames"], 12)
        and np.isfinite(commands).all()
        and np.allclose(np.linalg.norm(commands[:, 3:7], axis=1), 1, atol=1e-4, rtol=0),
        f"Invalid 120 Hz commands at {path}",
    )
    return commands


def verify_labels(root: Path, row: dict, commands: np.ndarray) -> None:
    """Only read the three numeric columns, excluding image bytes."""
    import pyarrow.parquet as pq

    idx = row["output_episode_index"]
    path = root / "data/chunk-000" / f"episode_{idx:06d}.parquet"
    table = pq.read_table(path, columns=["frame_index", "episode_index", "actions"])
    n = row["logical_frames"]
    require(
        len(table) == n
        and np.array_equal(table["frame_index"].to_numpy(), np.arange(n))
        and np.all(table["episode_index"].to_numpy() == idx)
        and np.array_equal(np.asarray(table["actions"].to_pylist(), dtype=np.float32), commands[: n * STRIDE : STRIDE]),
        f"Training labels disagree with cache at episode {idx}",
    )


def smooth_positions(linear: np.ndarray) -> np.ndarray:
    """Offline PCHIP reference using adjacent expert knots, including across 25-target boundaries."""
    from scipy.interpolate import PchipInterpolator

    require(len(linear) % STRIDE == 0 and len(linear) >= 2 * STRIDE, "Expected complete 6-step intervals")
    knots = np.arange(LAG, len(linear), STRIDE)
    result = linear.copy()
    result[LAG:, :3] = PchipInterpolator(knots, linear[knots, :3])(np.arange(LAG, len(linear)))
    result[knots, :3] = linear[knots, :3]
    return result


def aligned_paths(commands: np.ndarray) -> dict[str, np.ndarray]:
    """Compare common interior intervals. Omit the unobserved ramp to the very first label."""
    from scipy.spatial.transform import Rotation, Slerp

    n = len(commands) // STRIDE
    require(n >= 4, "Too few complete intervals")
    targets = commands[: n * STRIDE : STRIDE].astype(np.float64)
    # A dummy prefix supplies the first knot at step 6. It is discarded from all metrics.
    prev = np.vstack([targets[0], targets[:-1]])
    frac = (np.arange(1, STRIDE + 1) / STRIDE)[None, :, None]
    linear = (prev[:, None] + (targets - prev)[:, None] * frac).reshape(-1, 12)
    knot_times = np.arange(LAG, len(linear), STRIDE)
    rot = Rotation.from_quat(targets[:, [4, 5, 6, 3]])
    q = Slerp(knot_times, rot)(np.arange(LAG, len(linear))).as_quat()
    linear[LAG:, 3:7] = q[:, [3, 0, 1, 2]]
    return {
        "A0": commands[: len(linear) - LAG].astype(np.float64),
        "A1": linear[LAG:],
        "A2": smooth_positions(linear)[LAG:],
    }


def _norm(x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x, axis=1)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)))


def _ee_pos(path: np.ndarray) -> np.ndarray:
    from wholebody_ik import _fk, _rotation

    local, _ = _fk(path[:, 7:11])
    return path[:, :3] + _rotation(path).apply(local)


def measure(commands: np.ndarray) -> dict[str, dict[str, float]]:
    """Target changes before PID clipping. A 2nd difference at sample j ends at j, not j+1."""
    paths = aligned_paths(commands)
    reference = paths["A0"]
    ee = _ee_pos(reference)
    stats = {}
    for name, path in paths.items():
        dv = _norm(np.diff(path[:, :3], n=2, axis=0)) * HZ
        first = np.arange(2, len(path)) % STRIDE == 1
        # Equal recording clock, versus equal knot phase. A0 is the native reference.
        clock = commands[LAG : LAG + len(path)] if name != "A0" else reference
        stats[name] = {
            "first_dv_rms_mm_s": 1000 * _rms(dv[first]),
            "other_dv_rms_mm_s": 1000 * _rms(dv[~first]),
            "all_dv_rms_mm_s": 1000 * _rms(dv),
            "peak_dv_mm_s": 1000 * float(dv.max()),
            "arm_dv_rms_rad_s": HZ * _rms(_norm(np.diff(path[:, 7:11], n=2, axis=0))),
            "base_aligned_p95_mm": 1000 * float(np.percentile(_norm(path[:, :3] - reference[:, :3]), 95)),
            "base_clock_p95_mm": 1000 * float(np.percentile(_norm(path[:, :3] - clock[:, :3]), 95)),
            "ee_aligned_p95_mm": 1000 * float(np.percentile(_norm(_ee_pos(path) - ee), 95)),
        }
    return stats


def summarize(rows: list[dict]) -> dict:
    keys = tuple(rows[0]["metrics"])
    medians = {}
    for name in ("A0", "A1", "A2"):
        subset = [r["metrics"] for r in rows if r["mode"] == name]
        medians[name] = {key: float(np.median([r[key] for r in subset])) for key in keys}
    return medians


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--episodes", nargs="+", type=int, help="Training episode IDs (default all 116)")
    args = parser.parse_args()
    manifest = load_manifest(args.root)
    ids = args.episodes or list(range(116))
    require(len(set(ids)) == len(ids) and all(0 <= i < 116 for i in ids), "Use unique training IDs from 0 to 115")
    rows = []
    print("离线检查 120 Hz 重建指令和 20 Hz 训练标签，不启动仿真。", flush=True)
    for i in ids:
        row = manifest["episode_mapping"][i]
        commands = load_commands(args.root, row)
        verify_labels(args.root, row, commands)
        for mode, metrics in measure(commands).items():
            rows.append(
                dict(episode=i, source=row["source_id"], condition=row["condition"], mode=mode, metrics=metrics)
            )

    summary = {
        "scope": "offline_ik_targets",
        "dataset": str(args.root.resolve()),
        "export_sha256": manifest["export_content_sha256"],
        "episodes": ids,
        "label_lag_steps": LAG,
        "hz": HZ,
        "median": summarize(rows),
        "by_source": {s: summarize([r for r in rows if r["source"] == s]) for s in sorted({r["source"] for r in rows})},
    }
    parent = REPO_ROOT / "results"
    parent.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="wb-replay-offline-", dir=parent))
    with (out / "episodes.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["episode", "source", "condition", "mode", *rows[0]["metrics"]])
        writer.writeheader()
        for row in rows:
            writer.writerow({**{k: v for k, v in row.items() if k != "metrics"}, **row["metrics"]})
    write_json(out / "summary.json", summary)
    print(f"RESULT_DIR={out}")
    print(f"已核对 {len(ids)} 条示范。下表为各条指标的中位数，速度变化单位 mm/s，位置偏差单位 mm。")
    print("组别 | 换段首步Δv RMS | 其余步Δv RMS | 全程Δv RMS | 基座同时间P95 | 基座对齐P95 | 末端对齐P95")
    for name, m in summary["median"].items():
        print(
            f"{name} | {m['first_dv_rms_mm_s']:.3f} | {m['other_dv_rms_mm_s']:.3f} | {m['all_dv_rms_mm_s']:.3f}"
            f" | {m['base_clock_p95_mm']:.3f} | {m['base_aligned_p95_mm']:.3f} | {m['ee_aligned_p95_mm']:.3f}"
        )
    print("A0 为 IK 重建指令，A1 为线性插值，A2 仅改基座位置为离线 PCHIP。对齐时消除 5 步相位差。")
    print("这里只比较指令，实际抖动与功率需用物理回放验证。")
    print(f"OFFLINE_OK={len(ids)}")


if __name__ == "__main__":
    main()
