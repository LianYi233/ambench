# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Inspect measured base and base-relative end-effector motion in recorded demos.

This is offline kinematic evidence, not a test of learned coordination or its
causal benefit. Reads numeric Parquet columns only; no Isaac/GPU/model needed.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from coordination_metrics import analyze_motion

REPO_ROOT = Path(__file__).resolve().parents[2]
MODE_KEYS = ("quiet", "base_only", "relative_ee_only", "both")
MODE_LABELS = ("Quiet", "Base only", "EE relative to base only", "Both moving")
MODE_COLORS = ("#d7dce0", "#3478b4", "#e49b32", "#8253a3")
FIELD_DIMS = {
    "ee_pos": 3,
    "ee_quat": 4,
    "gripper_width": 1,
    "arm_joint_pos": 4,
    "base_pos": 3,
    "base_quat": 4,
    "base_lin_vel": 3,
    "base_ang_vel": 3,
}


def resolve_dataset(dataset_root: Path | None, latest: bool) -> tuple[Path, Path, dict]:
    if latest:
        candidates = []
        search_root = REPO_ROOT / "datasets/raw/lemon_flight80"
        for path in search_root.glob("*/demo-*/lerobot/meta/info.json"):
            info = json.loads(path.read_text())
            features = info.get("features", {})
            if info.get("total_episodes") == 80 and all(
                "observation." + name in features for name in ("base_pos", "base_quat")
            ):
                candidates.append(path)
        if not candidates:
            raise FileNotFoundError(f"No completed 80-demo flight-state collection under {search_root}.")
        path = max(candidates, key=lambda candidate: (candidate.stat().st_mtime_ns, str(candidate)))
        root = path.parent.parent
    else:
        root = dataset_root.expanduser().resolve()
        if not (root / "meta/info.json").is_file():
            root = root / "lerobot"
    info = json.loads((root / "meta/info.json").read_text())
    metadata = info.get("ambench", {})
    if metadata.get("flight_state_frame") != "env_origin_world_wxyz":
        raise ValueError(
            "Expected recorded world-axis poses with scalar-first quaternions; check flight-state metadata."
        )
    if metadata.get("action_semantics") != "ee_absolute":
        raise ValueError("This analysis expects the collected absolute-EE action dataset.")
    session = root.parent if root.name == "lerobot" else root
    return root, session, info


def read_episodes(root: Path, info: dict) -> dict[int, dict[str, np.ndarray]]:
    import pyarrow.parquet as pq

    features = info["features"]
    state_keys = info.get("ambench", {}).get("state_keys")
    if not isinstance(state_keys, list) or len(state_keys) != len(set(state_keys)):
        raise ValueError("The dataset must declare unambiguous ambench.state_keys.")
    slices, offset = {}, 0
    for key in state_keys:
        width = FIELD_DIMS[key]
        slices[key] = slice(offset, offset + width)
        offset += width
    if not {"ee_pos", "ee_quat", "gripper_width"}.issubset(slices):
        raise ValueError("Missing measured end-effector pose or gripper width.")
    expected = {"observation.state": offset, "observation.base_pos": 3, "observation.base_quat": 4, "action": 8}
    contact_key = "observation.gripper_contact_force_n"
    if contact_key in features:
        expected[contact_key] = 2
    for key, width in expected.items():
        if tuple(features.get(key, {}).get("shape", ())) != (width,):
            raise ValueError(f"Expected {key} shape ({width},).")
    columns = ["episode_index", "frame_index", "timestamp", *expected]
    groups = defaultdict(lambda: defaultdict(list))
    for path in sorted((root / "data").rglob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=columns):
            for row in batch.to_pylist():
                episode = int(row["episode_index"])
                if episode != row["episode_index"] or episode < 0:
                    raise ValueError("Invalid episode index.")
                for key in columns[1:]:
                    groups[episode][key].append(row[key])
    if len(groups) != info["total_episodes"]:
        raise ValueError("Observed episode count does not match dataset metadata.")
    episodes = {}
    total_frames = 0
    for episode, values in sorted(groups.items()):
        arrays = {key: np.asarray(value, dtype=np.float64) for key, value in values.items()}
        if any(not np.isfinite(value).all() for value in arrays.values()):
            raise ValueError(f"Nonfinite telemetry in episode {episode}.")
        order = np.argsort(arrays["frame_index"])
        arrays = {key: value[order] for key, value in arrays.items()}
        n = len(order)
        if not np.array_equal(arrays["frame_index"], np.arange(n)):
            raise ValueError(f"Missing/duplicated frames in episode {episode}; run the full dataset audit.")
        time_s = arrays["timestamp"]
        if not np.allclose(time_s, np.arange(n) / info["fps"], rtol=0, atol=max(1e-4, 0.02 / info["fps"])):
            raise ValueError(f"Frame/timestamp mismatch in episode {episode}.")
        for key, width in expected.items():
            if arrays[key].shape != (n, width):
                raise ValueError(f"Malformed {key} rows in episode {episode}.")
        state = arrays["observation.state"]
        episodes[episode] = {
            "time_s": time_s,
            "ee_pos": state[:, slices["ee_pos"]],
            "ee_quat": state[:, slices["ee_quat"]],
            "gripper_width": state[:, slices["gripper_width"]].reshape(-1),
            "base_pos": arrays["observation.base_pos"],
            "base_quat": arrays["observation.base_quat"],
            "gripper_command": arrays["action"][:, -1],
        }
        if contact_key in arrays:
            episodes[episode]["contact_force_n"] = arrays[contact_key]
        total_frames += n
    if total_frames != info["total_frames"]:
        raise ValueError("Observed frame count does not match dataset metadata.")
    return episodes


def command_events(data: dict[str, np.ndarray]) -> tuple[float | None, float | None]:
    """Gripper command sign events, not measured fruit detachment events."""
    closed = np.flatnonzero(data["gripper_command"] < 0)
    if not len(closed):
        return None, None
    first = int(closed[0])
    reopened = np.flatnonzero((np.arange(len(data["time_s"])) > first) & (data["gripper_command"] > 0))
    return float(data["time_s"][first]), float(data["time_s"][reopened[0]]) if len(reopened) else None


def phase_rows(episode: int, result: dict, events: tuple[float | None, float | None]) -> list[dict]:
    starts, ends = result["interval_start_s"], result["interval_end_s"]
    close, reopen = events
    bounds = [("before_close_command", starts[0], close if close is not None else ends[-1])]
    if close is not None:
        bounds.append(("closed_command_period", close, reopen if reopen is not None else ends[-1]))
    if reopen is not None:
        bounds.append(("after_reopen_command", reopen, ends[-1]))
    rows = []
    for name, left, right in bounds:
        weights = np.maximum(0.0, np.minimum(ends, right) - np.maximum(starts, left)) * result["valid_interval"]
        durations = {key + "_s": float(weights[result["mode"] == index].sum()) for index, key in enumerate(MODE_KEYS)}
        union = durations["base_only_s"] + durations["relative_ee_only_s"] + durations["both_s"]
        rows.append(
            {
                "episode_index": episode,
                "phase": name,
                "observed_duration_s": float(weights.sum()),
                **durations,
                "overlap_active_fraction": durations["both_s"] / union if union > 0 else None,
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def plot_episode(episode: int, data: dict, result: dict, output: Path, params: dict) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(
        5,
        1,
        figsize=(12, 10),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1.7, 0.55, 1.3, 1.4]},
        layout="constrained",
    )
    mid = result["interval_mid_s"]
    for key, label, color in (
        ("base_linear_speed_m_s", "Base", MODE_COLORS[1]),
        ("relative_linear_speed_m_s", "EE relative to base", MODE_COLORS[2]),
    ):
        axes[0].plot(mid, result[key] * 1000, label=label, color=color)
    axes[0].axhline(params["linear_threshold_m_s"] * 1000, color="gray", ls=":", label="Activity threshold")
    axes[0].set_ylabel("Translation speed (mm/s)")
    axes[0].legend(loc="upper right", ncols=3, fontsize=8)
    axes[0].set_title(f"Episode {episode}: measured base motion and base-relative EE motion")
    axes[1].plot(mid, result["base_angular_speed_deg_s"], color=MODE_COLORS[1], label="Base")
    axes[1].plot(mid, result["relative_angular_speed_deg_s"], color=MODE_COLORS[2], label="EE relative to base")
    axes[1].axhline(params["angular_threshold_deg_s"], color="gray", ls=":")
    axes[1].set_ylabel("Angular speed (deg/s)")
    edges = np.r_[result["interval_start_s"], result["interval_end_s"][-1]]
    modes = np.ma.masked_where(result["mode"] < 0, result["mode"])[None, :]
    axes[2].pcolormesh(edges, [0, 1], modes, cmap=ListedColormap(MODE_COLORS), vmin=-0.5, vmax=3.5, shading="flat")
    axes[2].set_yticks([])
    axes[2].set_ylabel("Motion")
    axes[3].plot(data["time_s"], data["gripper_width"] * 1000, color="#293b4a")
    axes[3].set_ylabel("Gripper width (mm)")
    if "contact_force_n" in data:
        axes[4].plot(data["time_s"], data["contact_force_n"][:, 0], label="Left finger")
        axes[4].plot(data["time_s"], data["contact_force_n"][:, 1], label="Right finger")
        axes[4].legend(loc="upper right", fontsize=8)
    axes[4].set_ylabel("Contact force (N)")
    axes[4].set_xlabel("Recorded simulation time (s)")
    for time, label in zip(command_events(data), ("Close command", "Reopen command")):
        if time is not None:
            for ax in axes:
                ax.axvline(time, color="#4b5f6a", ls="--", lw=0.8)
            axes[3].text(time, 0.98, label, transform=axes[3].get_xaxis_transform(), va="top", fontsize=8)
    for ax in (axes[0], axes[1], axes[3], axes[4]):
        ax.grid(alpha=0.18)
    fig.savefig(output / f"episode_{episode:03d}_motion.png", dpi=180)
    plt.close(fig)


def plot_overview(rows: list[dict], timelines: list[dict], output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(
        1, 2, figsize=(14, max(5, 0.15 * len(rows))), gridspec_kw={"width_ratios": [2, 1]}, layout="constrained"
    )
    y = np.arange(len(rows))
    for index, timeline in enumerate(timelines):
        modes = timeline["mode"]
        boundaries = np.r_[0, np.flatnonzero(np.diff(modes)) + 1, len(modes)]
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            mode = int(modes[start])
            if mode < 0:
                continue
            left = timeline["interval_start_s"][start]
            duration = timeline["interval_end_s"][stop - 1] - left
            axes[0].broken_barh([(left, duration)], (index - 0.4, 0.8), facecolors=MODE_COLORS[mode])
    ids = [row["episode_index"] for row in rows]
    tick_step = max(1, len(rows) // 20)
    axes[0].set_yticks(y[::tick_step], labels=ids[::tick_step])
    axes[0].set_xlabel("Recorded simulation time (s); left to right is chronological")
    axes[0].set_ylabel("Episode")
    axes[0].set_xlim(0, max(timeline["interval_end_s"][-1] for timeline in timelines))
    axes[0].set_ylim(-0.7, len(rows) - 0.3)
    axes[0].invert_yaxis()
    axes[0].legend(
        handles=[Patch(color=color, label=label) for label, color in zip(MODE_LABELS, MODE_COLORS)],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncols=2,
        fontsize=8,
    )
    lag = [row["onset_delta_s"] for row in rows if row["onset_delta_s"] is not None]
    axes[1].hist(lag, bins=min(15, max(1, len(lag))), color="#526f87", edgecolor="white")
    axes[1].axvline(0, color="black", lw=1)
    axes[1].set_xlabel(
        "First relative-EE motion minus first base motion (s)\nPositive: base starts earlier; negative: relative EE"
        " starts earlier"
    )
    axes[1].set_ylabel("Episodes with both onsets observed")
    fig.savefig(output / "coordination_overview.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--latest", action="store_true", help="Use the latest completed 80-demo flight collection in this checkout."
    )
    source.add_argument("--dataset-root", type=Path, help="Actual recorder session or canonical LeRobot directory.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--plot-episodes", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--linear-threshold-m-s", type=float, default=0.01)
    parser.add_argument("--angular-threshold-deg-s", type=float, default=2.0)
    parser.add_argument("--window-s", type=float, default=0.1)
    parser.add_argument("--min-run-s", type=float, default=0.2)
    args = parser.parse_args()
    params = {
        key: getattr(args, key) for key in ("linear_threshold_m_s", "angular_threshold_deg_s", "window_s", "min_run_s")
    }
    if any(not np.isfinite(value) or value <= 0 for value in params.values()):
        parser.error("Motion thresholds, window and minimum duration must be finite and positive.")
    root, session, info = resolve_dataset(args.dataset_root, args.latest)
    print(f"DATASET_ROOT={root}", flush=True)
    data = read_episodes(root, info)
    output = args.output_dir or session / "coordination_analysis" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")

    rows, phases, timelines = [], [], []
    for episode, values in data.items():
        result = analyze_motion(
            values["time_s"], values["ee_pos"], values["ee_quat"], values["base_pos"], values["base_quat"], **params
        )
        summary = result["summary"]
        row = {"episode_index": episode, **{key: value for key, value in summary.items() if key != "mode_duration_s"}}
        row.update({key + "_s": summary["mode_duration_s"][key] for key in MODE_KEYS})
        rows.append(row)
        timelines.append({key: result[key] for key in ("interval_start_s", "interval_end_s", "mode")})
        phases.extend(phase_rows(episode, result, command_events(values)))
        if episode in args.plot_episodes:
            plot_episode(episode, values, result, output, params)
    union = sum(row["active_union_s"] for row in rows)
    payload = {
        "dataset_root": str(root),
        "episodes_analyzed": len(rows),
        "parameters": params,
        "pooled_overlap_active_fraction": sum(row["both_s"] for row in rows) / union if union else None,
        "definitions": {
            "relative_ee": "Measured EE pose in the base frame; not complete joint-state motion.",
            "overlap_active_fraction": "Both active duration divided by duration when at least one is active.",
            "onset_delta_s": "Relative-EE onset minus base onset; positive means base starts earlier.",
            "phases": "Split by recorded gripper-command sign, not actual fruit detachment.",
            "observed_intervals": "N pre-action state records give N-1 observed intervals; final post-action state is not recorded.",
            "limitations": (
                "Concurrent kinematic activity does not prove learned, beneficial or energy-optimal coordination. "
                "Motion-invisible internal joint changes cannot be measured from these endpoint poses. "
                "Onset timing is threshold/window dependent; repeat with different thresholds."
            ),
        },
        "episodes": rows,
    }
    (output / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    write_csv(output / "episode_metrics.csv", rows)
    write_csv(output / "phase_metrics.csv", phases)
    plot_overview(rows, timelines, output)
    overlap = payload["pooled_overlap_active_fraction"]
    print(f"[OK] Analyzed {len(rows)} recorded demonstrations.")
    print(
        "Concurrent active-time fraction: "
        + (f"{100 * overlap:.1f}%" if overlap is not None else "N/A (no sustained motion)")
    )
    print(f"ANALYSIS_ROOT={output.resolve()}")
    print(
        "Read coordination_overview.png and episode_000_motion.png; all per-episode values are in episode_metrics.csv."
    )


if __name__ == "__main__":
    main()
