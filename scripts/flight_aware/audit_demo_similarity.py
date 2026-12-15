# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Audit demonstration similarity before training, without Isaac or a GPU.

Reports physical distances and sensitivity to explicit analysis tolerances.
There is no universal similarity percentage, effective sample count, or
automatic claim that this collection is adequate for learning coordination.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from analyze_coordination import read_episodes, resolve_dataset
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from scipy.spatial.transform import Rotation
from similarity_metrics import pairwise_metrics, prepare_episodes

TOLERANCES = {
    "strict": {
        "position_m": 0.005,
        "orientation_deg": 2.0,
        "velocity_m_s": 0.025,
        "angular_velocity_deg_s": 2.0,
        "width_m": 0.001,
        "command": 0.05,
        "timing_s": 0.1,
    },
    "middle": {
        "position_m": 0.01,
        "orientation_deg": 5.0,
        "velocity_m_s": 0.05,
        "angular_velocity_deg_s": 5.0,
        "width_m": 0.002,
        "command": 0.1,
        "timing_s": 0.25,
    },
    "loose": {
        "position_m": 0.02,
        "orientation_deg": 10.0,
        "velocity_m_s": 0.1,
        "angular_velocity_deg_s": 10.0,
        "width_m": 0.004,
        "command": 0.2,
        "timing_s": 0.5,
    },
}
VIEW_NAMES = {
    "timing": "事件时序",
    "geometry": "绝对轨迹几何",
    "shape": "去起点平移后的轨迹形状",
    "dynamics": "机体与相对末端速度",
    "full": "完整轨迹近似副本",
}


def read_similarity_episodes(root: Path, info: dict) -> dict[int, dict]:
    """Reuse validated pose loading, then join measured flight velocity and actions."""
    import pyarrow.parquet as pq

    data = read_episodes(root, info)
    widths = {"observation.base_lin_vel": 3, "observation.base_ang_vel": 3, "action": 8}
    for key, width in widths.items():
        if tuple(info["features"].get(key, {}).get("shape", ())) != (width,):
            raise ValueError(f"Similarity audit requires recorded {key}, shape ({width},); no zero filling.")
    groups = defaultdict(list)
    for path in sorted((root / "data").rglob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=4096, columns=["episode_index", "frame_index", *widths]
        ):
            for row in batch.to_pylist():
                groups[int(row["episode_index"])].append(row)
    if set(groups) != set(data):
        raise ValueError("Flight telemetry episode keys disagree with pose records.")
    for episode, rows in groups.items():
        rows.sort(key=lambda row: row["frame_index"])
        if [row["frame_index"] for row in rows] != list(range(len(data[episode]["time_s"]))):
            raise ValueError(f"Unaligned flight telemetry in episode {episode}.")
        for source, target in (
            ("observation.base_lin_vel", "base_lin_vel"),
            ("observation.base_ang_vel", "base_ang_vel"),
            ("action", "action"),
        ):
            array = np.asarray([row[source] for row in rows], dtype=np.float64)
            if array.shape != (len(rows), widths[source]) or not np.isfinite(array).all():
                raise ValueError(f"Invalid {source} values in episode {episode}.")
            data[episode][target] = array
    return data


def add_relative_velocity(data: dict, prepared: dict, distances: dict) -> None:
    """Differentiate measured relative positions before any phase alignment."""
    for episode, aligned in zip(prepared["ids"], prepared["aligned"]):
        values = data[episode]
        quaternion = values["base_quat"][:, [1, 2, 3, 0]]
        relative = Rotation.from_quat(quaternion).inv().apply(values["ee_pos"] - values["base_pos"])
        velocity = np.gradient(relative, values["time_s"], axis=0)
        aligned["relative_lin_vel"] = np.column_stack(
            [np.interp(aligned["time_s"], values["time_s"], velocity[:, axis]) for axis in range(3)]
        )
    arrays = np.stack([aligned["relative_lin_vel"] for aligned in prepared["aligned"]])
    n = len(arrays)
    matrix = np.zeros((n, n))
    phase_p95 = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            separation = np.linalg.norm(arrays[i] - arrays[j], axis=1)
            matrix[i, j] = matrix[j, i] = np.sqrt(np.mean(separation**2))
            phase_p95[i, j] = phase_p95[j, i] = np.quantile(
                separation.reshape(3, prepared["points_per_phase"]), 0.95, axis=1
            ).max()
    distances["relative_velocity_m_s"] = matrix
    distances["relative_velocity_phase_p95_m_s"] = phase_p95


def normalized_views(distances: dict, tolerance: dict) -> dict[str, np.ndarray]:
    """Worst normalized block distance; all required blocks must meet tolerance."""

    def largest(keys: list[str], scale: str) -> np.ndarray:
        return np.maximum.reduce([distances[key] / tolerance[scale] for key in keys])

    geometry = np.maximum.reduce(
        [
            largest(
                [
                    "ee_position_phase_p95_m",
                    "base_position_phase_p95_m",
                    "relative_position_phase_p95_m",
                    "ee_event_position_max_m",
                    "base_event_position_max_m",
                    "relative_event_position_max_m",
                    "ee_close_window_max_m",
                    "base_close_window_max_m",
                    "relative_close_window_max_m",
                ],
                "position_m",
            ),
            largest(
                [
                    "ee_orientation_phase_p95_deg",
                    "base_orientation_phase_p95_deg",
                    "relative_orientation_phase_p95_deg",
                    "ee_event_orientation_max_deg",
                    "base_event_orientation_max_deg",
                    "relative_event_orientation_max_deg",
                    "ee_close_window_orientation_max_deg",
                    "base_close_window_orientation_max_deg",
                    "relative_close_window_orientation_max_deg",
                ],
                "orientation_deg",
            ),
            distances["gripper_width_m"] / tolerance["width_m"],
        ]
    )
    shape = np.maximum.reduce(
        [
            largest(["ee_shape_m", "base_shape_m", "relative_shape_m"], "position_m"),
            largest(["ee_orientation_deg", "base_orientation_deg", "relative_orientation_deg"], "orientation_deg"),
            distances["gripper_width_m"] / tolerance["width_m"],
        ]
    )
    dynamics = np.maximum.reduce(
        [
            largest(["base_velocity_phase_p95_m_s", "relative_velocity_phase_p95_m_s"], "velocity_m_s"),
            distances["base_angular_velocity_phase_p95_deg_s"] / tolerance["angular_velocity_deg_s"],
        ]
    )
    timing = distances["timing_max_s"] / tolerance["timing_s"]
    action = np.maximum.reduce(
        [
            distances["action_position_phase_p95_m"] / tolerance["position_m"],
            distances["action_orientation_phase_p95_deg"] / tolerance["orientation_deg"],
            distances["action_gripper"] / tolerance["command"],
        ]
    )
    return {
        "timing": timing,
        "geometry": geometry,
        "shape": shape,
        "dynamics": dynamics,
        "full": np.maximum.reduce([geometry, dynamics, timing, action]),
    }


def group_summary(score: np.ndarray, ids: list[int]) -> dict:
    """Complete-link groups bound every within-group pair; not independent samples."""
    n = len(ids)
    if n < 2:
        raise ValueError("At least two demonstrations are needed for similarity comparisons.")
    if score.shape != (n, n) or not np.isfinite(score).all():
        raise ValueError("Pairwise scores must be a finite square matrix.")
    adjacent = score <= 1.0 + 1e-10
    np.fill_diagonal(adjacent, False)
    labels = fcluster(linkage(squareform(score, checks=True), method="complete"), t=1.0 + 1e-10, criterion="distance")
    groups = []
    for label in sorted(set(labels)):
        indices = np.flatnonzero(labels == label)
        medoid = indices[np.argmin(score[np.ix_(indices, indices)].mean(axis=1))]
        groups.append(
            {
                "representative_episode": ids[int(medoid)],
                "members": [ids[int(index)] for index in indices],
                "max_normalized_distance": float(score[np.ix_(indices, indices)].max()),
            }
        )
    groups.sort(key=lambda group: (-len(group["members"]), group["representative_episode"]))
    upper = np.triu_indices(n, 1)
    nearest = score.copy()
    np.fill_diagonal(nearest, np.inf)
    neighbor_indices = np.argmin(nearest, axis=1)
    return {
        "near_pair_count": int(adjacent[upper].sum()),
        "total_pair_count": len(upper[0]),
        "near_pair_fraction": float(adjacent[upper].mean()),
        "episodes_with_near_neighbor": int(adjacent.any(axis=1).sum()),
        "near_neighbor_fraction": float(adjacent.any(axis=1).mean()),
        "representative_group_count": len(groups),
        "groups": groups,
        "nearest": [
            {"episode": ids[i], "neighbor": ids[int(j)], "max_tolerance_ratio": float(score[i, j])}
            for i, j in enumerate(neighbor_indices)
        ],
    }


def summarize_coverage(data: dict, prepared: dict) -> dict:
    def stats(array: np.ndarray) -> dict:
        return {
            "min": np.min(array, axis=0).tolist(),
            "max": np.max(array, axis=0).tolist(),
            "mean": np.mean(array, axis=0).tolist(),
            "std": np.std(array, axis=0).tolist(),
        }

    phases = []
    for index, name in enumerate(prepared["phase_names"]):
        values = []
        for aligned in prepared["aligned"]:
            mask = aligned["phase_id"] == index
            values.append(
                np.column_stack(
                    [
                        np.linalg.norm(aligned["base_lin_vel"][mask], axis=1),
                        np.rad2deg(np.linalg.norm(aligned["base_ang_vel"][mask], axis=1)),
                        np.linalg.norm(aligned["relative_lin_vel"][mask], axis=1),
                    ]
                )
            )
        phases.append(
            {
                "phase": name,
                "columns": ["base_speed_m_s", "base_angular_speed_deg_s", "relative_speed_m_s"],
                "all_aligned_samples": stats(np.concatenate(values)),
                "episode_mean_values": stats(np.stack([value.mean(axis=0) for value in values])),
            }
        )
    return {
        "event_time_columns": ["close_command_zero_crossing_s", "reopen_command_zero_crossing_s", "recorded_end_s"],
        "event_times": stats(prepared["event_times_s"]),
        "phase_duration_columns": prepared["phase_names"],
        "phase_durations": stats(prepared["phase_durations_s"]),
        "initial_base_position_m": stats(np.stack([data[i]["base_pos"][0] for i in prepared["ids"]])),
        "initial_base_velocity_m_s": stats(np.stack([data[i]["base_lin_vel"][0] for i in prepared["ids"]])),
        "initial_base_angular_velocity_rad_s": stats(np.stack([data[i]["base_ang_vel"][0] for i in prepared["ids"]])),
        "operation_location_proxy_m": stats(prepared["event_ee_pos"]),
        "phase_flight_coverage": phases,
        "location_limit": "EE positions at command events are operation-location proxies, not recorded fruit/bin poses.",
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def plot_reports(prepared: dict, distances: dict, sweep: dict, output: Path) -> None:
    import matplotlib.pyplot as plt

    ids = prepared["ids"]
    middle = sweep["middle"]
    order_ids = [item for group in middle["geometry"]["groups"] for item in group["members"]]
    order = [ids.index(item) for item in order_ids]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), layout="constrained")
    specs = [
        ("ee_position_m", 1000, "EE absolute path RMS (mm)"),
        ("relative_shape_m", 1000, "Relative-EE path shape RMS (mm)"),
        ("base_velocity_m_s", 1000, "Base velocity vector RMS (mm/s)"),
        ("timing_max_s", 1, "Largest command-event / end-time difference (s)"),
    ]
    for ax, (key, scale, title) in zip(axes.flat, specs):
        values = distances[key][np.ix_(order, order)] * scale
        maximum = float(values.max())
        im = ax.imshow(values, cmap="viridis", vmin=0, vmax=maximum if maximum > 0 else 1.0, aspect="equal")
        if maximum == 0:
            title += "\nAll distances are zero"
        fig.colorbar(im, ax=ax, shrink=0.8)
        ticks = np.arange(0, len(ids), max(1, len(ids) // 10))
        ax.set_xticks(ticks, [order_ids[i] for i in ticks], rotation=90)
        ax.set_yticks(ticks, [order_ids[i] for i in ticks])
        ax.set_title(title)
        ax.set_xlabel("Episode (same order in every panel)")
        ax.set_ylabel("Episode")
    fig.savefig(output / "similarity_matrices.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    view_keys = list(VIEW_NAMES)
    labels = ["Timing", "Absolute geometry", "Path shape", "Dynamics", "Full nearcopy"]
    x = np.arange(len(view_keys))
    for index, (name, color) in enumerate(zip(TOLERANCES, ("#3675a2", "#e39b32", "#7e549e"))):
        axes[0].bar(
            x + (index - 1) * 0.25,
            [100 * sweep[name][key]["near_neighbor_fraction"] for key in view_keys],
            width=0.25,
            color=color,
            label=name,
        )
        axes[1].bar(
            x + (index - 1) * 0.25,
            [sweep[name][key]["representative_group_count"] for key in view_keys],
            width=0.25,
            color=color,
            label=name,
        )
    for ax in axes:
        ax.set_xticks(x, labels, rotation=25, ha="right")
        ax.legend(title="Analysis tolerance")
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Episodes with a near neighbor (%)")
    axes[0].set_ylim(0, 105)
    axes[1].set_ylabel("Complete-link representative groups")
    axes[1].set_ylim(0, len(ids) + 1)
    fig.suptitle("Sensitivity to provisional tolerances; group count is NOT effective sample size")
    fig.savefig(output / "similarity_sensitivity.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for event, label, marker in ((0, "Close command", "o"), (1, "Reopen command", "x")):
        poses = prepared["event_ee_pos"][:, event]
        axes[0, 0].scatter(poses[:, 1], poses[:, 2], label=label, marker=marker, alpha=0.65)
        axes[0, 1].plot(ids, prepared["event_times_s"][:, event], ".", label=label)
    axes[0, 0].set(xlabel="EE y (m)", ylabel="EE z (m)", title="Operation-location proxies (not object poses)")
    axes[0, 1].set(xlabel="Episode", ylabel="Recorded time (s)", title="Unwarped command-event timing")
    for ax, key, label in (
        (axes[1, 0], "base_lin_vel", "Base speed (m/s)"),
        (axes[1, 1], "relative_lin_vel", "Relative-EE speed (m/s)"),
    ):
        values = np.stack([np.linalg.norm(row[key], axis=1) for row in prepared["aligned"]])
        phase = prepared["aligned"][0]["phase_id"] + prepared["aligned"][0]["phase_u"]
        ax.plot(phase, np.median(values, axis=0), color="#3478b4")
        ax.fill_between(phase, *np.quantile(values, [0.1, 0.9], axis=0), color="#3478b4", alpha=0.2)
        ax.set(
            xlabel="Command phase + within-phase progress",
            ylabel=label,
            title="Median and 10–90% envelope; physical speed retained",
        )
        ax.set_xticks([0.5, 1.5, 2.5], ["Before close", "Closed period", "After reopen"])
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    axes[0, 1].legend()
    fig.savefig(output / "coverage_and_timing.png", dpi=170)
    plt.close(fig)


def write_report(summary: dict, output: Path) -> None:
    n = summary["episodes_analyzed"]
    lines = [
        "# 示范相似性评测",
        "",
        f"实际分析 {n} 条完整示范，共 {n * (n - 1) // 2} 对。",
        "",
        "这些结果描述当前示范内部的重复与覆盖，不直接判断模型是否过拟合。",
        "",
        "## 中档分析容差下的结果",
        "",
        "| 比较方面 | 有近邻的示范 | 近邻示范占比 | 代表组数 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, name in VIEW_NAMES.items():
        row = summary["tolerance_sweep"]["middle"][key]
        lines.append(
            f"| {name} | {row['episodes_with_near_neighbor']}/{n} | {100 * row['near_neighbor_fraction']:.1f}% | {row['representative_group_count']} |"
        )
    lines.extend(
        [
            "",
            "中档容差为位置10毫米、姿态5度、机体/相对末端速度0.05米每秒、机体角速度5度每秒、开度2毫米、指令0.1、关键时刻0.25秒。它们是预设分析设置，尚未标定为任务等价边界。严格和宽松两档用于敏感性检查。",
            "",
            "代表组使用完整链接聚类，组内任意两条都满足对应容差；组数不是有效独立样本数。完整轨迹副本少也不能证明动态条件覆盖充分。",
            "",
            "## 如何阅读文件",
            "",
            "- similarity_matrices.png：绝对空间、相对轨迹形状、速度和时序的物理距离；颜色低表示接近。",
            "- similarity_sensitivity.png：各档容差下的近邻占比和代表组数。",
            "- coverage_and_timing.png：作业位置代理、真实事件时间，以及跨示范的速度范围。",
            "- pairwise_distances.csv：每一对示范的全部物理距离。",
            "- nearest_neighbors.csv：每种视角下最相近的另一条示范；距离比值小于等于1才满足中档容差。",
            "",
            "## 轻量预测诊断",
            "",
        ]
    )
    probe = summary["predictability_probe"]
    lines.append("预测结果详见 summary.json 中 predictability_probe。此诊断只使用数值状态，不含图像，也不训练π0.5。")
    if probe.get("status") == "skipped":
        lines.append("本次未执行预测诊断：" + str(probe.get("reason", "未满足诊断条件")))
    elif probe.get("status") == "ok":
        lines.extend(
            [
                "",
                "| 预测器 | 相对目标位置误差（毫米） | 旋转向量误差（度） | 夹爪指令误差 |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        candidates = [("训练折平均动作", probe["constant_reference"])]
        candidates.extend(
            (label, probe["models"][key])
            for key, label in (
                ("phase_only", "仅离线阶段"),
                ("phase_ee", "阶段＋当前末端状态"),
                ("phase_ee_base_pose", "再加机体位姿"),
                ("phase_ee_flight", "再加机体速度"),
            )
        )
        for label, row in candidates:
            lines.append(
                f"| {label} | {row['position_rmse_mm']:.4f} | {row['rotation_vector_rmse_deg']:.4f} | {row['gripper_mae']:.5f} |"
            )
        lines.extend(
            [
                "",
                "误差来自按完整回合和近似副本组隔离的交叉验证。较小误差表示这批数据内部更容易预测；它不是π0.5测试结果。阶段变量包含事后已知的指令事件和结束时间，只是诊断工具。",
            ]
        )
    lines.extend(
        [
            "",
            "## 决策依据",
            "",
            "1. 若仅时序接近、空间和动态有实质差异，可以保留这批作为初步训练集，并按完整示范和条件划分评测。",
            "2. 若完整近似副本很多，或多档容差下只有少量代表组，应优先补充新条件；相近示范可降低采样权重，但本程序不会删除数据。",
            "3. 若空间不同而轨迹形状、时序、速度响应高度一致，应把它作为正常工况组；还不足以独立证明飞行状态驱动的协同。",
            "4. 预测诊断中，加入速度能否改善未见回合的动作预测，只提供辅助证据。改善不证明因果协同，没有改善也不证明飞行状态无用。",
            "5. 是否进行长时间训练，应结合上述结果与一组独立闭环测试决定；没有普适的相似度百分比能保证训练有效。",
            "",
            "## 限制",
            "",
            "阶段对齐使用事后已知的夹爪指令过零事件，并非部署输入，也不是果实脱枝时刻。三个阶段各取相同样本数，因此空间和动态距离按阶段均衡。事件时刻和物理速度另外保留，未用时间对齐消除速度差异。",
            "",
            "形状比较只去除每条轨迹整体起点平移，不去除旋转或幅度；它与绝对空间比较分开报告。闭夹指令之后的短窗口另外检查，以减少短暂接触差异被全程平均掩盖的风险。",
            "",
            "当前记录不能直接恢复所有关节运动和真实物体布局。作业位置代理不能代替完整场景多样性。图像拼图若启用，仅用于人工核查，不转换为未经验证的语义相似度分数。",
            "",
            "分析器目前要求一次闭夹再张开的示范；检测到重抓或缺失事件会明确停止，不会把多次重试静默压缩成一次。",
            "",
        ]
    )
    (output / "report_zh.md").write_text("\n".join(lines), encoding="utf-8")


def write_image_samples(root: Path, info: dict, data: dict, prepared: dict, output: Path) -> dict:
    """Optional embedded-image contact sheets; visual inspection, not a similarity metric."""
    import pyarrow.parquet as pq
    from PIL import Image, ImageDraw

    keys = [
        key
        for key, feature in info["features"].items()
        if key.startswith("observation.images.") and feature.get("dtype") == "image"
    ]
    if not keys:
        return {
            "status": "skipped",
            "reason": "No embedded image feature; numeric audit does not decode video columns.",
        }
    key = "observation.images.ee_camera" if "observation.images.ee_camera" in keys else keys[0]
    wanted = {}
    for index, episode in enumerate(prepared["ids"]):
        t = data[episode]["time_s"]
        close, reopen = prepared["anchors_s"][index][1:3]
        times = [max(float(t[0]), close - 0.5), min(reopen, close + 0.5), max(close, reopen - 0.2)]
        for column, time in enumerate(times):
            frame = int(np.argmin(np.abs(t - time)))
            wanted.setdefault((episode, frame), []).append(column)
    thumbnails, failures = {}, []
    for path in sorted((root / "data").rglob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["episode_index", "frame_index", key]):
            episode_column = batch.column(batch.schema.get_field_index("episode_index")).to_pylist()
            frame_column = batch.column(batch.schema.get_field_index("frame_index")).to_pylist()
            images = batch.column(batch.schema.get_field_index(key))
            for row_index, (episode, frame) in enumerate(zip(episode_column, frame_column)):
                columns = wanted.get((int(episode), int(frame)))
                if columns is None:
                    continue
                try:
                    item = images[row_index].as_py()
                    if isinstance(item, dict) and item.get("bytes"):
                        image = Image.open(io.BytesIO(item["bytes"]))
                    elif isinstance(item, dict) and item.get("path"):
                        image_path = (root / item["path"]).resolve()
                        image_path.relative_to(root.resolve())
                        image = Image.open(image_path)
                    else:
                        raise ValueError("Unsupported embedded-image value.")
                    image = image.convert("RGB")
                    image.thumbnail((240, 180))
                    for column in columns:
                        thumbnails[(int(episode), column)] = image.copy()
                except Exception as exc:
                    failures.append({"episode": int(episode), "frame": int(frame), "error": str(exc)})
    image_root = output / "image_samples"
    image_root.mkdir()
    labels = ["Before close (-0.5 s)", "After close (+0.5 s)", "Before reopen (-0.2 s)"]
    for page in range(0, len(prepared["ids"]), 10):
        ids = prepared["ids"][page : page + 10]
        sheet = Image.new("RGB", (800, 35 + len(ids) * 195), "white")
        draw = ImageDraw.Draw(sheet)
        for column, label in enumerate(labels):
            draw.text((65 + column * 245, 10), label, fill="black")
        for row_index, episode in enumerate(ids):
            y = 35 + row_index * 195
            draw.text((5, y + 5), f"Ep {episode}", fill="black")
            for column in range(3):
                image = thumbnails.get((episode, column))
                if image is not None:
                    sheet.paste(image, (65 + column * 245, y))
        sheet.save(image_root / f"episodes_{ids[0]:03d}_{ids[-1]:03d}.jpg", quality=90)
    return {
        "status": "complete" if not failures and len(thumbnails) == 3 * len(data) else "partial",
        "camera": key,
        "sampled_images": len(thumbnails),
        "expected_images": 3 * len(data),
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--latest", action="store_true", help="Latest completed flight80 session in this checkout.")
    source.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--points-per-phase", type=int, default=40)
    parser.add_argument("--skip-probe", action="store_true")
    parser.add_argument(
        "--with-images", action="store_true", help="Also read embedded images for manual contact sheets."
    )
    args = parser.parse_args()
    root, session, info = resolve_dataset(args.dataset_root, args.latest)
    print(f"DATASET_ROOT={root}", flush=True)
    data = read_similarity_episodes(root, info)
    if len(data) < 2:
        raise ValueError("At least two complete demonstrations are required.")
    output = args.output_dir or session / "similarity_audit" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    prepared = prepare_episodes(data, points_per_phase=args.points_per_phase)
    distances = pairwise_metrics(prepared)
    add_relative_velocity(data, prepared, distances)
    ids = prepared["ids"]
    sweep, scores = {}, {}
    for name, tolerance in TOLERANCES.items():
        scores[name] = normalized_views(distances, tolerance)
        sweep[name] = {key: group_summary(value, ids) for key, value in scores[name].items()}
    print(f"[OK] Compared {len(ids) * (len(ids) - 1) // 2} episode pairs.", flush=True)
    if args.skip_probe:
        probe = {"status": "skipped", "reason": "--skip-probe requested"}
    else:
        from similarity_probe import run_predictability_probe

        adjacent = scores["middle"]["full"] <= 1.0 + 1e-10
        _, groups = connected_components(adjacent, directed=False)
        print("Running grouped CPU predictability diagnostic (no images or policy weights)...", flush=True)
        probe = run_predictability_probe(prepared, groups=groups, seed=0, folds=5)
    images = (
        write_image_samples(root, info, data, prepared, output)
        if args.with_images
        else {"status": "skipped", "reason": "Use --with-images for optional embedded-image contact sheets."}
    )
    upper = np.triu_indices(len(ids), 1)
    metric_summaries = {
        key: {
            name: float(value)
            for name, value in zip(
                ("minimum", "p25", "median", "p75", "maximum"), np.quantile(matrix[upper], [0, 0.25, 0.5, 0.75, 1])
            )
        }
        for key, matrix in distances.items()
    }
    pair_order = sorted(zip(*upper), key=lambda pair: scores["middle"]["full"][pair])
    examples = {}
    for label, selected in (("closest_full_pairs", pair_order[:5]), ("farthest_full_pairs", pair_order[-5:][::-1])):
        examples[label] = [
            {
                "episode_a": ids[i],
                "episode_b": ids[j],
                "full_max_tolerance_ratio": float(scores["middle"]["full"][i, j]),
                "distances": {key: float(value[i, j]) for key, value in distances.items()},
            }
            for i, j in selected
        ]
    summary = {
        "schema_version": 1,
        "dataset_root": str(root),
        "episodes_analyzed": len(ids),
        "pair_count": len(ids) * (len(ids) - 1) // 2,
        "points_per_phase": args.points_per_phase,
        "phase_names": prepared["phase_names"],
        "tolerances": TOLERANCES,
        "tolerance_sweep": sweep,
        "coverage": summarize_coverage(data, prepared),
        "pairwise_metric_summaries": metric_summaries,
        "example_pairs": examples,
        "predictability_probe": probe,
        "image_samples": images,
        "interpretation": {
            "near_neighbor_fraction": "Fraction of episodes having at least one OTHER episode within the declared tolerances.",
            "pair_fraction": "Fraction of unordered distinct episode pairs within tolerance; different denominator from near-neighbor fraction.",
            "groups": "Complete-link groups, every within-group pair within tolerance; not effective independent sample size.",
            "cv_groups": "Connected components of middle full-nearcopy graph; conservative anti-leakage groups can be larger than complete-link groups.",
            "shape": "Subtract whole-episode initial translation separately per position channel; retain rotations and amplitudes.",
            "tolerances": "Provisional analysis settings and sensitivity checks, not calibrated task-equivalence bounds or training-quality cutoffs.",
            "limits": "Numeric within-collection similarity cannot establish image/semantic diversity, causal use of flight state, or closed-loop policy generalization.",
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    pairs = [
        {"episode_a": ids[i], "episode_b": ids[j], **{key: float(value[i, j]) for key, value in distances.items()}}
        for i in range(len(ids))
        for j in range(i + 1, len(ids))
    ]
    write_csv(output / "pairwise_distances.csv", pairs)
    neighbors = []
    for key in VIEW_NAMES:
        for row in sweep["middle"][key]["nearest"]:
            i, j = ids.index(row["episode"]), ids.index(row["neighbor"])
            neighbors.append(
                {"view": key, **row, **{metric: float(matrix[i, j]) for metric, matrix in distances.items()}}
            )
    write_csv(output / "nearest_neighbors.csv", neighbors)
    write_report(summary, output)
    import matplotlib

    matplotlib.use("Agg")
    plot_reports(prepared, distances, sweep, output)
    print("[OK] Numeric audit and reports complete.")
    for key, label in VIEW_NAMES.items():
        row = sweep["middle"][key]
        print(
            f"{label}: {row['episodes_with_near_neighbor']}/{len(ids)} have near neighbors; {row['representative_group_count']} representative groups."
        )
    print(f"ANALYSIS_ROOT={output.resolve()}")


if __name__ == "__main__":
    main()
