# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Plot observed CBAG trial outcomes without interpolation or imputation."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as Curve

INK = "#13374A"
MUTED = "#435F70"
GRID = "#D8E3E9"
OK = "#007867"
MISS = "#65548C"
CONTACT = "#2773B0"
COLORS = {
    "夹稳": OK,
    "留枝": "#B84238",
    "掉果": "#DC8006",
    "未夹住": MISS,
    "碰果梗": CONTACT,
    "中止": "#882E68",
    "无效": "#687788",
    "未夹稳": "#986727",
}
LABELS = {
    "夹稳": "摘下并夹稳",
    "留枝": "仍在枝上",
    "掉果": "摘下后掉落",
    "未夹住": "未夹住",
    "碰果梗": "碰到果梗",
    "中止": "保护中止",
    "无效": "初始化无效",
    "未夹稳": "其他未夹稳",
}
FONT_DIR = Path(__file__).resolve().parent / "fonts"
WIDTH, HEIGHT = 1620, 1110


def figures(out: Path, rows: list[dict], cal: list[dict], ev: list[dict]) -> None:
    """Write Boundary figures and optionally the independent calibration and Eval observations."""
    out.mkdir(parents=True, exist_ok=True)
    _fonts()
    _map_panel(out, rows)
    if cal:
        _map_panel(out, cal, calibration=True)
    _force_panel(out, rows, ev)


@lru_cache(maxsize=1)
def _fonts() -> tuple[str, str]:
    """Prefer the optional local subset, then look for installed CJK fonts with the required glyphs."""
    regular, bold = (FONT_DIR / f"GridSC-{weight}.otf" for weight in ("Regular", "Bold"))
    if regular.is_file() and bold.is_file():
        return str(regular), str(bold)

    # Scanning system fonts also catches fonts installed after Matplotlib last wrote its cache.
    by_name = sorted(
        font_manager.findSystemFonts(),
        key=lambda path: (
            not any(name in Path(path).stem.lower() for name in ("notosanscjk", "sourcehansans", "yahei")),
            "bold" in Path(path).stem.lower(),
            path,
        ),
    )
    samples = "柠檬抓取位置夹稳留枝直接拉高度偏差向右竖力−"
    for filename in by_name:
        try:
            face = font_manager.get_font(filename)
            if not all(face.get_char_index(ord(char)) for char in samples):
                continue
            options = [
                f for f in font_manager.fontManager.ttflist if f.name == face.family_name and f.style == "normal"
            ]
            for variant in options:
                if str(variant.weight) in ("bold", "700") and Path(variant.fname).is_file():
                    return filename, variant.fname
            return filename, filename
        except (OSError, RuntimeError):
            continue
    raise RuntimeError(
        "Chinese figures require a CJK font. Install fonts-noto-cjk on Ubuntu or place "
        f"GridSC-Regular.otf and GridSC-Bold.otf in {FONT_DIR}, then rerun the plot command."
    )


def _sheet() -> tuple[Figure, Axes]:
    fig = Figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()
    return fig, ax


def _text(
    ax: Axes,
    x: float,
    y: float,
    label: str,
    size: float = 24,
    color: str = INK,
    bold: bool = False,
    align: str = "left",
    rotation: int = 0,
) -> None:
    font = FontProperties(fname=_fonts()[int(bold)], size=size * 0.72)
    ax.text(x, y, label, ha=align, va="center", fontproperties=font, color=color, rotation=rotation, zorder=9)


def _line(ax: Axes, x: float, y: float, end_x: float, end_y: float, color: str = GRID, width: float = 1.2) -> None:
    ax.plot([x, end_x], [y, end_y], color=color, lw=width, solid_capstyle="round", zorder=1)


def _mark(ax: Axes, x: float, y: float, outcome: str, r: float = 8.6) -> None:
    """Each marker has the same meaning in the legend and the site matrix."""
    color = COLORS[outcome]
    if outcome in {"留枝", "中止"}:
        angle = math.pi / 4 if outcome == "留枝" else 0
        for theta in (angle, angle + math.pi / 2):
            dx, dy = r * math.cos(theta), r * math.sin(theta)
            ax.plot([x - dx, x + dx], [y - dy, y + dy], color=color, lw=r * 0.41, solid_capstyle="round", zorder=7)
        return
    if outcome == "夹稳":
        patch = Circle((x, y), r)
    elif outcome in {"掉果", "未夹稳"}:
        sign = 1 if outcome == "掉果" else -1
        patch = Polygon(
            [(x - r * 1.15, y - 0.88 * r * sign), (x + r * 1.15, y - 0.88 * r * sign), (x, y + sign * 1.15 * r)]
        )
    elif outcome == "未夹住":
        patch = Rectangle((x - r * 0.75, y - r * 0.75), 1.5 * r, 1.5 * r)
    elif outcome == "碰果梗":
        patch = Polygon([(x, y - r * 1.2), (x + r * 1.1, y), (x, y + r * 1.2), (x - r * 1.1, y)])
    else:
        ax.add_patch(Circle((x, y), r * 0.8, fc="white", ec=color, lw=2.8, zorder=7))
        return
    patch.set(facecolor=color, edgecolor="none", zorder=7)
    ax.add_patch(patch)


def _signed(value: int) -> str:
    return (f"{value:+}" if value else "0").replace("-", "−")


def _lemon(ax: Axes, x: float, y: float, z: int, scale: float = 0.88) -> None:
    """Use one schematic fruit outline and shift both fingertips vertically with Z."""

    def xy(a: float, b: float) -> tuple[float, float]:
        return x + a * scale, y + b * scale

    def path(points: list[tuple[int, int]], fill: str, edge: str) -> None:
        verts = [xy(*q) for q in points]
        commands = [Curve.MOVETO] + [Curve.CURVE4] * (len(verts) - 1)
        ax.add_patch(PathPatch(Curve(verts, commands), fc=fill, ec=edge, lw=1.35, zorder=3))

    _line(ax, x, y - 66 * scale, x + 3 * scale, y - 84 * scale, "#63844D", 3)
    path([(0, -76), (16, -99), (46, -95), (58, -89), (45, -72), (19, -65), (0, -76)], "#82AE6D", "#5F8D51")
    path(
        [
            (0, -72),
            (11, -72),
            (14, -64),
            (24, -57),
            (63, -32),
            (59, 28),
            (25, 53),
            (11, 62),
            (12, 72),
            (0, 72),
            (-12, 72),
            (-11, 62),
            (-25, 53),
            (-59, 28),
            (-63, -32),
            (-24, -57),
            (-14, -64),
            (-11, -72),
            (0, -72),
        ],
        "#FBE178",
        "#CE9D28",
    )
    ax.add_patch(Ellipse(xy(-20, -29), 12 * scale, 29 * scale, angle=31, fc="#FFF5BD", ec="none", zorder=5))
    for a, b in [(22, 19), (31, 7), (25, 1), (16, 28)]:
        ax.add_patch(Circle(xy(a, b), 2.35 * scale, fc="#E5B644", ec="none", zorder=5))
    gap = 49.5 * math.sqrt(1 - (z / 36) ** 2) if abs(z) < 36 else 15
    v = -z * 1.82
    for sign in (-1, 1):
        lo = gap if sign == 1 else -gap - 39
        ax.add_patch(
            FancyBboxPatch(
                xy(lo, v - 12),
                39 * scale,
                24 * scale,
                boxstyle="round,pad=0,rounding_size=3",
                ec=INK,
                fc="#B3CCD9",
                lw=1.3,
                zorder=6,
            )
        )
        ax.add_patch(
            Rectangle(
                xy(gap if sign == 1 else -gap - 9, v - 14),
                9 * scale,
                28 * scale,
                ec="none",
                fc=INK,
                zorder=7,
            )
        )
        ax.add_patch(Circle(xy(sign * (gap + 25), v), 4.4 * scale, fc=INK, ec="none", zorder=7))


def _heading(ax: Axes, title: str, subtitle: str, label: str) -> None:
    _text(ax, 58, 62, title, 44, INK, True)
    _text(ax, 1560, 64, label, 24, OK, True, "right")
    _text(ax, 60, 126, subtitle, 25, MUTED)
    _line(ax, 60, 164, 1560, 164, GRID, 1.6)


def _publish(fig: Figure, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / (name + "." + ext), dpi=200, facecolor="white")
    fig.clear()


def _examples(ax: Axes, cells: dict[tuple[int, int], list[dict]], focus: int, heights: list[int]) -> None:
    _line(ax, 976, 271, 976, 986)
    _text(ax, 1020, 297, "看浅黄色这一列", 29, INK, True)
    _text(ax, 1020, 350, f"固定深度 X = {_signed(focus)} 毫米，只改抓取高度。", 22.3, MUTED)
    for j, z in enumerate(heights):
        cy = 466 + 179 * j
        counts = Counter(r["outcome"] for r in cells.get((focus, z), []))
        _lemon(ax, 1123, cy + 6, z)
        level = ("偏高 " if z > 0 else "偏低 ") + str(abs(z)) + " 毫米" if z else "与果心等高"
        _text(ax, 1260, cy - 25, level, 24, MUTED)
        if not counts:
            _text(ax, 1260, cy + 24, "待测", 28, MUTED, True)
        elif len(counts) == 1:
            key, n = next(iter(counts.items()))
            _text(ax, 1260, cy + 24, f"{n} 次" + ("都" if n > 1 else "") + LABELS[key], 28, COLORS[key], True)
        else:
            valid = sum(counts.values()) - counts["中止"] - counts["无效"]
            _text(ax, 1260, cy + 24, f"{valid} 次有效，{counts['夹稳']} 次夹稳", 26, INK, True)
        if j < 2:
            _line(ax, 1020, cy + 87, 1552, cy + 87)
    contrast = all(
        len(cells.get((focus, z), [])) == 4 and all(t["outcome"] == target for t in cells[focus, z])
        for z, target in [(-20, "掉果"), (-15, "夹稳")]
    )
    note = "从偏低 20 毫米处上移 5 毫米，结果从全掉到全稳。" if contrast else "示意图仅展示高度变化。"
    _text(ax, 1020, 965, note, 20.5, MUTED)


def _map_panel(out: Path, rows: list[dict], calibration: bool = False) -> None:
    """Plot one measured 7 by 7 design, retaining true spatial distances and missing sites."""
    xs = list(range(-60, 1, 10)) if calibration else [-45, -40, -35, -20, 0, 5, 10]
    zs = list(range(-45, 46, 15)) if calibration else [-25, -20, -15, 0, 15, 20, 25]
    seeds = (7700, 7701) if calibration else (7801, 7806)
    cells = defaultdict(list)
    seen = set()
    for row in rows:
        x, z, level, seed = row["x"], row["z"], row["level"], row["seed"]
        key = (x, z, level, seed)
        if x not in xs or z not in zs or level not in ("near", "far") or seed not in seeds or key in seen:
            raise ValueError(f"Unexpected or duplicate direct pull: {key}")
        seen.add(key)
        cells[x, z].append(row)

    fig, ax = _sheet()
    pending = len(xs) * len(zs) - len(cells)
    counts = Counter(r["outcome"] for r in rows)
    incomplete = counts["无效"] + counts["中止"]
    caption = f"已测 {len(cells)} 个位置，另有 {pending} 个位置待测。" if pending else "49 个位置均已测试。"
    if incomplete:
        caption += f"其中 {incomplete} 次未完成。"
    if calibration:
        caption += "这里使用早期标定的果实布局，与边界测试分开统计。"
        _heading(ax, "柠檬抓取范围初测", caption, "AM-Bench   /   初始标定")
    else:
        caption += "夹爪首次合拢后直接回拉，全程不重抓。"
        _heading(ax, "抓在哪里，能摘下并夹稳柠檬？", caption, "AM-Bench   /   抓取边界")

    active = [k for k in LABELS if counts[k]]
    span = min(276, 1450 / max(1, len(active) + int(bool(pending))))
    for index, key in enumerate(active):
        u = 79 + index * span
        _mark(ax, u, 212, key, 10.8)
        _text(ax, u + 23, 211, f"{LABELS[key]}  {counts[key]} 次", min(23, (span - 28) / 9), INK, True)
    if pending:
        desc = "待测 = 本轮还没有抓取记录" if len(active) < 5 else "待测 = 未测"
        _text(ax, 71 + len(active) * span, 211, desc, 22, "#39658B", True)

    scale = min(740 / (xs[-1] - xs[0]), 606 / (zs[-1] - zs[0]))

    def xpos(x: int) -> float:
        return 530 + scale * (x - (xs[0] + xs[-1]) / 2)

    def ypos(z: int) -> float:
        return 589 - z * scale

    x1, x2 = xpos(xs[0]), xpos(xs[-1])
    y1, y2 = ypos(zs[-1]), ypos(zs[0])
    focus = -20 if calibration else -40
    ax.add_patch(Rectangle((xpos(focus) - 28, y1 - 31), 56, y2 - y1 + 62, fc="#FFF5D9", ec="none", zorder=0))
    for x in xs:
        _line(ax, xpos(x), y1 - 30, xpos(x), y2 + 30)
        _text(ax, xpos(x), y2 + 46, _signed(x), 22, INK if x == focus else MUTED, x == focus, "center")
    for z in zs:
        _line(ax, x1 - 30, ypos(z), x2 + 30, ypos(z))
        _text(ax, x1 - 46, ypos(z), _signed(z), 22, MUTED, False, "right")
    _text(ax, 165 if calibration else 54, 589, "高度偏差 Z（毫米）    向上更高", 23, INK, True, "center", 90)
    _text(ax, 530, 990, "深度偏差 X（毫米）    向右伸得更深", 23, INK, True, "center")
    for x in xs:
        for z in zs:
            cx, cy = xpos(x), ypos(z)
            group = cells.get((x, z), [])
            fill = "#FFF5D9" if x == focus else "white"
            ax.add_patch(Rectangle((cx - 24.7, cy - 20), 49.4, 40, fc=fill, ec="none", zorder=3))
            if not group:
                _text(ax, cx, cy, "待测", 19, "#416D91", False, "center")
            for row in group:
                dx = 11.2 if row["seed"] == seeds[1] else -11.2
                dy = 11.1 if row["level"] == "far" else -11.1
                _mark(ax, cx + dx, cy + dy, row["outcome"], 8.8)
    _examples(ax, cells, focus, [30, 0, -45] if calibration else [15, -15, -20])
    _line(ax, 60, 1018, 1560, 1018, GRID, 1.5)
    note = f"一个符号代表一次抓取。上排为近距离，下排为远距离，左右分别对应布局 {seeds[0]} 和 {seeds[1]}。"
    _text(ax, 62, 1061, note, 21, MUTED)
    _publish(fig, out, "calibration_map" if calibration else "boundary_map")


def _force_panel(out: Path, rows: list[dict], evaluation: list[dict]) -> None:
    groups = []
    for source, color, label, marker in [(rows, MISS, "边界测试", "o"), (evaluation, CONTACT, "独立评测", "D")]:
        group = [r for r in source if r.get("fz") is not None and math.isfinite(r["fz"])]
        if group:
            groups.append((group, color, label, marker))
    all_rows = [r for group, *_ in groups for r in group]
    if not all_rows:
        return
    fig, ax = _sheet()
    large = [r for r in all_rows if abs(r["z"]) >= 20]
    same = sum(r["fz"] * r["z"] > 0 for r in large)
    detail = f"在高度偏差至少 20 毫米的 {len(large)} 次抓取中，{same} 次的竖直合力与偏差同号。" if large else ""
    if any(0 < abs(r["z"]) < 20 and r["fz"] * r["z"] < 0 for r in all_rows):
        detail += "偏差较小时存在反例。"
    _heading(ax, "从夹爪受力看抓得偏高还是偏低", detail, "AM-Bench   /   受力分析")
    frame = fig.add_axes([0.115, 0.205, 0.84, 0.53])
    frame.axhspan(-0.20, 0.20, color="#DCECF7", zorder=0)
    frame.axhline(0, color="#668594", lw=1, zorder=1)
    frame.grid(axis="y", color=GRID, lw=0.7)
    frame.set_axisbelow(True)
    for index, (group, color, label, marker) in enumerate(groups):
        x = 98 + index * 389
        ax.plot(x, 217, marker=marker, ms=12, color=color, ls="none")
        _text(ax, x + 24, 215, f"{label}的直接拉取（{len(group)} 次）", 22.5, INK, True)
        offset = 0.96 * (index - (len(groups) - 1) / 2)
        frame.scatter(
            [r["z"] + offset for r in group],
            [r["fz"] for r in group],
            s=63,
            color=color,
            marker=marker,
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
            alpha=0.85,
        )
    _text(ax, 919, 215, "浅蓝带内的力较小，暂不据此调整高度", 22.5, MUTED)
    frame.set_xlim(-33, 33)
    values = [r["fz"] for r in all_rows]
    frame.set_ylim(min(-0.2, min(values)) - 0.23, max(0.2, max(values)) + 0.24)
    frame.set_xticks(sorted({r["z"] for r in all_rows}))
    frame.tick_params(labelsize=15, colors=INK, pad=8)
    for spine in frame.spines.values():
        spine.set_color("#9CB1BE")
    _text(ax, 64, 586, "双指竖直合力（牛顿）", 25, INK, True, "center", 90)
    _text(ax, 858, 969, "偏低                    高度偏差 Z（毫米）                    偏高", 24, INK, True, "center")
    _line(ax, 60, 1014, 1560, 1014)
    note = "取首次闭合最后 0.15 秒的竖直合力中位数。"
    if len(groups) == 2:
        note += "两组标记左右错开以便辨认，"
    note += "部分点重叠。±0.20 牛顿为探索阈值。"
    _text(ax, 62, 1057, note, 21, MUTED)
    _publish(fig, out, "contact_force")
