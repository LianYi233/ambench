# CBAG 二维抓取边界补测

夹爪按预设深度和高度合拢，随后直接回拉，观察柠檬是否脱离树枝并一直留在夹爪中。每个位置覆盖近、远两种起始距离和两种果实布局（7801、7806）。这组实验只测一次抓取的效果。要比较 CBAG 主动重抓与直接拉取的差异，请使用[独立对照评测](../CBAG2D_PILOT.md)。

原有 28 个位置，共 112 次。补测其余 21 个位置，共 84 次。两组覆盖同一张 7 × 7 位置图，合计 196 次。早期标定恰好也有 196 次，使用不同的坐标和果实布局，单独统计。

## 在原仿真机运行

在仓库根目录执行以下命令。脚本会尝试加载仓库上一级的 `activate_ambench.sh` 或 Isaac Lab 虚拟环境。如果环境另有安装位置，请先激活能运行原 CBAG 实验的环境。

```bash
bash scripts/intrinsic_coupling/cbag2d_grid/run_grid.sh run
```

脚本从仓库上一级的 `outputs/intrinsic_coupling/branch-cbag2d-v1/` 读取原实验。启动补测前会逐条核验 `boundary/plan.json` 和 `boundary/trials/<id>/` 下的 `summary.json` 与 `trajectory.csv`。原始视频可以不在本机。若使用原实验归档，请先解压到包含 `boundary/` 的目录，并将该目录作为第二个参数。

```bash
ROOT="$HOME/AMBench/outputs/intrinsic_coupling/branch-cbag2d-v1"
bash scripts/intrinsic_coupling/cbag2d_grid/run_grid.sh plot "$ROOT"
```

| 模式 | 用途 |
| --- | --- |
| `plan` | 在 CPU 上检查全部补测轨迹。只需要原始计划和仓库依赖 |
| `one` | 运行或核验清单中的第一条。之后用 `run` 继续 |
| `run` | 使用 GPU 0 依次补测，保留三路视频，完成后核验、打包、绘图 |
| `analyze` | 全部完成后，重新校验补测轨迹和视频，打包并绘图 |
| `plot` | 在 CPU 上重绘。没有完整补测汇总时，只展示原有 112 次 |

**中断后重复运行同一命令即可。** 已有计划和完成记录会先经过校验。若使用过独立补测包，请指向同一实验根目录，脚本会识别旧版计划。失败、保护中止和无效初始化都会保留。若检测到版本或试验记录不一致，脚本会停止并给出原因。

## 查看结果

原实验目录下会新增 `boundary_fill84/`。原来的 `boundary/` 和模型保持不变。

- `figures/explore.html` 可在浏览器中离线打开。点选位置或按方向键，查看每次结果与双指竖直合力。每组符号的上排对应近距，下排对应远距。
- `figures/boundary_map.png` 和同名 PDF 按实际毫米间距排布。绿色圆点表示摘下并夹稳，红叉表示留枝，橙色倒三角表示摘下后掉落。浅黄色列用于比较不同高度。没有试验记录的位置标为待测。
- `figures/contact_force.png` 展示首次合拢末尾 0.15 秒内双指竖直合力的中位数与高度偏差的关系。浅蓝带是探索性阈值，不影响控制。
- `figures/boundary_positions.csv` 按位置汇总，`figures/boundary_trials.csv` 逐次列出结果。`figures/coverage.json` 区分已运行次数和有效拉取次数。只有全部 196 次都有效时，`all_positions_measured` 才为 true。
- `measurements84.tar.gz` 保存补测计划、轨迹和汇总。原始视频另存，补测完成后再次校验时仍需保留视频。

PNG 和 PDF 需要 Matplotlib 和中文字体（例如 Ubuntu 的 `fonts-noto-cjk`）。CSV 与交互网页先生成。安装字体后用 `plot` 即可重绘，无需重新运行仿真。

如果保留了独立补测包，可以把其中的 `data` 目录作为第三个参数。脚本会额外读取可选的 `calibration196.csv` 和 `eval60.csv`，显示早期标定和独立评测的参考信息。这些记录不会填入本轮空位。

```bash
bash scripts/intrinsic_coupling/cbag2d_grid/run_grid.sh plot "$ROOT" /path/to/CBAG_grid84/data
```

## 统计口径

夹稳沿用原计划的严格判据，要求满足抓取条件、末段 0.3 秒保持双指接触、果实回拉至少 20 毫米且与枝上锚点分离超过 20 毫米。对完成回拉但未夹稳的试验，最终分离不超过 20 毫米计为留枝，已分离且相对初始高度下落超过 10 厘米计为掉果，其他情况单列。有效拉取比例排除保护中止和初始化无效。按实验协议计算的成功率只排除初始化无效，保护中止计为未完成。
