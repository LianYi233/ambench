# 柠檬采摘的机臂联合控制基线

本实验检验让 π0.5 同时给出无人机位姿、四个关节和夹爪目标时，抓取与交付表现如何变化。原来的 `ee-flight` 仍可独立运行。两组都使用腕部图像、任务指令和同一批 80 + 36 条示范。

| 接口 | 内容 |
| --- | --- |
| 25 维状态，按输入顺序 | 机体位置 3、机体四元数 4、机械臂关节角 4、夹爪开度 1、机体线速度 3、机体角速度 3、相对机体的末端位置 3 和四元数 4 |
| 12 维联合动作 | 机体目标位置 3、机体目标四元数 4、四个关节的目标角 4、夹爪指令 1 |
| 模型内部 | 保留 π0.5 的 32 维补齐宽度、50 步动作块和离散状态编码。训练用相对动作，执行时解码为绝对目标 |
| 控制与评测 | 20 Hz，每次执行 25 步，再次观测。直接控制管线接收 12 维目标，保留 PID 飞控，在线不再分配末端 IK |

位置相对环境原点，速度使用世界坐标轴，四元数按 wxyz 排列。每个动作块的位置和关节增量都相对当前观测，旋转用当前机体姿态的相对旋转表示，夹爪保留原指令。电量用于评测。此版本没有停止动作，也没有新增失败恢复示范。

## 从采集机启动

在 4090 上使用原采集环境，从仓库根目录运行。两端需在 `flight_state_baseline` 分支上，服务器仓库默认为 `~/ambench`，其提交须是本地提交或其祖先。需要可用的 SSH、两端的 rsync、服务器 tmux 和已有的 `ext/openpi/.venv`。沿用上次实验的 π0.5 预训练权重配置。请先确认物理 GPU 2、3 可用，脚本不会清理其他进程。

```bash
source ../IsaacLab/env_isaaclab/bin/activate
bash scripts/flight_aware/wholebody.sh launch USER@HOST /data/datasets/AMBench /data1/USER/chkpt/AMBench
```

把 USER、HOST 和路径换成自己的配置。服务器代码目录不同可在末尾加第五个参数，如 `/home/USER/ambench`。准备和传输期间保持本地终端在线，或在本地 tmux 运行。训练阶段无需开启推理隧道。

1. 启动器先检查服务器分支、提交、环境和同名训练目录。已有模型不会被覆盖。
2. 读取 `datasets/openpi/am_bench/lemon_flight116`，若目录缺失则调用原有联合导出脚本。保留两个原始采集目录及补采的 `feedback_steps.jsonl`。仅有 20 Hz 导出或视频无法重建这里需要的全部信息。
3. 先处理补采和原采各一条，再处理余下 114 条。原 80 条从机体和末端实测位姿解析反求关节角。补采 36 条按原始试次 ID 取实测关节角，并逐帧核对反解。按 120 Hz 顺序将原专家末端指令送进同一机型的 Pyroki IK，重建联合控制目标。每 6 帧取一次，逐项核对源帧、原动作与导出内容，保留腕部图像和夹爪指令。
4. 若检查通过，生成独立数据集 `am_bench/lemon_wholebody116`。原有 8 维数据、归一化和旧模型保持独立。逐回合报告在新数据集的 `joint_training_manifest.json` 的 `episode_mapping[].wholebody_ik` 中。
5. 用增量 Git bundle 快进服务器代码，用 rsync 传送数据，校验哈希后再发布到服务器数据目录。训练在服务器 tmux 会话 `wb116` 中启动。看到 `SUBMITTED=wb116` 表示已提交，仍需查看训练日志。
6. 训练前重新计算统计量，验证状态、归一化、动作解码及模型输入。使用两张 A100，全局批量 8，每卡 4，种子 0，全量微调 10,000 步。训练日志中的 `TRAIN_EXIT_CODE=0` 表示启动器正常退出，另需确认权重文件。

可先在本地单独运行 `bash scripts/flight_aware/wholebody.sh pilot`。看到 `PILOT_OK=2` 后运行 launch 会复用缓存。单独转换全部数据用 `prepare`。转换中断后可重试，缓存以原始数值、求解器及机型配置为依据。如果原始目录搬迁，可先用以下命令指定原始目录，再运行 launch。

```bash
python -u scripts/flight_aware/prepare_wholebody.py \
  --original-session /path/to/original-demo \
  --supplement-session /path/to/supplement-demo
```

## 服务器较忙时，等待任意两张空闲卡

适用于服务器已有 116 条已转换示范和匹配的归一化统计量，但上一次运行在保存权重前失败的情况。在服务器仓库根目录执行一次下面的命令。只选择获准使用的 GPU，若只允许使用 0、1 号卡，将最后一个参数改为 `0,1`。

```bash
bash scripts/flight_aware/wait_wholebody.sh /data/datasets/AMBench /data1/USER/chkpt/AMBench 0,1,2,3
tail -F "$(cat logs/flight_aware/latest_wb116_wait.txt)"
```

服务器无法拉取代码时，也可以从含有新脚本的采集机仓库提交。两端仍要有匹配的 WholeBody 训练代码。

```bash
ssh USER@HOST 'cd ~/ambench && bash -s -- /data/datasets/AMBench /data1/USER/chkpt/AMBench 0,1,2,3' < scripts/flight_aware/wait_wholebody.sh
```

看到 `SUBMITTED=wb116_wait` 后可断开 SSH。服务器在 tmux 中先用 CPU 复核数据和统计量，通过后每 5 秒检查一次。每张候选卡需至少有 70 GiB 空闲显存、利用率不高于 5%，且没有可见计算进程。连续两次即时查询选中同一对卡后按 UUID 绑定，日志的 `[START]` 行会给出物理编号。轮询无法独占设备，其他用户仍有可能同时启动任务。

这条命令会从预训练模型重新开始一次双卡训练，不修改已有模型。数据检查、训练或显存分配失败时停止并保留日志。若需取消等待，在 `[WAIT]` 阶段连接 `tmux attach -t wb116_wait` 并按 Ctrl+C。进入 `[START]` 后 Ctrl+C 会中断训练。

每次提交使用独立的检查点根目录。后续在服务器执行以下命令可读出本次的路径，将它传给下文的 serve 和 eval 命令。

```bash
LOG=$(cat logs/flight_aware/latest_wb116_wait.txt)
cat "$(dirname "$LOG")/checkpoint_root.txt"
```

## 在服务器查看训练进度

```bash
cd ~/ambench
tail -F "$(cat logs/flight_aware/latest_wb116.txt)"
```

如已手动同步代码与新数据，可在服务器直接运行下面的 train 命令。通过 launch 提交后无需再运行。训练会校验新数据集、求解器版本和父数据集指纹。失败时优先检查日志最早出现的异常。

```bash
source ext/openpi/.venv/bin/activate
bash scripts/flight_aware/wholebody.sh train /data/datasets/AMBench /data1/USER/chkpt/AMBench
```

新权重相对检查点根目录保存为 `pi05_am_bench_lemon_wholebody/wholebody116-2gpu-fullft-10000-seed0/10000/model.safetensors`。推理要保留同级 assets 和上级 input_manifest.json。

## 训练完成后评测

在服务器原 OpenPI 环境启动服务。先确认端口 8005 可用。

```bash
bash scripts/flight_aware/wholebody.sh serve /data1/USER/chkpt/AMBench
```

在 4090 的 Isaac Lab 环境，复用本地 18005 到服务器 8005 的隧道。若该隧道尚未建立，运行 `bash scripts/flight_aware/open_joint_tunnel.sh USER@HOST`。先跑 3 条，核对视频、动作方向、抓持与释放证据，随后独立跑 30 条。

```bash
bash scripts/flight_aware/wholebody.sh eval 3 /data1/USER/chkpt/AMBench
bash scripts/flight_aware/wholebody.sh eval 30 /data1/USER/chkpt/AMBench
```

评测沿用 v2。每次验证初始环境，先确认共同移动和盒外双指抓持，再确认目标果实入盒并与夹爪分离 0.30 秒，失败回合运行到 100 Wh 预算耗尽。预检能耗单独记录。控制指令直接指定基座与关节，因而没有单独的末端目标跟踪误差。遇到缺失值应保留为空。

## 离线比较两次 v2 评测

先将两个已完成的 v2 结果目录分别赋给 `EE_RESULT_DIR` 和 `WB_RESULT_DIR`，在仿真机仓库根目录执行。脚本只使用 Python 标准库，原始数据保持不变。可省略 `--csv` 只看终端输出。指定 CSV 时请使用新文件名。

```bash
python -u scripts/flight_aware/wb_diagnose.py \
  --old "$EE_RESULT_DIR" \
  --new "$WB_RESULT_DIR" \
  --csv results/wholebody_diagnosis.csv
```

先核对抓取证据和成功次数，再看各组失败回合的 ID。脚本沿用 `eval_summary.json` 的 v2 结论，用 `task_diagnostics.jsonl` 区分未检测到目标接触、只出现非同时接触、双指同时接触但未获得完整证据、已获得证据但未交付。接触按每指对目标果实的力严格大于该次评测的释放阈值计算。单帧双指接触不能证明稳定抓取。日志不全时保留已知结果并标明缺失。

- 功率来自 `energy_steps.csv` 的累计焦耳数与仿真秒数。首次接触前只统计接触前一步已有至少 0.5 秒记录的回合。前 10 秒可能已经抓住果实，10 秒后也可能仍在首次尝试。后段只统计失败回合。
- `tracking/tracking.jsonl` 记录机体和关节的目标变化、跟踪误差和旋翼推力。先计算每回合前 10 秒的 P95 或越界采样占比，再跨回合取中位数。任一旋翼低于标称下限或高于上限才算越界。采样会漏掉短时峰值。
- 若接触前功率已经偏高，可结合机体目标转角、姿态误差和推力越界检查接近过程。若主要在后段升高，优先按 ID 回看失手后的动作。统计相关性无法单独确定 PID、动作标签或训练步数的影响。
- `NA` 代表记录缺失、观察窗不足或未观测到事件。先核对 `task_log_complete` 再解读首次接触时间。相同 ID 不保证两次初始化完全一致。

## 实验解释

- 旧示范保存的是末端指令。新动作标签来自离线运动学重建。检查能筛出错位、明显运动学偏差和求解失败，无法保证物理仿真逐帧复现。
- 原专家求解时固定了机体目标姿态，姿态主动变化的示范有限。建议检查每条轨迹的目标姿态分布，再决定是否补采有转向或倾斜需求的示范。
- 21 → 8 与 25 → 12 同时改变了观测、动作表达和执行管线。对比可以评价两套控制方案，若要单独归因于动作空间，需额外做同为 25 维状态的 8 维末端动作对照。

## 检查重采样是否放大抖动

在生成 WholeBody 数据的 4090 工作站运行。无需启动模型、SSH 隧道或训练。不更改评测配置和 PID，不写入原始数据集。

```bash
cd ~/AMBench/ambench
source ../IsaacLab/env_isaaclab/bin/activate
bash scripts/flight_aware/wb_replay.sh
```

启动器先检查全部 116 条示范，再对 3 个布局逐一做 4 组物理回放。完成标志为 `OFFLINE_OK=116` 和 `REPLAY_SIM_OK=12`。查看终端中的两张表以及 `LOG` 指向的日志。每次运行都会在 `results/` 下创建新的目录。

### 第一步，离线比较指令

单独运行 `python -u scripts/flight_aware/wb_replay.py` 可跳过仿真。可追加 `--episodes 0 80` 快速检查来自两批采集的各一条示范。这里用训练集编号，与评测回合 ID 无对应关系。

- A0 取自 `datasets/openpi/am_bench/.lemon_wholebody116-ik/NNN.npz` 中的 120 Hz 指令，由原始末端动作通过顺序 IK 重建。缺少缓存时，仅有 20 Hz 数据或视频无法恢复 A0。
- 脚本逐条核对缓存报告及 20 Hz 训练标签。按导出时的整数除法保留完整周期，每六帧取一帧，末尾不足六帧的部分不纳入。
- A1 复现更新方式，基座位置、关节和夹爪做线性插值，姿态按最短弧球面插值。离线计算采用双精度，物理回放调用现有策略执行器。
- A2 保留 A1 的其余通道和所有目标节点，仅把基座位置改为分段三次 Hermite 插值（PCHIP）。这里可以读取相邻专家节点，包括下一动作块的首个目标。这是已知整条指令时的参照，不能直接当成在线策略成绩。

首个标签来自原始第 0 帧，按当前插值在第 6 个物理步到达，比原来第 1 步晚 5 步，约 41.7 ms。离线比较从到达首个标签起，忽略未知的初始过渡。基座同时间偏差保留该时差，对齐偏差去掉时差，末端偏差用目标位姿和关节角正运动学计算。Δv 是相邻两步速度向量之差的模，速度由目标位置差分得到。首步指每个新插值段的第一步。分别看首步、其余步和全程的均方根，避免将冲击从首步转移到段内误判为整体改善。输出为 `wb-replay-offline-*/episodes.csv` 和 `summary.json`，只描述指令。

### 第二步，接触前物理回放

已完成离线检查时，可单独运行下列命令。若原始补采目录搬迁，可追加 `--supplement-session` 和包含 `diversity_trials.jsonl` 的目录。

```bash
CUDA_VISIBLE_DEVICES=0 python -u scripts/flight_aware/wb_replay_sim.py --count 3 --headless --device cuda:0
```

按训练编号选补采中未施加扰动的 stable 示范。检查试次记录、原始场景与预检后的起始状态。每组重置到同一种子，执行已有的 0.5 秒初始环境检查，预检能耗不计入实验。固定回放前 3 秒，使用原 WholeBody PID，遇到目标接触、提前终止或初始化不匹配会停止。额外的 A0_delay 组沿用 A1 最初六步，再按 120 Hz 逐点执行原始指令，从而与 A1 保持相同的端点时序。

| 配对比较 | 要检查的因素 |
| --- | --- |
| A0 与 A0_delay | 起始过渡和 5 步时差 |
| A0_delay 与 A1 | 20 Hz 采样和当前插值的影响 |
| A1 与 A2 | 只改变基座位置插值的影响 |

`wb-replay-sim-*/summary.csv` 是逐布局逐组结果，`trace.csv` 包含每个物理步的指令、机臂状态、接触与功率，`initialization.jsonl` 记录每次初始化。功率按相邻步旋翼累计能耗差计算，属于仿真代理。物理回放的速度变化来自实测速度。比较各布局内的功率和速度变化，同时检查跟踪误差。此实验没有运行策略网络，不衡量采摘成功率或模型重新规划造成的冲击。

## B0～B3 固定模型输出，检查抖动来自哪里

这一步只需要已有的 WholeBody 10,000 步模型和仿真环境。沿用上次专家回放的布局种子 93000、93001、93002，观察每个回合接触前的 3 秒。三个布局用于诊断，不用来估计泛化成功率。无需重新训练、导出数据或加载专家动作。

| 组别 | 无人机目标位置 xyz | 机械臂四个关节目标角 |
| --- | --- | --- |
| B0 | 原线性插值 | 原线性插值 |
| B1 | PCHIP | 原线性插值 |
| B2 | 原线性插值 | PCHIP |
| B3 | PCHIP | PCHIP |

PCHIP 是一种分段三次插值，让相邻目标间的速度衔接更平滑。每组保留相同的 60 个目标、到达时刻、最初 6 个物理步、机体姿态、夹爪指令和 PID 参数。平滑时会读取下一动作块的节点。此处允许使用已记录的未来目标，不能将结果直接当作在线闭环成绩。

### A100 启动一次推理服务

在服务器的 tmux 终端运行。将示例中的 USER 和路径换成实际值。已有同一模型的服务可复用。独立重采时建议用刚启动且无其他请求的服务，随机种子 2000 在服务启动时设置，每次推理会继续消耗随机数。

```bash
cd ~/ambench
source ext/openpi/.venv/bin/activate
bash scripts/flight_aware/wholebody.sh serve /data1/USER/chkpt/AMBench/gpu23
```

沿用物理 GPU 2，监听 127.0.0.1 的 8005 端口。可在服务器另一终端运行 `curl --noproxy '*' -fsS http://127.0.0.1:8005/healthz`，等待返回 `OK`。服务器使用原有 WholeBody 推理入口，新的对照逻辑都在仿真端。

### 4090 采集一次并自动回放

在 4090 上更新到 `flight_state_baseline` 分支，进入仓库根目录。第一个参数路径指向 A100 的检查点根目录，使用服务器实际绝对路径。第二个参数是 SSH 目标，可用 SSH 别名代替。

```bash
source ../IsaacLab/env_isaaclab/bin/activate
bash scripts/flight_aware/wholebody.sh compare-b /data1/USER/chkpt/AMBench/gpu23 USER@HOST
```

本地使用物理 GPU 0。启动器优先复用 18005 的健康隧道，端口空闲时自动连接到服务器的 8005。端口占用且健康检查不通过时会停止，不会终止已有进程。已有隧道时可以省略 SSH 目标。仿真端会核对检查点、数据集、25 维状态、12 维动作和推理种子。

1. 每次采集或回放前执行原有 0.5 秒静置检查，预检能耗单独记录。核对布局和预检后的起始状态。若起点不匹配、提前终止或检测到超过 0.05 N 的夹指接触，停止本次比较并保留日志。
2. 每个布局先实际运行一次原策略，在 0、1.25、2.50 秒推理，分别执行 25、25、10 个 20 Hz 目标。保存服务返回的全部 50 步预测以及原执行器展开的 360 条 120 Hz 指令。三个场景共 9 次推理，完成标记为 `CAPTURE_OK=3 MODEL_CALLS=9`。
3. 每个布局独立重置四次，冻结同一批指令，依次执行 B0～B3。回放不再请求模型。程序核对每条回放的步数、时序、目标、插值通道和汇总值，输出 `WB_B_OK=12` 后打包。查看终端末尾的 `ARCHIVE` 和 `RESULT_DIR`。

### 结果和复现

- `run.log` 记录过程和对照表。`[B0 vs capture]` 给出同一串原指令第二次执行时，机体和末端位置的最大偏差。先检查这个偏差相对组间差异是否可以忽略。
- `trace.csv` 记录 12 × 360 个物理步。`summary.csv` 给出每个布局的平均旋翼功率、机体与末端速度变化、关节角速度变化和基座跟踪误差。速度变化为相邻物理步速度向量之差的模。旋翼功率来自仿真能耗代理，未做实机标定。
- `phases.csv` 将每个目标的首步拆分成起始块的前两个目标（start）、后两次重新规划各自的前两个目标（replan）、其余目标（interior）。每段第 2～6 步归入 rest。各类步数依次为 2、4、54、300。检查首步改善时，也要看段内和全程均值，避免把冲击转移当成能耗下降。
- `medians.json` 的 `paired_vs_B0` 先按同一场景相减，再报告差值中位数和降低的场景数。先比较 B1、B2 各自相对 B0 的变化，再看 B3 相对单独平滑的收益。平均功率、末端速度变化和基座跟踪误差需一起检查。
- `capture.json`、三个 `frozen-*.npz` 保存服务信息、重置参照、预测、指令和校验值。`initialization.jsonl` 和 `initialization/` 保存预检结果。成功运行的全部文件打包为 `wb_b_results.tar.gz`。

在 4090 上把下面的路径设为第一次打印的结果目录。第一条 Python 命令仅重算统计。最后一条命令可选，使用原始预测重新运行 12 次物理回放，写入新目录。若首次运行已打印采集完成标记，即使后续回放中断，也可以用原目录重新回放。两项操作都无需推理服务或隧道。

```bash
RUN=/path/to/results/wb-b-run-XXXXXXXX
python scripts/flight_aware/wb_b_metrics.py "$RUN"
bash scripts/flight_aware/wholebody.sh replay-b "$RUN"
```

## C0～C3 在线闭环，检验新旧动作如何衔接

### 本轮问题

B 组能看到整段模型输出，包括尚未发生的下一轮推理。C 组只使用当前及历史预测，检验降低接近阶段的运动冲击时，能否同时保持接近速度和跟踪精度。沿用 WholeBody 10,000 步模型、原 PID 和布局 93000、93001、93002。无需重新训练、重采专家数据或读取 B 组文件。

| 组别 | 如何生成机体 xyz 位置目标 | 主要比较 |
| --- | --- | --- |
| C0 | 按原执行器在目标间做线性插值 | 本轮基线 |
| C1 | 用当前 50 个预测和上一轮最后两个已执行目标做分段三次插值（PCHIP） | 与 C0 比较在线平滑的影响 |
| C2 | 在 C1 基础上，将动作块交界两侧的位置曲线斜率设为零 | 与 C1 比较减速是否带来停顿 |
| C3 | 将旧计划第 26～28 个位置目标与新计划第 1～3 个逐一融合，再按 C1 插值 | 与 C1 比较预测衔接的影响 |

C3 的旧预测权重依次为 75%、50%、25%，新预测取互补权重。第 4 个目标起完全使用新预测。权重是预先设定的实验参数。C3 会改变交界后的前三个位置目标，其他三组保留各自模型的原始目标。C2 约束的是指令曲线的瞬时斜率，实际是否停顿由仿真测量。

每个新回合清空历史，首次从静置到首目标的 6 个控制步沿用线性过渡。各组均保留其当前模型输出的姿态、关节和夹爪通道。每组根据本组执行后的实测状态和腕部画面独立推理，因此反馈之后的各通道预测都可能不同。

### 两端启动

两台机器先进入各自的仓库根目录，切换到 `flight_state_baseline` 并拉取本轮代码。将示例中的 USER、HOST 和路径换成自己的配置。两端传入同一个 A100 检查点根目录。

**A100** 在独立 tmux 终端运行。默认使用物理 GPU 2，若改用 GPU 3，在命令最后追加空格和 `3`。旧服务仍在运行时需确认显存足够或使用另一张空闲卡。

```bash
source ext/openpi/.venv/bin/activate
bash scripts/flight_aware/wholebody.sh serve-c /data1/USER/chkpt/AMBench/gpu23
```

C 组专用服务监听 127.0.0.1 的 8006 端口。保持此服务运行至 12 次仿真全部结束。可在另一个服务器终端检查 `curl --noproxy '*' -fsS http://127.0.0.1:8006/healthz` 是否返回 OK。

**4090** 用上次运行 B 组的 Isaac Lab 环境执行一次。

```bash
source ../IsaacLab/env_isaaclab/bin/activate
bash scripts/flight_aware/wholebody.sh compare-c /data1/USER/chkpt/AMBench/gpu23 USER@HOST
```

启动器优先复用健康的 18006 隧道，必要时自动创建到 8006 的转发。不会改动旧的 18005 隧道。客户端要求专用服务返回正确的检查点、数据集、接口和噪声协议。若 18006 已经监听但健康检查失败，先检查服务器 8006 服务，再检查现有隧道。

### 如何保证配对

- 每组先执行原来的 0.5 秒静置检查，匹配同一布局及起始状态。初检能耗不计入。异常接触、无效姿态或提前结束时停止，保留日志。
- 在 0、1.25、2.50 仿真秒，使用本组实时观测分别推理，执行 25、25、10 个 20 Hz 目标，共 360 个 120 Hz 物理步。这里的在线指每次根据最新观测生成动作，仿真等待模型返回，不测真实设备的推理时延影响。
- 为避免推理请求顺序改变随机条件，按服务种子 2000、场景种子和轮次生成 50 × 32 的初始采样噪声。同一场景同一轮四组共用这份噪声。服务通过 OpenPI 的 `infer(..., noise=...)` 传入并回传校验值。状态仍为 25 维，物理动作仍为 12 维。C0 使用新抽取的配对噪声，不要求复现上轮 B0。
- 每组单独记录模型返回的绝对目标、线性展开和实际执行指令。程序按请求检查噪声、时序和每一步指令，输出初始图像是否相同及第一批位置目标差异，便于判断渲染或推理引入的差异。

### 看哪些结果

正常情况下终端显示 `PAIRED_REQUESTS_OK=36`、`WB_C_OK=12` 和 `ARCHIVE`。结果包为 `wb_c_results.tar.gz`。每次运行新建结果目录，不覆盖旧数据。

| 文件 | 用途 |
| --- | --- |
| run.log、manifest.json、initialization.jsonl、initialization/ | 版本、协议、布局与起始状态检查 |
| requests.jsonl、predictions.npz | 第 i 行与数组第 i 项对应，索引从 0 开始。包含观测状态、图像摘要、旧新计划差距、位置修正量、原始预测、线性指令和配对噪声 |
| trace.csv、summary.csv | 4,320 步实测遥测与 12 次闭环摘要 |
| windows.csv、medians.json | 分段能耗、低速时长、轨迹进度及同场景相对 C0 的差值 |

先看第 145～162、295～312 步两个完整切换窗口，再看全程旋翼能耗、末端速度变化和基座跟踪误差。结合 3 秒结束时的末端到柠檬距离、末端路程和切换期间机体低于 50 mm/s 的累计时间，检查是否因减速或少走而节能。低速阈值仅供诊断。能耗是未标定的仿真代理。本轮不统计采摘成功率，候选方案需另做完整 v2 评测。

只重算统计时运行 `python scripts/flight_aware/wb_c_metrics.py 结果目录`。它读取已完成的 trace.csv 和 summary.csv，无需 A100。

## D0～D2 全流程配对采摘

D 组把 C 组的位置控制接入原有的 v2 能量评测。A100 沿用同一份 10,000 步 WholeBody 权重、8006 端口和配对采样服务。4090 依次启动三次独立的 Isaac Sim 进程，每次只跑一组、一个环境。使用原 20 Hz 模型目标、每轮执行 25 个目标、120 Hz 仿真和原 PID。

| 组别 | 对应的接触前方案 | 作用 |
| --- | --- | --- |
| D0 | C0 | 线性插值，重新测量配对基准 |
| D1 | C1 | 对机体位置进行分段三次插值（PCHIP） |
| D2 | C3 | 新计划的头三个机体位置目标依次保留旧计划 75%、50%、25% 的权重，再按 D1 插值 |

模型仍根据每组的实际反馈重新规划。每个回合清空历史，同一场景同一轮请求使用相同的采样噪声。D2 在接触后也继续融合，允许检验对精细操作的影响。报表核对场景布局、起始状态、推理采样和控制参数，并单列首帧图像哈希的差异。三个组在同一场景的回合时长和请求数可以不同。

### 第一步，在 A100 上检查服务

如果 C 组的专用服务仍在运行且检查点正确，直接复用。先执行健康检查。

```bash
curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:8006/healthz
```

如未启动，进入 A100 仓库根目录，在 tmux 中执行以下命令。将 CHECKPOINT_ROOT 替换为原检查点的根目录，即包含 pi05_am_bench_lemon_wholebody 的目录。

```bash
source ext/openpi/.venv/bin/activate
bash scripts/flight_aware/wholebody.sh serve-c CHECKPOINT_ROOT 2
```

### 第二步，在 4090 上先测 5 个场景

在 4090 仓库根目录运行。传入与 A100 相同的检查点根目录及 SSH 目标。启动器复用健康的本地 18006 隧道，端口空闲时可按指定主机自动转发。已有隧道异常时先排查服务器和端口，不会自动关闭其他连接。

```bash
source ../IsaacLab/env_isaaclab/bin/activate
bash scripts/flight_aware/wholebody.sh compare-d 5 CHECKPOINT_ROOT USER@HOST
```

小试种子为 2100～2104，每组 5 回合。每次先做 0.5 秒静置检查，预检能耗另计。通过共同移动及盒外双指抓持验证后，黄色柠檬在盒内且与夹爪分离满 0.30 秒才算成功。电量预算为 100 Wh，耗尽判失败。同一步成功和耗尽时按耗尽计。协议不因意外落果而提前结束。

- 以 `WB_D_OK=15` 和最后的 `ARCHIVE=...` 为完整性标记。零成功同样能完成评测，每成功一次的能耗成本在这种情况下显示 NA。
- `results/latest_wb_d5.txt` 指向本次总目录。各组的 `videos/` 包含腕部和第三人称视频，同一回合编号对应同一个场景种子。逐步的电量、接触、跟踪和预检记录保存在各组目录。
- 总目录中的 `wb_d_results.tar.gz` 只含配对报表、单组汇总和预检摘要，便于上传。视频和逐步日志留在本地。解包后也能用 `python scripts/flight_aware/wb_d_report.py 解包目录` 重新核对。
- `comparison.csv` 记录各回合的首次接触、首次抓持证据、能耗、全程及前 3 秒运动指标。只在各自事件发生时报告累计能耗。首次接触距离取末端与柠檬两个坐标原点的距离，不等于指尖间隙。速度突变使用 120 Hz 相邻物理步的向量差，剔除自动重置后的终止观测。不同长度回合的全程 P95 受失败后运动时长影响，应结合前 3 秒指标。
- `comparison.json` 汇总相对于 D0 新增和失去成功的场景。能耗积分是仿真代理，推理时等待的实际时间不计入电量。成功耗时只统计成功回合，每次成功的总能耗成本包含失败回合。

### 第三步，复核视频后再决定是否正式评测

对照同一布局的三个视频，先确认抓持与入盒判据，再检查 D2 临近接触时是否延迟纠偏。保留小试结果，仅用于排查和调整。确定参数后另行执行 `bash scripts/flight_aware/wholebody.sh compare-d 30 CHECKPOINT_ROOT USER@HOST`，固定种子 2200～2229，每组 30 回合，共 90 回合。两批种子互不重叠，训练布局是否重叠仍需结合原始采集记录核验。历史 2/30 的 WholeBody 结果不能替代 D0 的配对基准。
