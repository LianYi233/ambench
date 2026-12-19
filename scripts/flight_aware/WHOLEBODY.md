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
