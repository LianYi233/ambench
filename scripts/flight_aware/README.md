# 飞行状态条件化的 π0.5 baseline

**W0～W4 对照实验**见 [EE-Flight 的 IK 运动分配评测](IK_WEIGHTS.md)。复用 116 条示范训练出的 8 维末端动作策略，比较固定、按计划阶段变化和按实测状态变化的 IK 权重。新版用 `controlled` 评测受控投放，支持逐回合续跑和 v2 历史轨迹复核。

**机臂联合控制实验**请使用 [25 维状态与 12 维动作的训练和评测](WHOLEBODY.md)。下文保留原 8 维末端控制基线的使用方式。

这一版把无人机的**位置、姿态、线速度、角速度**提供给原有采摘策略，用来检验：在相同图像、示范和控制器下，知道机体正在如何运动，是否能让末端动作更稳、更省能。

电量仿真通过采集和评测命令的 `--battery` 开启。电量用于记录和比较能耗，本轮不会自动加入策略输入。能源模型的参数、记录粒度和适用范围见下方的电量说明。

**已完成 80＋36 条采集：** 使用 [联合数据准备、四卡 A100 训练与原 SSH 隧道](JOINT_TRAINING.md)。新入口只合并已通过检查的成功示范，保留来源及布局映射，默认四卡全局 batch 8，并提供同一 116 条上的 8/21 维匹配对照。

**GPU 0、1 忙时：** 使用 `train_joint_2gpu.sh`，固定物理 GPU 2、3、两个训练进程，全局 batch 8 对应每卡 4。已通过上一轮归一化时加 `--reuse-norm`，仍会检查统计与数据是否匹配。总日志和各 rank 日志自动落盘；具体命令见 [联合训练说明](JOINT_TRAINING.md)。

**训练前先评价这80条是否过于相似：** 在采集所在仓库运行 `python scripts/flight_aware/audit_demo_similarity.py --latest`。它分别检查时序、绝对轨迹、轨迹形状、动态状态及完整近似副本，给出三档容差下的近邻占比和代表组数，并运行按完整示范隔离的轻量预测诊断。无需GPU，不启动π0.5训练，不删除数据。完整方法、解释边界及输出见 [示范相似性评测](SIMILARITY_AUDIT.md)。

**补充不同飞行状态下的示范：** 在 4090 的原采集环境运行 `bash scripts/flight_aware/collect_diverse.sh`。入口先做 8 次配对试采，核验通过后自动进行 40 次正式补采，只使用 GPU 0。新专家根据实际飞行状态、末端误差和双指接触推进阶段；各条件只尝试一次，失败保留诊断，不替换为成功样本。已有 80 条数据单独保留。运行方法、检查标准与适用范围见 [多样化补采说明](DIVERSITY_COLLECTION.md)。

## 1. 原来到底是几维，现在增加了什么

当前仓库中的 EE baseline 是 **8 维**，由末端位置 3 维、末端四元数 4 维、夹爪宽度 1 维组成。它不是 7 个或 8 个机械臂关节角。在 `ee_local_relative` 表示下，模型输入前的末端位置和姿态会变成当前末端坐标系中的零位置和单位四元数；新代码保留这个已有处理。

| 输入版本 | 原有输入 | 追加输入 | 归一化前维数 | 命令参数 |
| --- | --- | --- | --- | --- |
| 匹配的原始对照 | 原 EE 状态 | 无 | 8 | `--variant ee` |
| 本次主要 baseline | 原 EE 状态 | UAV 状态 13 维 | 21 | `--variant ee-flight` |
| 已有接触力对照 | 原 EE 状态 + 左右指接触力 | 无 | 10 | `--variant force` |
| 可选扩展 | 原 EE 状态 + 左右指接触力 | UAV 状态 13 维 | 23 | `--variant force-flight` |

新增的 13 维按以下顺序拼接。采集、导出、训练、推理使用同一份 `ambench.flight_state` 定义。

| 字段 | 维数 | 单位及坐标约定 |
| --- | --- | --- |
| `base_pos` | 3 | m；世界坐标轴，位置减去并行环境的原点 |
| `base_quat` | 4 | 世界姿态；四元数顺序 `w, x, y, z` |
| `base_lin_vel` | 3 | m/s；世界坐标轴 |
| `base_ang_vel` | 3 | rad/s；世界坐标轴 |

导出保留测量值，模型输入端统一将机体四元数归一化并固定正负号。机体状态不旋转到末端坐标系。缺失、NaN、无穷值、维数不符和零四元数都会报错；缺失速度不会被默认为零。

π0.5 在这个配置中会先归一化状态，再将状态编码为离散 token，与图像和任务文字一起条件化动作预测。因此，这是完整修改训练和推理的状态输入链路，不是只改一个维度声明。内部仍按原模型填充至 32 维，输出仍是原有的 **8 维末端位姿及夹爪动作**，预测长度仍为 50。

这一步能检验“飞行状态是否有助于末端策略”。无人机与机械臂如何分配运动仍由现有底层控制器处理；它还不是让 π0.5 独立输出机体动作和关节动作的全身策略。只增加输入也不会自动使行为克隆优化能耗，需要用实测结果检验。

## 2. 是否要重新采集 80 条

先检查原始数据，不要只检查过去导出的训练数据。旧导出程序可能丢掉原始记录里已有的 UAV 字段。

在装有项目依赖的环境中，从仓库根目录运行：

```bash
python scripts/data/audit_flight_state.py \
  --dataset_roots /path/to/original/session \
  --output /path/to/reports/flight_state_audit.json
```

这个检查读取所有数值帧，检查字段声明、维数、时间序列、非有限值和四元数。要做 23 维版本，再加 `--require_contacts`。

- 如果原始 80 条数据的每帧都有真实、同步的四项 UAV 状态，直接重新导出并重新训练，**不必因为输入从 8 变成 21 维重新采集**。
- 如果旧的训练导出缺这些字段，但原始记录有，重新导出即可。
- 如果原始记录也没有速度，或只保留了末端状态，不能把补零当作真实飞行状态。需要找到同步遥测，或者用更新后的记录程序补采。仅靠重放控制指令通常不能保证恢复原轨迹中的每一帧观测。
- 如果状态都有，但飞行几乎没有变化，数据格式可以使用；它可能不足以学到有意义的机臂配合。是否补采应由状态覆盖和评测误差决定，而不是机械地再录相同的 80 条。

新采集请在原采集命令上添加 `--battery`，同时保留原来的任务、控制器、相机、成功筛选和示范协议。新记录程序会保留真实 UAV 状态。单独增加能耗评估不要求重新采集行为克隆示范；旧记录能否补算某个能源模型，取决于是否保存了该模型所需的物理量。

按之前 `--state_keys ee_pos ee_quat gripper_width` 的采集方式，旧记录器没有另外保存 UAV 的四项状态。若原始文件检查也确认这一点，这一轮需要补采带遥测的示范。没有“增加 13 维就必须 80 条”的统计规则；继续使用 80 条，是为了先保持与原实验相同的数据预算。

## 3. 更新代码与导出

在现有仓库切到这次的独立分支，保留旧实验分支：

```bash
git fetch origin flight_state_baseline
git switch flight_state_baseline
```

如果本地尚不存在此分支，可用 `git switch --track origin/flight_state_baseline`。已有未提交改动时，先检查工作区，不要覆盖改动。此实现不修改 `ext/openpi` 源码，依赖仓库原来固定的 OpenPI 版本。

### 在 4090 上重新采集

激活已有 `env_isaaclab` / AM-Bench 环境后，在仓库根目录直接运行：

```bash
bash scripts/flight_aware/collect_80.sh
```

这个入口固定使用 GPU 0、单环境、80 条成功示范、compliant 接触、双指接触记录、飞行状态、电量与腕部视频。输入协议保持原来的 8 维 EE 状态和动作；飞行状态另外保存。日志保存在当前仓库的 `logs/lemon-flight80-XXXXXXXX.log`，数据保存在当前仓库的 `datasets/raw/lemon_flight80/` 下，每次运行创建新的会话目录。

采集完成后，脚本自动读取**本次日志中打印的真实 `SESSION_ROOT`**，检查完整数值帧、成功示范恰好为 80 条、能耗日志与示范一一对应、80 个预览视频文件存在且非空，并调用接触力检查器。提前中断即使返回退出码 0，也不会被误报成采满 80 条。视频检查验证文件存在，不代替观看或解码检查。失败尝试的耗能仍保留在日志中，示范数据沿用只保存成功回合的规则。

不需要再把 `/path/to/original/session` 复制到命令中：该路径只代表手动填写位置。后续导出使用本次打印的真实 `SESSION_ROOT`。新数据可以同时训练 8/21 维对照，以及 10/23 维接触力对照。

下面保留展开的采集命令，方便调整参数。它沿用最近的 compliant 接触模型；如果历史实验使用其他接触参数，应改成历史值，并在新旧输入两个对照中保持相同。若先做短验证，可把 `--num_demos` 改成 `1`。

```bash
export CUDA_VISIBLE_DEVICES=0
export AMBENCH_GRIPPER_CONTACTS=1
export AMBENCH_LEMON_CONTACT_MODEL=compliant
export AMBENCH_LEMON_CONTACT_STIFFNESS=2000
export AMBENCH_LEMON_CONTACT_DAMPING=10

python scripts/data/record_demos_scripted.py \
  --task LemonHarvesting-Am-FAHexa-Abs-PID-Direct-v0 \
  --num_envs 1 \
  --num_demos 80 \
  --env_length_s 30 \
  --step_hz 120 \
  --state_keys ee_pos ee_quat gripper_width \
  --camera_names ee_camera \
  --task_prompt "pick the yellow lemon and place it in the bin" \
  --dataset_root "$HOME/AMBench/datasets/raw/lemon_flight80" \
  --battery \
  --video \
  --headless \
  --device cuda:0
```

`observation.state` 仍为 8 维；无人机状态额外存入四个 `observation.base_*` 列，所以同一批数据能用于全部输入消融。录制结束打印的 `SESSION_ROOT` 是下面审计、导出命令的输入路径。能耗日志同时保存失败尝试，示范数据仍沿用默认仅保留成功回合的规则。

### 导出同一批新数据

在采集/转换环境运行导出；输出目录应与原始数据目录分开：

```bash
python scripts/data/export_lerobot_to_openpi.py \
  --dataset_roots /path/to/original/session \
  --repo_id am_bench/lemon_flight80 \
  --output_root /path/to/exported-datasets/am_bench/lemon_flight80 \
  --target_hz 20 \
  --omit_base_image \
  --include_flight_state
```

同一份输出同时可供 `ee` 和 `ee-flight` 训练；8 维对照会忽略 UAV 字段。接触力版本还要求源数据具有左右指接触力。导出会保留原来的提示词和 8 维动作标签；若以前使用了任务提示词映射，请使用相同的映射参数。

采集环境与训练环境的 LeRobot 版本不同。导出仍使用仓库现有的 OpenPI v2.1 格式；把完整导出目录复制到训练机器后，再运行下面的命令。

## 4. 训练前检查与重新训练

以下命令在安装了 `ext/openpi` 及其依赖的学习环境中运行，工作目录为仓库根目录。`--data-root` 指向 `am_bench/...` 的父目录。它会在导入 LeRobot 之前设置 `HF_LEROBOT_HOME`。

先计算 **21 维新统计量**。旧的 8 维统计量不能继续使用。

```bash
python scripts/flight_aware/run.py norm \
  --variant ee-flight \
  --data-root /path/to/exported-datasets

python scripts/flight_aware/run.py check \
  --variant ee-flight \
  --data-root /path/to/exported-datasets
```

`norm` 读取全部帧，包括不足一个 batch 的最后几帧。恒定的悬停速度等通道允许零方差。`check` 在真实帧上检查原 8 维状态前缀、动作标签、训练/推理状态一致性、内部填充、token 长度；在数据存在变化的情况下，进一步检查单独改变新增状态是否改变状态 token。它不会将 token 变化解释为成功率提升。

再从相同的 π0.5 原始预训练权重开始微调：

```bash
python scripts/flight_aware/run.py train \
  --variant ee-flight \
  --data-root /path/to/exported-datasets \
  --weights /path/to/pi05_base_pytorch \
  --exp-name ee-flight-fullft-10000-seed0 \
  --steps 10000 \
  --batch-size 8 \
  --seed 0
```

权重目录应包含 `model.safetensors`。资产和训练输出路径沿用父配置；可以用 `--assets-base-dir` 和 `--checkpoint-base-dir` 显式指定，并在后续命令中保持一致。程序拒绝覆盖已有训练运行。恢复训练时使用相同参数并加 `--resume`。

优先继承训练机已有的 `pi05_am_bench_lemon_compliant` 配置。如果干净的公开仓库中没有这个本地配置，则使用公开的 `pi05_am_bench_multitask_openpi_original_20hz_h50_ee_local_relative` 模板。使用的父配置、数据、输入模式、训练步数、种子、优化器和学习率写入 `input_manifest.json`。想固定父配置时，显式传 `--base-config`，并在 `norm`、`check`、`train`、`serve` 使用同一个值。

**匹配对照必须重新训练。** 将以上三条命令的 `--variant ee-flight` 换成 `--variant ee`，训练的 `--exp-name` 换成 `ee-fullft-10000-seed0`，保持相同原始预训练权重、父配置、数据、训练步数、batch 和种子。每个版本有自己的归一化目录和 checkpoint 目录。比较接触力版本时，则对比 `force` 和 `force-flight`，不要把同时增加飞行状态和接触力的效果都归因于飞行状态。

如果公开模板代替了历史训练机的配置，新的匹配对照仍有意义，但不能据此宣称严格复现了历史 50% 的结果。

## 5. 推理与能耗评测

学习机器启动新模型：

```bash
python scripts/flight_aware/run.py serve \
  --variant ee-flight \
  --checkpoint /path/to/checkpoints/pi05_am_bench_lemon_ee_flight/ee-flight-fullft-10000-seed0/10000 \
  --port 8003 \
  --device cuda:0 \
  --serve-seed 2000
```

服务器读取 checkpoint 自带的归一化统计，并公开状态维度、输入字段顺序和坐标系。客户端在发送动作前检查这些信息。若学习机器和仿真机器不同，沿用现有 SSH 转发方式将服务器 `8003` 转发至仿真机器 `18003`。

在 Isaac Lab 环境中，沿用原实验环境设置，添加 `--flight-aware --battery`。下面是 8 维 EE 动作环境的示例；任务、随机化及其他环境变量应与待比较实验保持一致：

```bash
python -m ambench_learn.policies.pi.eval \
  --task LemonHarvesting-Am-FAHexa-Abs-PID-Direct-v0 \
  --prompt "pick the yellow lemon and place it in the bin" \
  --ee-only \
  --flight-aware \
  --battery \
  --host localhost \
  --port 18003 \
  --num-rollouts 30 \
  --episode-length-s 30 \
  --seed 2000 \
  --policy-target-hz 20 \
  --n-action-steps 25 \
  --headless \
  --device cuda:0 \
  --enable_cameras \
  --output-dir /path/to/results/ee-flight-seed2000
```

`force-flight` 的服务端使用 `--variant force-flight`；客户端同时加 `--force-aware --flight-aware`，并保持 `AMBENCH_GRIPPER_CONTACTS=1`。8 维匹配对照连接 `ee` 服务端，不加这两个输入标志，但仍开启 `--battery`。

本次的首要实验是同一组场景、初始状态和扰动种子下的 8 维与 21 维对照。除成功率外，应一起报告完成时间、每回合累计能耗和剩余电量；同时分开统计成功/失败回合，避免把提前失败造成的短时低能耗解释为方法更省电。电量参数和终止条件必须相同。

**评测必须使用 FA-Hexa 等真实多旋翼机臂配置。** 名称中只有 `EE` 的任务是单独末端平台，不能用来检验无人机能耗或机臂协同；开启电量时程序会拒绝缺少旋翼参数的机器人。训练和评测还应继承同一套 compliant 接触设置，而不能只靠训练配置名称推断仿真环境设置。

## 6. 电量如何模拟和记录

电量按每个物理步的仿真时长积分。逐旋翼推力取自控制分配、可选饱和和旋翼动态处理之后的命令。采用近悬停的诱导功率近似：

\[
P_{\mathrm{rotor}}=\sum_i\frac{|T_i|^{3/2}}{\eta_r\sqrt{2\rho\pi R^2}},\quad
P_{\mathrm{arm}}=\frac{\sum_j\max(\tau_j\dot q_j,0)}{\eta_a},\quad
E_{k+1}=E_k+(P_{\mathrm{rotor}}+P_{\mathrm{arm}}+P_{\mathrm{idle}})\Delta t.
\]

旋翼关系来自 [Hoffmann 等的动力学研究](https://ai.stanford.edu/~gabeh/papers/Quadrotor_Dynamics_GNC07.pdf)，第 7–8 页式 (4)–(6)。机械臂项包含夹爪，是正机械功代理；Isaac Lab 的隐式执行器力矩本身也是近似值，不能当作实测电功率。

默认仿真假设为容量 `100 Wh`、初始电量 `100%`、旋翼有效效率 `0.70`、机械臂效率 `0.70`、恒定电子设备功率 `10 W`。旋翼半径读取机器人配置，当前 FA-Hexa 为 `0.152 m`。这些参数随日志一起保存，可用 `--battery-capacity-wh`、`--battery-initial-soc`、`--battery-rotor-radius-m`、`--battery-rotor-efficiency`、`--battery-arm-efficiency`、`--battery-idle-power-w` 修改。缺少可靠关节功率时可明确使用 `--battery-no-arm-work`。

例如，先设置 `--battery-capacity-wh 100 --battery-initial-soc 1.0`。每回合从这块相同的初始电池开始，回合内所有靠近、悬停、夹取、搬运操作连续扣能。不同方法必须使用同样参数。默认物理步长为 `1/120 s`，有控制降采样时仍逐物理步积分。

| 文件 | 保存内容 |
| --- | --- |
| `energy_steps.csv` | 每回合初始状态，以及每个环境控制步结束后的累计 J、Wh、剩余 Wh、电量比例、仿真时长和功率分项 |
| `energy_trials.jsonl` | 每次完整或中断尝试的最终电量、耗能、成功与否、终止原因；录制时还记录对应的已保存示范索引 |
| `energy_summary.json` | 成功率、成功/失败回合分别的平均能耗、总耗能、包含失败代价的每成功一次总耗能 |
| `energy_model.json` | 实际使用的能量模型、容量、效率、半径和积分规则 |

评测中，每回合的电量结果也写入原评测结果的 `battery` 字段。采集日志位于 `SESSION_ROOT`，评测日志位于 `--output-dir`。`soc` 为 0–1，`soc_percent` 为百分数，`energy_used_j` 是累计能量；`power_w` 为最近物理步的功率，`peak_sampled_power_w` 为控制步边界采样的最大值，不保证捕获步内峰值。计算一段操作的能耗时取该段结束与开始的累计能量差。

终止步使用仿真自动重置之前的快照，因此不会把新回合的满电误写成上一回合剩余电量。多环境独立计量，已经结束的评测回合不会继续累加其他环境等待期间的耗能。所有尝试都保留；中断回合与完整失败回合分别统计。

本版本是**用于配对实验的能耗近似模型**。它尚未校准真实电池，不包含电压下降、高速前飞气动功率和静止关节保持电流等细节。电量耗尽只标记 `depleted`，不改变推力或结束任务；空电后继续累计的是能量需求。需要研究电量约束下的自主决策时，应再明确引入预算终止或返航策略。模拟时间不包含模型服务器推理等待，不能由这里的 J 数直接推导真实飞行续航。

报告节能效果时，优先同时给出成功率、成功回合能耗以及 `total_energy_per_success_j`。最后一项定义为所有完整尝试的总耗能除以成功次数，包含失败代价；若没有成功，输出 `null`，不会伪装成 0。

## 7. 验证示范里是移机、移臂，还是同时运动

这批视频来自脚本专家：专家给定末端航点，`ManipulatorIKPipeline` 通过浮动基座 IK 联合求解机体位置与机械臂关节目标，机体 PID 和关节伺服在同一个控制周期执行。没有“飞机到位才允许机械臂动”的开关。专家中 `fly_to_lemon` 的变量名表示末端航点，不能据此判定这个阶段只移动无人机。

联合求解不保证每段实测轨迹都同时移动；也不能把脚本专家的视频当成新 π0.5 模型已经学会协同的结果。应从实际记录中验证。

在数据所在的 4090 仓库运行以下 CPU 分析命令。无需再次采集 80 条，也不加载 Isaac 或模型权重：

```bash
python scripts/flight_aware/analyze_coordination.py --latest
```

`--latest` 自动选择本仓库 `datasets/raw/lemon_flight80/` 下最近完成的 80 条数据，打印选中的真实路径。分析程序只读取数值 Parquet 列，不解码视频或训练图像。需要 NumPy、PyArrow 和 Matplotlib；原采集环境已有前两者。如果数据已移动，可以通过 `--dataset-root` 指定实际会话或 `lerobot` 目录。

正确的机械臂净运动指标是**末端相对于机体的位姿变化**：

\[
p_{BE}=R_{WB}^{\mathsf T}(p_{WE}-p_{WB}),\qquad
R_{BE}=R_{WB}^{\mathsf T}R_{WE}.
\]

世界坐标下末端移动，可能完全来自整机平移或转动。上式同时消除机体平移和转动，避免把机体带着夹爪移动误判为机械臂伸展。相对末端静止不能排除保持相同末端位姿的内部关节重构；当前这批默认采集没有保存全部关节轨迹，不能据此分析那类运动。

输出位于选中会话的 `coordination_analysis/时间戳/`，各次分析独立保存：

| 文件 | 怎么看 |
| --- | --- |
| `coordination_overview.png` | 左侧每条示范按实际时间从左到右显示四类活动；右侧起动时差分布 |
| `episode_000_motion.png` 等 | 同步显示机体/相对末端速度、活动时间带、夹爪开度与接触力；默认画第 0、1、2 条 |
| `episode_metrics.csv` | 每条的持续起动时刻、起动时差、同时活动比例及运动量 |
| `phase_metrics.csv` | 合拢指令前、闭夹指令期间、重新张开指令后，分别统计活动时间 |
| `summary.json` | 参数定义、整体与逐条结果、数据路径和结论边界 |

时间带颜色：灰色为静止，蓝色为仅机体活动，橙色为仅末端相对机体活动，紫色为两者同时活动。某一方“活动”包含其平移或旋转速度超过阈值。起动时差定义为“相对末端起动时刻减去机体起动时刻”，正值表示机体先出现持续运动。双方都出现起动的回合才参与时差直方图；这一时差不代表策略内存在顺序开关。

同时活动比例的分母是“至少一方在活动”的时长。总览左侧保留真实时间顺序，横轴为仿真秒数，并包含静止时间；不是把各类活动按颜色排序后的占比条。先看各时段谁在动，再结合比例判断同时运动是否集中在接近、夹取或搬运阶段。

录制器保存每次动作执行前的状态，因此 N 帧只能构成 N−1 个可观测位姿变化区间。最后一次动作后的终止位姿没有单独保存；运动分析时长比包含终止步的电量日志少一个控制步是正常的。

默认以 1 cm/s 或 2°/s 判定活动，并要求至少持续 0.2 s；速度使用 0.1 s 时间窗口的加权中位数过滤。它们是分析阈值，不是模型参数。正式报告前应检查结论对阈值是否敏感，例如：

```bash
python scripts/flight_aware/analyze_coordination.py --latest \
  --linear-threshold-m-s 0.005 --angular-threshold-deg-s 1
python scripts/flight_aware/analyze_coordination.py --latest \
  --linear-threshold-m-s 0.02 --angular-threshold-deg-s 4
```

如需对应其他视频，使用 `--plot-episodes 7 12 25`。纵向虚线表示记录到的夹爪合拢/张开指令；这些不是果实脱离枝条的实测时刻。后续要严格评估“协同是否提高稳定性、降低能耗”，仍需同场景、同成功标准的联合运动与顺序控制等对照。仅凭两者同时运动不能证明这些收益。

## 8. 验证范围

轻量测试覆盖 UAV 字段验证、四元数等价性、四种状态维度、原动作和缓存的保留、实时数据封装以及服务器元数据不匹配。学习环境还提供使用真实 OpenPI 输入/输出变换的动作往返测试，无需加载模型权重。

```bash
python -m pytest -q \
  source/ambench_learn/tests/policies/pi/test_flight_aware.py \
  source/ambench_learn/tests/policies/pi/test_pi_eval_utils.py
```

这些测试和预检不代替 GPU 微调、Isaac 仿真回放或物理能耗校准。新 baseline 的成功率与节能效果需完成上述配对评测后再报告。

此前电量与飞行状态 baseline 提交准备阶段已通过 70 项 CPU 测试，包含真实 LeRobot 0.4.4 数据的录制与 120→20 Hz 导出；1 项依赖完整 OpenPI 环境的测试被跳过。另用固定 OpenPI 源码中的数据配置、输入/输出变换和真实 PaliGemma SentencePiece 分词器进行了四种模式的局部集成检查：状态维数及动作往返一致，单独改变新增速度分量能够改变状态 token。该检查替代了无关框架/存储/图像缩放依赖，属于局部源码集成验证，不代表完整模型推理已经跑通。

离线运动分析工具另通过 16 项 CPU 测试，覆盖机体刚性携带末端、倾斜坐标变换、机臂相互补偿、顺序/同时运动、四元数正负等价、时间缺口，以及数值 Parquet 到图表和 JSON 的完整流程。测试使用已知运动的合成数据；用户实际采集的 80 条结论应以本地分析输出为准。




