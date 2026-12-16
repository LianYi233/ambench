# 原 80 条与补采 36 条的联合 baseline

这次使用原来的 80 条成功示范和补采中已通过检查的 36 条成功示范，共 **116 条**。补采的 36 条来自 9 个布局、每个布局 4 个条件；失败布局的尝试不进入行为克隆训练。原始失败日志和整批审计报告保留，不将“40 次全部成功”的检查结果改写为通过。

默认训练 **21 维 EE＋飞行状态**版本，同时保留 **8 维 EE**匹配对照。两者使用同一份 116 条数据、原始 π0.5 预训练权重、全局 batch 8、10,000 次更新及 seed 0，差别只在输入。若将新版本的 116 条与旧版本的 80 条直接比较，数据增加和飞行状态输入的效果会混在一起。

新增状态经过 π0.5 原有的离散状态 token 路径进入策略；输出仍为 8 维 EE 命令，机体与机械臂的运动分配仍由原控制器执行。本实验检验飞行状态条件化是否有效，后续通过闭环成功率、稳定性及能耗比较判断效果。

## 1. 4090：检查并合并导出

在刚才成功补采的环境中运行，工作目录为 AM-Bench 仓库根目录。两台机器均更新 `flight_state_baseline` 分支；已有本地修改时保留它们，使用 `git status --short` 检查，不做强制覆盖。

```bash
git pull --ff-only origin flight_state_baseline
python scripts/flight_aware/prepare_joint_data.py
```

默认入口从当前仓库的 `datasets/raw/lemon_flight80/` 和 `datasets/raw/lemon_flight_diverse/` 中查找相应的正式会话，排除 pilot。出现多份候选时会列出路径，要求用 `--original-session`、`--supplement-session` 明确选择，不按修改时间猜测。此次用户机器上的明确选择为：

```bash
python scripts/flight_aware/prepare_joint_data.py \
  --original-session /home/wyn/AMBench/ambench/datasets/raw/lemon_flight80/LemonHarvestingFAHexaAbsPID/demo-20261215_002321 \
  --supplement-session /home/wyn/AMBench/ambench/datasets/raw/lemon_flight_diverse/run-20261215_105536-8_w8kdx5/main/LemonHarvestingFAHexaAbsPID/demo-20261215_190608
```

上面两条导出命令选一种运行即可。默认输出目录是：

```text
datasets/openpi/am_bench/lemon_flight116/
```

准备程序会检查真实 Parquet 中的飞行字段、接触数据、成功示范索引及相关记录，并核对两批数据的任务提示词和已记录的接触物理参数，再调用现有的多数据源导出器。导出保持 **20 Hz、腕部图像、原始任务提示词和 8 维动作标签**；飞行状态另外保留。输出检查通过后才发布到目标目录，已有目标目录不会被覆盖。

输出内的 `joint_training_manifest.json` 记录来源、每条示范的索引对应关系、布局及条件、原始审计信息和导出文件哈希。默认先写原 80 条，再写补采 36 条，因此对应输出索引分别为 `0–79` 和 `80–115`。程序会核对实际导出总数与逐条长度，防止导出器跳过短示范而使映射错位。

这里的 116 条全部用于训练，评测另用未用于收集示范的布局和种子。后续若需要划分离线训练/验证集，同一补采布局的 4 个条件必须放在同一侧；36 条不能当作 36 个独立布局。

## 2. 将导出结果传到 A100

在 4090 的仓库根目录运行。示例沿用既有 A100 SSH 目标；也可以换为用户已配置的 SSH 别名。

```bash
ssh wyn@166.111.72.215 'mkdir -p /data/datasets/AMBench/am_bench/lemon_flight116'

rsync -avh --partial --info=progress2 \
  datasets/openpi/am_bench/lemon_flight116/ \
  wyn@166.111.72.215:/data/datasets/AMBench/am_bench/lemon_flight116/
```

传输的是完整导出目录，包含 `data/`、`meta/`、图像/视频文件及清单。若传输中断，重新运行同一条 rsync 命令。训练时从 A100 本地读取数据；SSH 推理隧道在训练完成、连接仿真器时使用。

## 3. A100：四卡训练新增飞行状态的 baseline

在 A100 登录终端运行，沿用已经安装好的 OpenPI 环境：

```bash
cd /home/wyn/ambench
git pull --ff-only origin flight_state_baseline
source ext/openpi/.venv/bin/activate
export WANDB_MODE=offline

bash scripts/flight_aware/train_joint_4gpu.sh \
  --data-root /data/datasets/AMBench \
  --assets-base-dir /data1/wyn/chkpt/AMBench/assets \
  --checkpoint-base-dir /data1/wyn/chkpt/AMBench
```

建议在现有 tmux 会话中运行，以便 SSH 终端断开后训练继续。脚本先显示 GPU 使用情况，再单进程计算 21 维归一化统计并检查真实数据帧、动作标签和 token 输入，最后启动四卡 DDP。默认配置如下：

| 项目 | 默认值 |
| --- | --- |
| GPU | `0,1,2,3`，4 个训练进程 |
| 数据集 | `am_bench/lemon_flight116` |
| 输入模式 | `ee-flight`，21 维 |
| 物理动作 | 8 维，沿用原动作表示 |
| 全局 batch | 8，每张卡 2 |
| 更新次数 | 10,000 |
| action horizon | 50 |
| 随机种子 | 0 |
| 实验名 | `joint116-fullft-10000-seed0` |

脚本使用当前 Python 环境的 `python -m torch.distributed.run`，不依赖另一环境中的 `torchrun`。四个 rank 会共同检查数据和归一化设置，只有 rank 0 创建运行目录；某个 rank 的预检查失败会同步退出。

默认优先继承训练机原有的 `pi05_am_bench_lemon_compliant` 配置及其 `pytorch_weight_path`。若这个本地配置不存在，使用仓库固定的公开 EE 模板，实际父配置会打印并写入清单。原始预训练权重路径失效时，用 `--weights` 指定包含 `model.safetensors` 的原始 π0.5 权重目录。两个输入版本必须使用同一份初始权重；不要把先前 50% 成功率实验的微调 checkpoint 当作本轮的共同原始初始化。

上述默认实验的最终 checkpoint 位置为：

```text
/data1/wyn/chkpt/AMBench/pi05_am_bench_lemon_ee_flight/joint116-fullft-10000-seed0/10000/
```

父目录中的 `input_manifest.json` 记录数据元信息/来源清单身份、归一化统计哈希、输入版本、world size、batch、训练预算、父配置和权重路径。恢复训练时，在原命令末尾加 `--resume`；需要已存在完整保存的 checkpoint。恢复入口跳过重新计算统计，并核对既有清单。当前保存间隔沿用训练步数，默认在最终 10,000 步保存；没有保存 checkpoint 的中断不能通过 `--resume` 恢复。

归一化检查能够识别换了数据集元信息、来源清单或输入版本后沿用旧统计的情况。训练入口不会逐次重新计算所有 Parquet 和视频的内容哈希；传输后不要手工修改导出数据文件。

### GPU 0、1 忙时：用 GPU 2、3 重试，并保存完整日志

如果四卡入口已经通过 `norm` 和 `check`、随后在 `torchrun` 中失败，可以复用已生成的统计。更新当前分支后，在同一个 OpenPI 环境运行：

```bash
bash scripts/flight_aware/train_joint_2gpu.sh \
  --reuse-norm \
  --data-root /data/datasets/AMBench \
  --assets-base-dir /data1/wyn/chkpt/AMBench/assets \
  --checkpoint-base-dir /data1/wyn/chkpt/AMBench
```

这个入口设置 `CUDA_VISIBLE_DEVICES=2,3`，启动两个训练进程；进程内部设备编号为 `cuda:0`、`cuda:1`。全局 batch 仍为 8，因此每卡处理 4 个样本，训练仍为 10,000 步。单卡 batch 比四卡版本更大；是否有足够显存以这次实际日志为准。尚未生成对应输入版本的统计时，省略 `--reuse-norm`，脚本会先计算统计。

双卡使用新的实验名 `joint116-2gpu-fullft-10000-seed0`。从原四卡失败运行切换过来时，直接启动新实验，不加 `--resume`；恢复检查会拒绝把含 `world_size=4` 的运行当作双卡原地续训。已导出的 116 条数据、归一化资产和原四卡日志可以继续保留。双卡最终模型位于：

```text
/data1/wyn/chkpt/AMBench/pi05_am_bench_lemon_ee_flight/joint116-2gpu-fullft-10000-seed0/10000/
```

每次启动会创建独立日志目录，打印 `LOG_DIR` 和 `LOG_FILE`。默认在仓库的 `logs/flight_aware/` 下；也可用 `--log-root` 指定其他目录。`launcher.log` 保存 GPU 检查、归一化/输入检查、训练输出及退出汇总；`ranks/` 下另外保存每个训练进程的 `stdout.log` 和 `stderr.log`。日志保存不改变失败退出码，预检查失败会停止训练。

在同一个仓库中，查看最近一次双卡运行的日志：

```bash
TRAIN_LOG="$(cat logs/flight_aware/latest_2gpu_log.txt)"
less "$TRAIN_LOG"
```

也可以定位错误附近的内容：

```bash
rg -n -i -C 12 'out of memory|cuda error|nccl|abort|fatal|traceback' "$TRAIN_LOG"
```

`ChildFailedError` 是子进程退出的汇总，`SIGABRT` 本身不能确认显存不足；需要查看更早的日志。开启 `PYTHONFAULTHANDLER=1` 有助于保留 Python 进程异常信息，但不保证每种底层错误都能生成完整 Python traceback。

训练 8 维匹配对照时，也使用双卡入口并添加 `--variant ee`；如果该版本还没有统计，不加 `--reuse-norm`。之后启动双卡实验的模型服务时，原 `serve_joint.sh` 命令需要同时添加 `--exp-name joint116-2gpu-fullft-10000-seed0`，确保读取这次的新 checkpoint。

## 4. 使用同一 116 条训练 8 维匹配对照

等上述四卡任务结束后，在 A100 的相同环境中运行：

```bash
bash scripts/flight_aware/train_joint_4gpu.sh \
  --variant ee \
  --data-root /data/datasets/AMBench \
  --assets-base-dir /data1/wyn/chkpt/AMBench/assets \
  --checkpoint-base-dir /data1/wyn/chkpt/AMBench
```

CLI 参数覆盖脚本配置块中的默认值。8 维版本忽略同一数据集中的飞行状态字段，并重新计算自己的统计。模型配置名不同，所以相同实验名仍写入独立目录：

```text
/data1/wyn/chkpt/AMBench/pi05_am_bench_lemon_ee/joint116-fullft-10000-seed0/10000/
```

这两个模型的对照用于回答“增加飞行状态输入是否有效”。若还要检验新增 36 条数据的贡献，可在 4090 运行 `prepare_joint_data.py --mode old80`，得到独立的 `am_bench/lemon_flight80` 导出，然后传输该目录。在 A100 使用相同训练命令，额外同时指定 `--dataset-id am_bench/lemon_flight80 --exp-name old80-fullft-10000-seed0`。这样不会把 old80 实验写进 joint116 的运行目录。

无需为了首次验证一次性跑完所有组合；先完成上述同数据量的 8 维和 21 维对照。

## 5. 训练后沿用原隧道连接仿真器

### A100：启动新模型服务

在训练使用的 OpenPI 环境中运行：

```bash
bash scripts/flight_aware/serve_joint.sh \
  --checkpoint-base-dir /data1/wyn/chkpt/AMBench
```

默认使用 GPU 0，读取上述 21 维 checkpoint 及其自带的归一化统计，监听 `127.0.0.1:8005`。训练时显式指定过其他 `--base-config`、`--dataset-id` 或 `--exp-name`，服务时也应保持一致。8 维对照服务在同一命令后加 `--variant ee`；同一端口一次启动一个服务。

### 4090：建立原来的 SSH 转发

```bash
bash scripts/flight_aware/open_joint_tunnel.sh wyn@166.111.72.215
```

该命令沿用 SSH 配置与密钥，将 **4090 的 `127.0.0.1:18005` 转发到 A100 的 `127.0.0.1:8005`**。它不会删除或替换现有隧道；若本地端口已被占用，会明确退出。`[OK]` 表示 SSH 转发已建立，模型是否已就绪还需服务端启动成功及客户端握手确认。

### 4090：运行配对评测

激活原来的 Isaac Lab 环境，保持与训练示范相同的 compliant 接触配置。下面默认连接 21 维模型：

```bash
export CUDA_VISIBLE_DEVICES=0
export AMBENCH_GRIPPER_CONTACTS=1
export AMBENCH_LEMON_CONTACT_MODEL=compliant
export AMBENCH_LEMON_CONTACT_STIFFNESS=2000
export AMBENCH_LEMON_CONTACT_DAMPING=10

python -m ambench_learn.policies.pi.eval \
  --task LemonHarvesting-Am-FAHexa-Abs-PID-Direct-v0 \
  --prompt "pick the yellow lemon and place it in the bin" \
  --ee-only --flight-aware --battery \
  --host 127.0.0.1 --port 18005 \
  --num-rollouts 30 --episode-length-s 30 --seed 2000 \
  --policy-target-hz 20 --n-action-steps 25 \
  --headless --device cuda:0 --enable_cameras \
  --output-dir results/joint116-ee-flight-seed2000
```

评测 8 维对照时，A100 切换为 `--variant ee` 服务；4090 命令去掉 `--flight-aware`，输出目录改为 `results/joint116-ee-seed2000`，其余参数和种子相同。确认评测种子没有用于示范采集；若已用过示例中的 `2000`，两个模型一起换用未使用的评测种子。首轮可用 30 个回合检查流程，论文结论还需扩展独立布局、扰动及训练种子。

至少一起比较任务成功率、完成时间、机体稳定性和能耗；成功/失败回合分别统计，避免将提前失败的低能耗解读为节能。新数据能用于训练并不等于已经证明适应性：应通过这些配对闭环评测判断飞行状态条件化的收益。
