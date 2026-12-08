# SuperMimic-AMP

在本地 SuperMimic 的 GenCoord Dynamics 上做速度任务的可微分策略优化。默认机器人是 Unitree G1；同一训练入口也支持 Hunter130 25DoF、Hunter130 29DoF 和 Hunter130S。机器人定义、关节动作映射、接触与物理仿真使用同级 `mjlab_research`，参考实现见[本地源码分析](supermimic_amp_architecture.md)。

## 训练、续训与可视化

从 `supermimic/` 运行。以下命令使用已有本地虚拟环境和锁文件版本。

```bash
uv run --no-sync python -m supermimic.scripts.train_amp --smoke --robot g1 \
  --log-dir logs/amp-g1-smoke

uv run --no-sync python -m supermimic.scripts.train_amp \
  --config configs/amp_locomotion.yaml --robot hunter130s --seed 42 \
  --log-dir logs/amp-hunter130s

uv run --no-sync python -m supermimic.scripts.train_amp --robot hunter130s \
  --robust --resume logs/amp-hunter130s/checkpoint.pt --iterations 15000 \
  --log-dir logs/amp-hunter130s-robust

uv run --no-sync python -m supermimic.scripts.evaluate_amp \
  --checkpoint logs/amp-g1-smoke/checkpoint.pt --num-envs 16 --steps 1000 \
  --push-speed 0.25 \
  --output logs/amp-g1-smoke/eval.json

uv run --no-sync python -m supermimic.scripts.evaluate_amp \
  --checkpoint logs/amp-g1-smoke/checkpoint.pt --viewer viser --steps 2000
```

`--viewer native` 使用 MuJoCo 桌面窗口。Viser 可用速度控件交互；headless 评估自动轮换站立、前进、后退、横移、转向和变速场景。训练默认 headless，指标追加到 `metrics.jsonl`。用 `--tensorboard` 将同一组指标写入运行目录的 `tensorboard/`。用 `--wandb-project PROJECT` 启用 W&B，或用 `WANDB_MODE=offline` 本地记录。

Checkpoint 保存配置、模型与归一化统计、优化器、训练迭代数、累计环境步及 PyTorch RNG。恢复后从新的并行仿真回合补充 replay；仿真状态及 replay 不随 checkpoint 保存，因此无法逐步复现中断前的轨迹。默认按 `--iterations` 的总轮数停止。指定 `--duration-hours 10` 时按累计训练墙钟时间停止，在完成当前轮后保存最终 checkpoint。续训时这一时间预算包含 checkpoint 已记录的训练时间。

`--resume` 读取第一版 checkpoint 时保留 Actor 和世界模型权重，重新初始化 Critic 和判别器并重启预热。改变恢复设置或判别器条件时也会重启预热。当前 checkpoint 可继续原训练阶段，或用 `--reset-amp` 手动重置 AMP 和 Critic。续训总迭代上限包含旧 checkpoint 的轮数。`actor_anchor_weight` 可约束 Actor 在真实起始状态上的动作偏移。参考 Actor 随 checkpoint 一起保存。

### 回放比与采样

BPTT 的默认回放比为 16，使用 `--replay-ratio` 可覆盖。回放比沿用 [SuperMimicRunner](../src/supermimic/runners/supermimic_runner.py) 的定义，表示每新增一帧真实数据对应的世界模型回放帧数预算。每轮真实控制步数为 `ceil(wm.num_batches * wm.batch_size * wm.horizon / (num_envs * replay_ratio))`，至少一步。Hunter130S 的 4096 环境配置默认每轮采集 4 步，世界模型监督窗口为连续 13 帧，策略最多想象 12 步。日志的 `rollout_steps` 记录实际采样步数，预热和课程在可采到有效窗口后推进。PPO 或在 YAML 中设置 `replay_ratio: null` 的 BPTT 使用固定的 `rollout_steps`。

`--kinematic-refresh` 让 CUDA 上的 BPTT 采样在积分后只刷新观察需要的位姿和速度。每个物理子步仍调用原来的 MuJoCo 求解器，评估使用完整仿真。比较不同回放比时，使用相同的独立评估场景检查跟踪误差、跌倒和步态分布。

`--freeze-actor-normalizer` 在续训期间保持 checkpoint 中的 Actor 观察统计。它可与 `actor_anchor_weight` 一起使用，使 BPTT 从已有策略开始优化时保持原来的观察尺度。

## 数据预处理

- G1 和 Hunter130S 优先读取工作区 `../data/hunter_amp/{g1,hunter130s_29dof}/amp` 下各自的动作，也支持原先的 `../motion_data_npz/hunter_amp` 目录。Hunter130 25DoF 和 29DoF 优先读取 `../amp/src/assets/motions/{robot}/amp` 中针对当前模型重导的数据。给 `--expert-source` 传入指定机型的目录、NPZ 或带引号的 glob 可覆盖默认源。实际来源写入训练日志和 `config.json`。
- 训练入口可直接加载全身 `body_*` 格式，按已有的关节名和刚体名匹配模型，并做 3 mm 的 FK 校验。旧文件缺名字时使用已知资产顺序。也可用 `prepare_amp` 导出带具名 `root_*` 字段的 NPZ。另支持带 `motion_ends.npy`、`fps.npy`、`joint_names.json`、`motion_names.json` 的 SuperMimic packed 目录。四元数为 `wxyz`，根速度为世界系，长度为 m，关节角为 rad。
- `expert_include` 按片段名称筛选。相邻帧按 50 Hz 重采样并剔除严重超限的关节姿态。`expert.json` 记录各片段的速度类别、限位拒绝数和保留对数。普通步态与起身片段分别采样，普通步态训练只使用行走池。评估可用 `--reference` 传入独立具名或全身格式的参考动作。

```bash
uv run --no-sync python -m supermimic.scripts.train_amp --robot hunter130s --prepare-only \
  --expert-source ../data/hunter_amp/hunter130s_29dof/amp \
  --log-dir logs/hunter130s-expert-audit
```

## 网络、张量与梯度

`B` 是 batch，`H=4` 是默认观察历史，`J` 为关节数，`A` 为动作数；四款机器人当前均满足 `A=J`。每步控制周期为 0.02 s。

| 张量或模块 | 结构及维度 |
| --- | --- |
| Actor | `[B,H,6+2J+A]` 与 `[B,3]`。按投影重力、体坐标 IMU 角速度、相对关节角、关节角速度、上步原始动作拼接。归一化历史和速度后输入 512/256/128 MLP。输出 `[B,A]`，tanh 缩放到 ±3，再经原动作的比例及默认角度得到位置目标。 |
| 世界模型 | Full `[B,13+2J]`，rep `[B,10+2J]`，根位姿 aux `[B,7]`。原 Dynamics 读取 rep、处理后的关节目标与仿真上下文；512/512/512 MLP 预测 `[B,6+J]` 增量，沿用原积分、表示与多步 Bryson 加权监督。 |
| Critic | `[rep,command,context,previous_raw_action]`。恢复训练另输入恢复组标记和已用恢复时间。默认 256/128 MLP 输出标量。 |
| AMP 特征 | 每帧含 rep 全部通道和 7 个局部关键点（双脚踝、双膝、躯干、双手腕）。G1/Hunter130 29DoF/Hunter130S 为 89 维每帧和 178 维每对；Hunter130 25DoF 为 81 和 162。体坐标投影重力表示根部倾角，不编码世界航向。脚底奖励使用 MJCF 脚底 site 偏移。 |
| AMP 判别器 | 512/256 ELU MLP 输出标量，least-squares 标签为专家 +1、真实策略负值。默认按策略的 `[vx,vy,wz]` 指令挑选实际速度相近的专家转移，并给真、假样本同一指令。恢复时追加恢复模式标记，并与起身池配对。`--no-conditioned` 关闭速度条件。 |

每次迭代先采集真实仿真，再用有效连续窗口更新世界模型，用专家和真实相邻状态更新判别器，最后从 replay 的因果历史开始想象。两种 BPTT 方法共用无探索动作的起点比例和 Actor 预热期。世界模型使用全部环境的实际动作。默认监督窗口为 13 帧，可监督 12 次预测，想象步数限制在已监督的预测时域内。Actor 更新沿 Dynamics、FK、判别器和末端 Critic 回传输入梯度，随后用 detached GAE 目标训练 Critic。恢复组在仿真和想象中使用同一倒地计数规则，预算内继续累积起身回报，超时重置时清除计数。

WM warm-up 用随机探索的直接 Actor 收集转移；第二阶段 warm-up 判别器。联合阶段逐步增加 AMP 权重与想象步数。状态空间与模型预测目标沿用原 GenCoord，AMP 的脚踝和手腕位置由可微 FK 解算。稳健阶段可用 `--robust` 打开地面/足底摩擦、躯干质量和 CoM、电机限力、PD、关节摩擦、编码器偏差、观测噪声、一个控制周期的动作延迟及横向推扰。Dynamics 接收可测仿真上下文和实际应用动作；已知推扰发生的转移会截断 WM 监督窗口，真实策略 AMP replay 仍可采集这类转移。

## 奖励与评估口径

所有奖励乘控制 dt。速度跟踪使用躯干的航向坐标系和世界竖轴偏航角速度，并把竖直线速度和躯干横滚、俯仰角速度拉向零。PPO 用实测接触计算脚滑，BPTT 用 MJCF 足部碰撞几何到平地的最小距离估计接触。起身期间暂停速度奖励，并提高高度奖励。AMP 分数通过 arctan 映射到 `[0,1]`，`amp_reward_saturation` 报告对判别器分数的奖励导数低于 `0.01` 的比例。评估单独报告竖直速度 RMS、实际接触滑移与机械功。

- BPTT + AMP 的 `real_amp_reward` 统计无动作探索噪声的真实轨迹，`exploratory_amp_reward` 记录带动作探索噪声的轨迹。`amp_reward_gap` 比较存活加权的多步想象 AMP 奖励与前者。`paired_one_step_amp_gap` 使用同一真实初始状态、应用动作和判别器，检查一步奖励偏差。
- `world_model_prediction_error` 和 `multi_step_prediction_error` 是 replay 内分别首步/末步的关节角 RMSE（rad）；另记根部高度误差、各损失块、判别器得分与准确率、奖励饱和度、Actor 和判别器梯度范数。
- 定期评估在独立仿真环境中用同一初始状态和实际应用的动作序列，比较世界模型与真实仿真的关节、速度、足接触、终止和 AMP 奖励。记录一步及最大想象时域的误差，以及抵达末步的有效样本数。
- 独立评估用真实物理统计平移/偏航 RMSE、绝对关节机械功、机械 CoT、接触时滑移、膝关节直方图、着地间根部位移、着地频率、肩摆幅和骨盆偏航幅度。推扰恢复要求一秒内未摔倒且恢复到指定速度误差范围。可用独立参考片段计算特征均值/标准差距离，该指标不使用训练判别器。

## 四组对比与消融

四组共用机器人、动作映射、50 Hz 仿真、速度范围及评估。使用相同训练步数预算和评估种子；训练数据与评估片段分开。移除下方 `--smoke` 才会使用完整训练配置。

```bash
for method in ppo_task ppo_amp bptt_task bptt_amp; do
  for seed in 42 43 44; do
    run="logs/amp-comparison/${method}-${seed}"
    uv run --no-sync python -m supermimic.scripts.train_amp \
      --smoke --robot g1 --method "$method" --seed "$seed" --log-dir "$run"
    uv run --no-sync python -m supermimic.scripts.evaluate_amp \
      --checkpoint "$run/checkpoint.pt" --seed 1000 --num-envs 8 --steps 160 \
      --push-speed 0.25 \
      --output "$run/eval.json"
  done
done
uv run --no-sync python -m supermimic.scripts.evaluate_amp \
  --aggregate logs/amp-comparison/*/eval.json --output logs/amp-comparison/aggregate.json
```

用同一配置和种子运行 `bptt_task` 与 `bptt_amp` 可对比风格奖励的作用。两者的预热、无探索动作比例及 RSI 一致。`ppo_task` 和 `ppo_amp` 也共用 RSI。可加 `--no-conditioned` 单独测试速度条件。

## Actor 导出与真机接口

```bash
uv run --no-sync python -m supermimic.scripts.evaluate_amp \
  --checkpoint logs/amp-g1-smoke/checkpoint.pt --export logs/amp-g1-smoke/actor.onnx
```

也可导出 `actor.pt`（TorchScript）。JSON 说明输入顺序、历史长度、命令、控制周期、关节与动作关节顺序、位置偏置和动作比例。控制器在 reset 用首帧重复填充历史，按 50 Hz 传入本体感知和 `[vx,vy,yaw_rate]`，在下一帧将第二输出 `raw_action` 放回历史，使用第一输出作为关节位置目标。运行时只需 Actor 和本体传感器。真机接入仍需各平台的关节方向、IMU 对齐、动作限位、急停和已有 PD 控制器验证。

## 代码清单

| 文件 | 用途 |
| --- | --- |
| `src/supermimic/amp/{config,simulation}.py` | 四机器人配置、真实采集、动作延迟和仿真上下文 |
| `src/supermimic/amp/{features,dataset,discriminator}.py` | 可微特征、专家校验、AMP replay 和训练 |
| `src/supermimic/amp/{policy,trainer,evaluation}.py` | BPTT、PPO、训练阶段、监控、评估和导出 |
| `src/supermimic/scripts/{train_amp,prepare_amp,evaluate_amp}.py` | 训练、预处理及评估入口 |
| `src/supermimic/learners/{learner_utils,wm_learner}.py`、`src/supermimic/replay_buffer.py` | 给 AMP 的世界模型监督训练增加可选 eager 有限值检查及外部推扰窗口边界 |
| `configs/amp_locomotion.yaml`、`tests/{test_amp,test_replay_buffer}.py` | 完整配置和梯度、坐标、数据以及回放测试 |

## 已知限制

短跑只能验收代码与数据路径。自然伸膝、脚跟着地与脚尖离地、抗扰恢复和真机可迁移性需要长训和专项评估。默认膝角直方图统计整个回合；判断支撑期伸膝时应另外按足底接触筛选。世界模型是一阶 Markov 预测器，预设的一步延迟通过已应用动作处理，更长或变化的延迟需要额外训练输入。推扰作为不受动作控制的动力学跳变处理。高强度 DR 与大规模长跑仍需要检查仿真求解器迭代告警、奖励偏差和性能。短期内可优先增加多方向与启停专家片段，做姿态和落脚事件质量检查，再考虑判别器目标网络或模型不确定性惩罚。原版 Motion Decoder + Velocity Encoder 仍可通过原 SuperMimic 命令开展实验。

## 修复前的本地验证结果

硬件为 RTX 5090，Torch 2.15.0+cu132。原有测试与新增测试共 215 项通过。四款机器人均运行真实 MuJoCo Warp 和各自的本地 LAFAN1 数据，完成 1,024 个环境步的 AMP/BPTT smoke。G1 的 40 次短跑累计 5,120 环境步。第 10 至 40 次迭代的 PyTorch 已分配显存固定在约 5.08 MiB，期间 Actor 梯度范数约为 0.99–1.89，真假 AMP 奖励差约为 −0.0089 至 0.0118。显存数字仅覆盖 PyTorch allocator。续训到第 42 次迭代，环境步累计到 5,376。经真实场景验证 Viser 启动并推进仿真；ONNX 与 TorchScript 在三样本 batch 的预测最大差异小于 1e−7。原版 G1 GenCoord Motion Tracking 完成 3 次训练迭代并写出本地权重。

四组 G1 冒烟对比使用种子 42、43、44，每个种子训练 1,024 步。评估使用种子 1000，8 环境 × 160 步，训练动作为 `walk3_subject5`，独立动作分布参考为 `walk4_subject1`。下表为均值 ± 样本标准差。作业共享一张 GPU，耗时供复现检查。

| 方法 | 线速度 RMSE (m/s) | Yaw RMSE (rad/s) | 运动分布距离 | 训练耗时 (s) |
| --- | ---: | ---: | ---: | ---: |
| PPO + Task | 0.734 ± 0.023 | 0.468 ± 0.020 | 2.261 ± 0.173 | 1.517 ± 0.282 |
| PPO + AMP | 0.733 ± 0.035 | 0.467 ± 0.018 | 2.190 ± 0.138 | 2.406 ± 0.231 |
| BPTT + Task | 0.753 ± 0.016 | 0.497 ± 0.003 | 2.299 ± 0.093 | 2.915 ± 0.148 |
| BPTT + AMP | 0.716 ± 0.025 | 0.476 ± 0.021 | 2.226 ± 0.160 | 4.368 ± 0.119 |

所有短跑组的已结束评估回合均为摔倒。另以 128 个并行环境运行默认网络至 184,320 步，G1 独立评估 64 个已结束回合中摔倒 64 次，线速度 RMSE 为 0.929 m/s。该训练结束时真实与想象 AMP 奖励分别约为 0.0068 和 0.0241，真实负样本 AMP 奖励饱和比例约 61%。这显示当前配置仍需改善判别器饱和及真实/想象误差，训练和导出验证尚未证实持续行走。

本地 `logs/supermimic_amp/verification/aggregate.json` 保留各组完整汇总，单运行目录保留原始训练与评估记录。历史 sibling AMP 文件的 FK 校验在 G1 和 Hunter130S 通过；抽检的 Hunter130 25DoF 与 29DoF 历史文件对应刚体位置与当前资产分别相差约 7.1 cm 和 4.1 cm，被转换器拒绝。这两个型号的训练和评估使用匹配当前资产的具名 LAFAN1 文件。

### Hunter130S 动作噪声对照

旧版第 25,128 轮策略在无动作噪声的仿真上平均 AMP 奖励为 0.997。加入训练用的动作噪声后约为 0.002。同起点、同动作的 12 步世界模型对照在两种条件下分别约为 1.000 和 0.002。

使用新的采样方式，从原权重另起 120 轮续训。用通过 FK 校验的本地 Hunter130S WalkandRun 片段训练新判别器，固定一半环境提供无探索噪声的轨迹，以 `actor_anchor_weight: 4.0` 保留原策略的速度跟踪。修复后的训练末轮记录真实 AMP 奖励约 0.379、带噪真实约 0.376、想象约 0.370。使用独立参考、相同命令序列评估 16 个环境各 24 秒，两个 checkpoint 都完成 32 个回合且零摔倒。线速度 RMSE 从 0.101 变为 0.099 m/s，偏航角速度 RMSE 从 0.055 变为 0.047 rad/s。留出动作分布距离分别约为 1.330 和 1.333，短续训保住了跟踪性能，步态拟人度的提升仍待验证。
