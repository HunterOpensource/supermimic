# 本地 SuperMimic 源码分析

`amp-dev` 基于 SuperMimic 提交 `5be107a`。仿真、资产与运动加载器来自同级 `mjlab_research`。

| 路径 | 源码行为 |
| --- | --- |
| src/supermimic/scripts/train.py、train_utils.py、play.py | 训练由任务注册表构造 mjlab 环境，从本地文件或 W&B 加载 reference；支持从本地权重目录热启动。播放支持本地权重或 W&B 以及 Native/Viser viewer。 |
| tasks/__init__.py、env_cfgs.py、hunter130*.py | 注册 GenCoord/MaxCoord 与 G1/Hunter 变体。MJCF 的机器人配置给出初始关节、PD 和动作比例，mjlab 在 MuJoCo Warp 中并行模拟。控制周期 4 × 0.005 s。 |
| models.py、runners/supermimic_runner.py | MultiEncoderAE 给每个任务一个归一化目标编码器，用 tanh latent 与展平的传感器历史输入共享解码器。Actor 的默认隐藏层为 2048/1024/512/256，Critic 是 256/128 标量 MLP，使用特权 rep、运动目标与仿真上下文。隐藏层为 Linear/LayerNorm/GELU。 |
| tasks/task_spec.py | 原 Velocity Task 是其中一个 encoder slot，训练指令来自参考根部速度的滑窗均值、体坐标变换、噪声与截断。默认 slot 权重为 motion=1、velocity=0。各 slot 共用 reference tracking reward。 |
| representations.py、models.py | GenCoord full 为 [世界根位置 3、wxyz 根四元数 4、q J、世界根线速 3、角速 3、dq J]。rep 为 [高度 1、局部重力 3、线/角速度各 3、q/dq 各 J]。Dynamics 接收 rep、处理后动作、sim context，默认三层 2048，输出当前体坐标 twist 和关节速度增量 6+J。积分更新根位姿与关节。MaxCoord 预测旋转/位置/速度等逐刚体量，用解析 IK 重建关节。 |
| learners/wm_learner.py、sim_context.py | 真实窗口的多步自回归监督。损失按维数加权聚合，块权重是标称误差的倒平方。GenCoord 比较积分后根位置、根旋转、q/dq。读取足底摩擦、CoM、encoder bias。现有世界模型每步为 Markov 预测器。 |
| envs/world_model_env.py、learners/policy_learner.py | 从真实 replay seed 构造 rep/aux 与因果传感器历史，滚动参考帧。每步按 reference reward 与根位姿偏差软终止。BPTT 按 gamma 和存活率累积 reward，Critic 冻结权重但参与可微 bootstrap，之后以 GAE 训练 Critic。 |
| replay_buffer.py、runners/reset_sampling.py | GPU TensorDict 每环境循环时间缓冲，字段包括 pre-state、raw action、previous action、motion time、context 与 done flags。连续窗口排除跨 reset，历史取因果窗口并在 reset 左侧重复首帧。原有 ReturnSampler 依据回报为参考帧 reset 加权。 |
| mjlab/tasks/tracking/mdp/commands.py | MotionLoader 接受 NPZ、glob、列表或 packed NPY 目录。要求关节名顺序匹配和统一 FPS，用 mjlab ForwardKinematics 在线解算跟踪刚体。默认 reset 按 MotionCommand 参考状态初始化。 |
| tasks/env_cfgs.py、utils/tracking_reward.py | proprio 顺序为投影重力、IMU 角速度、相对关节角、关节速、上一步动作。原始动作通过 action scale/offset 映射到关节位置。原始 reward 包含根与局部刚体 tracking、动作变化和关节限位；mjlab reward 按秒积分且仿真默认自动 reset。 |
| runners/exporter.py、utils/logger.py | 原 runner 记录 W&B 与终端信息，保存 world_model.pt、actor.pt、critic.pt；proprio 模式可导出 motion/velocity ONNX。在 velocity 推理图中使用 encoder、proprio 与速度，训练仍是 tracking。 |

## 实施计划

1. 从本地预重定向动作读取根与关节状态，按机器人模型校验关节名，逐片段按控制频率采样。对真实、专家、预测状态共用 GenCoord 与 mjlab FK。
2. 单独建立无参考速度任务。沿用真实仿真、关节动作映射和回放；由真实同一回合的连续两帧训练 AMP 判别器。
3. 让 BPTT 在现有 Dynamics 上计算速度与 AMP 回报，冻结模型与判别器权重。沿用 GAE 价值目标与结束遮罩，独立监控真实及想象得分。
4. 验证四款本地模型、梯度边界与坐标系，补齐四组实验入口、评估、checkpoint、部署和文档。
