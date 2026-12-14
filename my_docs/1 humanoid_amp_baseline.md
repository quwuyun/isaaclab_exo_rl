# Humanoid AMP 基线：设计、验证与诊断记录

本文记录 `humanoid_amp` 当前作为 AMP 基线时采用的频率、动作映射、PD 参数和训练设置，以及测试 CSV 的检查结论。基线的用途是验证：120 Hz 参考动作、120 Hz 控制、当前 humanoid USD/PD 设置和 AMP 组合能否稳定工作。它不是外骨骼辅助效果的验证，也不代表参考动作严格左右对称。

## 1. 基线的配置边界

当前步行任务使用 `humanoid_walk_120hz.npz`。该文件标注 `fps=120`，有 125 帧，覆盖约 1.033 s。环境仿真步长为 `1/240 s`，`decimation=2`，所以物理引擎每秒积分 240 次，而策略每两个物理步更新一次：

```text
physics_dt = 1 / 240 s
control_dt = physics_dt × decimation = 1 / 120 s
control_frequency = 120 Hz
motion_frequency = 120 Hz
```

因此 motion 的相邻帧间隔和一次策略控制间隔相同。AMP 历史观测也应按 `env.step_dt` 采样；`num_amp_observations=2`、每帧 81 维，判别器输入为 162 维。该历史覆盖当前帧和前一个控制帧，不是把动作文件帧率再除一次。

| 项目 | 当前基线值或约定 |
| --- | --- |
| 步行参考动作 | `humanoid_walk_120hz.npz`，120 Hz |
| 物理步长与控制间隔 | `dt=1/240 s`、`decimation=2`、控制 120 Hz |
| policy observation | 81 维 |
| 每帧 AMP observation | 81 维 |
| AMP observation history | 2 帧，拼接为 162 维 |
| humanoid action | 28 维位置目标命令 |
| reset | 从参考动作随机采样起始时间 |
| early termination | torso 高度低于 0.5 m |
| PD 刚度/阻尼缩放 | 写入仿真的值和执行器估算值均按 0.5 缩放 |

`control frequency` 是策略更新频率；仿真吞吐量（如训练日志中的 FPS）是每秒实际完成的环境步数/样本数。两者不要混为一谈。GPU 训练 FPS 高低不会改变配置中的 `control_dt`。

此前 30 Hz 控制测试曾记录 torso 水平速度约 1.2–1.3 m/s。这个值是根身体的平移速度，不能单独说明步频或摆腿幅度是否与 motion 一致；慢速显示器中的动画也不能用来推断仿真控制频率。参考动作 1 m/s 左右属于较快的行走速度范围，视觉上显得急促还可能来自步幅、步频和播放速度的差别。

`humanoid_walk_120hz.npz` 的 125 帧按 120 Hz 只覆盖约 1.03 s。此前在 viewer 中看到约 3.3 s 的播放时间，若这段时间对应完整 125 帧，则 viewer 播放约为参考时间的 3.2 倍慢（约 37.5 帧/秒的显示速率）。这属于可视化播放节奏，不会改变 NPZ 内保存的 fps，也不会改变环境从 `step_dt` 计算出的参考采样间隔。

## 2. 动作、目标角度与裁剪

策略是 Gaussian policy。环境配置的整数 `action_space=28` 会在 Isaac Lab 中转换为上下界为正负无穷的连续 Box；它表示维度，不表示 `[-1,1]` 有界空间。基线策略配置使用 `clip_actions: False`，策略采样得到的无界 latent action 记为 `z`。环境先检查 `z` 是有限值，再做：

```text
a = tanh(z) ∈ (-1, 1)
q_target = action_offset + action_scale × a
```

其中 `action_offset` 和 `action_scale` 按每个关节的软位置上下限计算。发送目标前保留按软关节限位的硬裁剪，作为最终安全保护。`tanh` 是平滑有界映射，不是 policy 内的硬裁剪。

SKRL 的 `clip_actions=True` 只会依动作空间中实际声明的边界裁剪 Gaussian 样本。当前空间是无界的，所以这个开关没有 `[-1,1]` 边界可用；打开它不会完成动作归一化。反过来，若直接将 policy action space 改为有限 Box，并在普通 Gaussian 采样后硬裁剪，策略仍用裁剪前 Gaussian 的密度计算 PPO log probability，边界处会聚集被裁剪的样本，概率模型不再精确描述执行的动作分布。除非采用具有正确变换后概率密度的有界策略，否则基线保留无界 latent、`clip_actions=False`，在环境里使用 `tanh`。

必须分清三种量：

1. **策略 latent**：Gaussian 网络采样的 `z`，SKRL 用它及对应 log probability 更新策略。
2. **归一化 action**：`tanh(z)`，基线 torque CSV 的 `action_*` 记录这一量，数值在 `[-1,1]`。
3. **关节目标角度**：按 `action_offset/scale` 映射后传给位置控制器。当前 humanoid 基线 CSV 没有记录这个目标角度。

因此 CSV 的 action 不是原始神经网络采样值，也不是角度或 torque。若用项目的 SKRL `play.py` 做确定性推理，传入环境的是 policy `mean_actions`；记录值仍是它经过环境 `tanh` 后的归一化命令。

## 3. PD 增益与 torque 的含义

humanoid 使用 implicit actuator。基线将刚度、阻尼缩放到原值的 0.5，并同时更新：

- `robot.data.joint_stiffness / joint_damping`，即写入 PhysX 的值；
- `robot.actuators["body"].stiffness / damping`，即 Isaac Lab implicit actuator 用于 torque 估算的值。

两组值需要相互一致。只改 actuator 对象只会影响估算值，不会同步修改已经写入 PhysX 的驱动参数；只改 PhysX 参数则会让 torque 估算仍使用旧增益。基线同时缩放这两处，是为了保证仿真实际 PD 和记录/奖励所用的 actuator 估算采用同一增益。

`robot.data.applied_torque` 对 implicit actuator 不是 PhysX 直接测得的关节反力。Isaac Lab 用位置误差、速度误差和 actuator 增益估算 torque，并按配置的 effort limit 裁剪。应把它看作**PD 执行器估算且限幅后的 torque**，而不是传感器读数或对全部接触/约束力的分解。

## 4. AMP 配置与数值稳定性

当前 walk 配置的关键值如下；dance/run 使用相同的 policy clip 和学习稳定性设置。改变学习率或梯度裁剪并不改变物理动作边界。

| 参数 | 当前值 | 作用 |
| --- | ---: | --- |
| `clip_actions`（policy） | `False` | 保留 Gaussian latent；环境统一执行 `tanh` 映射 |
| `initial_log_std` | `-2.9` | 初始化较小的 Gaussian 标准差，降低初始探索动作幅度 |
| `fixed_log_std` | `True` | 固定该标准差，不训练其参数 |
| `rollouts` | 16 | 每次 AMP 更新前收集的环境步数 |
| `learning_epochs` | 6 | 每次收集数据后重复优化的轮数 |
| `mini_batches` | 2 | 每轮将采样数据拆分的批次数 |
| `learning_rate` | `1e-5` | 控制 Adam 参数更新步幅；比原先 `5e-5` 更保守 |
| `grad_norm_clip` | 1.0 | 限制策略、价值网、判别器梯度整体范数，减少单次异常大更新 |
| `ratio_clip` | 0.2 | PPO 概率比率裁剪；与动作裁剪无关 |
| `task_reward_weight` | 0.0 | 本基线训练只用 AMP style reward |
| `style_reward_weight` | 1.0 | AMP style reward 权重 |

`grad_norm_clip` 只限制反向传播后的网络梯度，不限制 action、角度目标或 torque，也无法修复输入数据里的 NaN。降低学习率通常让训练更新更小、更稳，但可能减慢收敛。环境遇到 NaN/Inf action 应立即报错，而不是用 `nan_to_num` 静默改成零动作；否则训练崩溃会被误判成有效的零 action 轨迹。

`humanoid_amp` 有 `compute_reward()` 的人体功率奖励代码，但当前 `task_reward_weight=0.0`，所以该奖励不参与 AMP 的策略回报。它不能被描述为当前基线正在优化人体功率。

## 5. 最近一次测试 CSV 检查

分析文件：

```text
source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/
  torque_logs_pd-effort/torque_20261025_132158.csv
```

该文件有 9425 行，记录时间约 39.27 s，物理回调时间间隔固定为 `1/240 s`。action 每两行重复一次，符合 240 Hz physics、120 Hz 控制。它的 action 全部有限，合并范围约 `[-0.9853, 0.9937]`；这确认环境的 `tanh` 输出有界。

CSV 前 28 个关节列是 actuator 的 `applied_torque` 估算值；后续 `pos_*`/`vel_*` 是下肢实际关节状态；最后 14 列 `action_*` 是从 28 维人体动作中按下肢关节名称取出的 `tanh` 归一化值。CSV 并未记录 28 个关节的实际 `q_target`，所以仅凭 action 不能直接还原每个关节的目标角度，除非同时使用初始化时的 offset/scale。

主要观察：

- knee torque RMS 约为右侧 65.7 Nm、左侧 70.0 Nm；触及 ±300 Nm limit 的样本比例分别约 0.5% 和 1.4%。没有明显膝 torque 长期饱和。
- ankle torque 限幅更明显：ankle_x 约右 40.6%、左 26.5%；ankle_y 约右 46.4%、左 44.5%；left_ankle_z 约 22.3%。肩部也有较多限幅。虽然数值未超过 limit，但高比例贴限表示 PD 估算输出频繁触及执行器 effort limit。
- 位置 action 不应按同一时间点作左右相等比较。步态两腿交替，应按约半个步态周期延迟后比较，并为镜像轴采用正确正负号。
- 在该测试数据上，按半周期错位对齐后，hip_x、hip_y、knee 和 ankle_z 周期相关性较高；hip_z、ankle_y 差异更明显，ankle_x 轴的对应关系较弱。
- CSV 中动作列通过下肢关节名称及机器人 DOF 索引选取，不能把“前若干 action”直接假定为髋/膝/踝顺序。每次增加/调整日志列时应检查 header 与索引映射。

归一化 action 左右均值/标准差不同，不足以证明机器人实际姿态映射不对称，因为各关节 position limits、offset、scale 和坐标符号可能不同。对称性应看映射后的关节目标、实际位置和关键点轨迹，并做时间/相位对齐。

## 6. 不改参考 NPZ 时，如何处理左右不对称

参考 `humanoid_walk_120hz.npz` 自身不是严格镜像数据：例如 hip_z、ankle_x、ankle_z 的左右均值或活动范围存在差别。训练策略同时受参考数据、关节坐标约定、接触动力学、PD 增益、effort saturation 和 AMP 判别器影响。因此动画略不对称并不自动说明 AMP、动作索引或控制频率错误。

建议按以下顺序诊断：

1. **先验映射和参数**：按 joint name 检查左右目标角度、软限位、kp/kd 和 effort limit；不要只比较归一化 action。
2. **分离参考与仿真误差**：对 NPZ 和 CSV 的实际关节位置使用相同关节名，按步态相位/半周期对齐，比较周期、范围和波形误差。
3. **识别饱和与接触影响**：记录 `computed_torque` 与 `applied_torque`、目标角度、实际角度和速度；若两者差值很大，说明 effort clip 参与明显。
4. **再考虑训练目标**：若确认希望策略比样本更对称，可尝试带正确镜像符号和相位延迟的镜像数据增强，或按步态相位定义的对称一致性损失。不要直接惩罚同一时刻左右 action 相等；这会鼓励双腿同相，破坏自然交替步态。

基线阶段应先保留样本和普通 AMP 训练设置，作为对照实验。对称性奖励属于新实验变量，需单独消融，不要混入基线验证。

## 7. 可复查的配置与代码位置

- [环境配置](../../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/humanoid_amp_env_cfg.py)：120 Hz 控制由 `sim.dt=1/240`、`decimation=2` 得到；walk 指向 120 Hz NPZ。
- [环境实现](../../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/humanoid_amp_env.py)：动作 finite 检查、`tanh`、目标角度映射、名称索引、AMP 历史和 torque log。
- [Walk AMP 配置](../../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/agents/skrl_walk_amp_cfg.yaml)：SKRL AMP rollout、epoch、优化器、裁剪和 reward 权重。
- [参考运动文件](../../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/humanoid_walk_120hz.npz)：motion fps 和张量结构。
- [最近测试 torque CSV](../../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/torque_logs_pd-effort/torque_20261025_132158.csv)：240 Hz 物理回调记录。

建议每次比较训练都保存配置快照、checkpoint、测试 CSV 和 reference 文件名，并记录 physics dt、decimation、控制频率、NPZ fps、PD scale、policy clip 设置。这样改变频率或奖励后，才能确认实验之间真正只差预期变量。

## 8. 将哪些基线设计带到 Exo AMP

当前 Exo AMP 已按这套基线采用：

- `sim.dt=1/240 s`、`decimation=2`，使 120 Hz NPZ 对应 120 Hz 策略控制；
- 28 维人体动作和 2 维膝前馈动作都作为无界 Gaussian latent，由环境 `tanh` 到 `[-1,1]`；`clip_actions=False`；
- 保持 USD/PhysX stiffness、damping 与 actuator torque 估算侧一致，并各使用 0.5 缩放；
- AMP policy 使用较低学习率 `1e-5`、`grad_norm_clip=1.0`，非有限 action 报错。

Exo 专属动作拆分和奖励保持不变：28 维人体位置控制 + 2 维双膝辅助 torque，膝 torque scale 仍为 100；人体/外骨骼 action-rate cost、人体 PD 功率奖励、`task_reward_weight/style_reward_weight=0.5/0.5` 保留。Exo AMP 的 `rollouts=32`、`learning_epochs=6`、`mini_batches=4` 也保留，没有为追随 humanoid 的 `16/6/2` 而改动。

频率加倍会改变按“环境步数”定义的训练时间尺度，因此这些未动的训练参数需按新的真实仿真时间理解：32-step rollout 从约 0.533 s 缩短为约 0.267 s；固定 `gamma=0.99` 的折扣半衰期从 60 Hz 下约 1.15 s 变成 120 Hz 下约 0.58 s；同样的 `trainer.timesteps` 代表的模拟秒数减半。action-rate 惩罚也是每个控制步累计，频率变化后其单位时间总效果会变。为了遵循当前“只迁移基线控制设计，不动其它 Exo 参数”的边界，这些值先保持不变；后续若要按相同物理时间比较训练，再单独调整 rollout、折扣和奖励积分尺度并做对照实验。
