# Exo Skeleton 双 Actor 任务与训练管线

本文梳理当前 `exo_skeleton_mappo` 包中的两个双 actor 任务：完整运动观测版 `Exo-Skeleton-MAPPO-Direct` 和精简外骨骼观测版 `Exo-Skeleton-MAPPO-Diffstate-Direct`。两者都在同一个 17 自由度人体上训练人体残差 actor 与外骨骼力矩 actor；没有独立的外骨骼刚体模型。显式建模外骨骼的 `humanoid_exo_amp_skeleton` 是另一项消融任务，不属于本文这两个注册项。

## 1. 代码入口与任务注册

任务注册位于 `source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_skeleton_mappo/__init__.py`：

| Gym 任务 ID | 环境类 | 环境配置 | skrl 配置 |
| --- | --- | --- | --- |
| `Exo-Skeleton-MAPPO-Direct` | `ExoSkeletonMappoEnv` | `ExoSkeletonMappoEnvCfg` | `skrl_mappo_amp_cfg.yaml` |
| `Exo-Skeleton-MAPPO-Diffstate-Direct` | `ExoSkeletonMappoDiffstateEnv` | `ExoSkeletonMappoDiffstateEnvCfg` | `skrl_mappo_amp_diffstate_cfg.yaml` |

环境主体位于同目录的 `exo_skeleton_mappo_env.py` 和 `exo_skeleton_mappo_diffstate_env.py`。任务专用训练适配器及 learner 位于 `agents/runner.py` 和 `agents/mappo_amp.py`；训练入口为仓库根目录的 `scripts/skrl/train_exo_viser.py`。

## 2. 两个环境共用的动力学与配置

两个配置文件大部分相同，使用 `HUMANOID_SKELETON_17_CFG` 的人体骨架和同一组 MotionLib 动作。当前关键环境参数如下：

| 参数 | 当前值 | 作用 |
| --- | --- | --- |
| 人体自由度 | 17 | 左右髋、膝、踝共 14 DOF，加腰部 3 DOF |
| 仿真频率 | 480 Hz (`dt=1/480`) | PhysX 单步频率 |
| 控制频率 | 120 Hz (`decimation=4`) | actor 每次动作持续 4 个物理步 |
| 每回合长度 | 20 秒 | `episode_length_s` |
| 默认并行环境数 | 4096 | 可用 `--num_envs` 覆盖 |
| 提前终止 | 开启 | pelvis 高度低于 0.5 m 视为跌倒 |
| AMP 历史 | 10 × 53 = 530 维 | 10 帧、每帧 53 维局部运动特征 |
| 参考身体 | `pelvis` | reset、目标跟踪及 AMP 的参考根身体 |
| 外骨骼关节 | `knee_y_r`, `knee_y_l` | 按名称解析关节索引，输出左右膝前馈力矩 |

当前引用 26 个 AMC motion 文件：`walk1` 至 `walk10`，`long_walk1` 至 `long_walk3` 及其镜像，`walk_start_stop1/4`，以及左右转弯各 4 个片段。参考动作采样权重依次为：普通 walk 1.0、long walk 3.0、start/stop 2.5、turn 2.5。reset 使用单独的 `motion_reset_weight`：前 5 个 walk 权重为 1.0，`walk_start_stop4` 为 0.5，其余为 0。`reset_strategy="random"`。

MotionLib 使用的 MJCF 当前写成绝对路径 `/home/hy/workspace/humanoid-exo_model/mjcf/walk_skeleton_body_usd_collision.xml`。迁移机器或目录后，需要确认该路径以及 `datas/amc` 下的动作文件存在；motion 列表、关节顺序和 USD 必须对应同一骨架。

### 目标跟踪

目标初始距离范围为 0–5 m，初始方向半角为 10°；目标计时器在 5–10 秒间采样。到达阈值为 `0.4**0.4` m，到达后剩余计时缩短到 0.3 秒，不因到达目标直接结束回合。目标速度为 1.0 m/s，减速距离 1.5 m。位置、速度和朝向奖励权重分别为 0.5、0.4、0.1；对应误差 scale 为 0.5 和 4.0。红色朝向标记、目标标记和膝力矩环由 cfg 控制，后者只在有 GUI 时显示，不参与观测、奖励或物理计算。

## 3. 角色、观测与动作

| 接口 | 完整观测版 | Diffstate 版 | 含义 |
| --- | ---: | ---: | --- |
| Human actor observation | 55 | 55 | 人体 53 维局部运动特征 + 目标相对位置 2 维 |
| Exo actor observation | 55 | 43 | 见下方两种定义 |
| Human actor action | 17 | 17 | 人体残差 actor 的原始 Gaussian action |
| Exo actor action | 2 | 2 | 左右膝的原始 Gaussian action |
| 每个 critic 的 shared state | 58 | 58 | Human 55 维观测 + 当前外骨骼力矩 2 维 + 目标剩余时间 1 维 |
| AMP discriminator observation | 530 | 530 | 10 帧 × 53 维人体运动特征，不含目标与外骨骼动作 |

53 维单帧人体运动特征为：关节位置 17、关节速度 17、pelvis 高度 1、pelvis 朝向切向/法向 6、pelvis 线速度 3、pelvis 角速度 3、双足相对 pelvis 位置 6。后四组 3D 向量在观测输出前统一旋转到最新 pelvis 朝向的水平局部坐标系。Human actor 再收到 pelvis 朝向局部坐标系下的目标相对位置 2 维。AMP 判别器只使用 53 维运动特征的历史序列，和 actor 的目标条件观测分开。

完整观测版 exo actor 接收 53 维局部运动特征，再拼上当前左右膝力矩 2 维；不接收目标 XY。

Diffstate 版的 `compute_exo_obs` 是 TorchScript 函数，从已经 heading-localize 的 55 维人体观测中选出 43 维：

| 顺序 | 维数 | 特征 |
| --- | ---: | --- |
| 1 | 14 | 下肢 14 个关节角度 |
| 2 | 14 | 下肢 14 个关节角速度 |
| 3 | 6 | 左右足相对 pelvis 位置 |
| 4 | 6 | pelvis tangent/normal 姿态向量 |
| 5 | 3 | pelvis 角速度 |

它去掉 pelvis 高度 1、线速度 3、背部关节角度与角速度 6、目标相对位置 2，以及完整版 exo observation 中的膝力矩 2。此精简只改变 exo actor 的输入；human observation、AMP 的 530 维历史和两个 critic 的 58 维 state 均保持不变。

### 动作到人体和外骨骼力矩

冻结的人体基础策略输出原始控制量 `u_base`，Human actor 输出残差 `u_residual`。环境先将残差按 scale 加到基础输出，再执行 `tanh` 和关节限位映射：

```text
human_command = tanh(u_base(human_obs) + human_residual_scale * u_residual)
joint_target = joint_midpoint + joint_half_range * human_command
```

默认 `human_residual_scale=0.05`。`u_residual` 是未乘系数、未过 tanh 的 17 维网络 action，CSV 记录的是这个 raw residual。人体位置目标仍由冻结策略和残差共同决定。

外骨骼动作经过 `tanh` 后乘以力矩 scale，并按 `knee_y_r`、`knee_y_l` 的顺序作为人体膝关节前馈力矩：

```text
exo_command = tanh(exo_action)          # 每侧 [-1, 1]
exo_torque = exo_effort_scale * exo_command  # 默认上限 5 Nm
```

基础策略和两个新 actor 的最后一个 policy 均值层初始化为零。新 actor 的初始确定性均值为零，但 Gaussian 采样带有探索噪声；因此训练中的残差 action 和助力不会严格为零。`--validate-only` 默认把两种 action scale 设为 0，用于检查基座策略及环境/learner 接口。

## 4. 奖励定义

两类任务环境沿用 multi 的目标跟踪 reward。`r_track` 由位置、朝目标速度和面向目标三项组成，权重为 0.5、0.4、0.1；位置项为 `exp(-0.5 * distance_squared)`，速度项为 `exp(-4 * velocity_error_squared)`，朝向项在靠近目标时自动放宽。目标位置与速度均按 pelvis 水平运动计算。

人体功率项与 `Humanoid-AMP-Skeleton-Multi-Power-Walk-Direct` 使用相同函数和参数。先从执行器总计算力矩中去掉外骨骼前馈力矩，并限幅，得到人体 PD 力矩估计：

```text
tau_human = clamp(computed_torque - joint_effort_target, -joint_effort_limits, joint_effort_limits)
P_j = tau_human_j * joint_velocity_j
C = sum_j weight_j * (1.2 * max(P_j, 0) + 0.25 * max(-P_j, 0))
r_power = power_reward_weight / (1 + C / power_reward_scale)
```

当前 `power_reward_weight=1.0`、`power_reward_scale=1000.0`。对称关节权重为：髋 X/Y/Z `0.8/1.2/0.7`，膝 Y `1.6`，踝 X/Y/Z `0.8/1.2/0.7`，腰 X/Y/Z `0.3/0.6/0.3`。这里是排除助力后的执行器 PD 力矩估计，并非人体生理代谢能量的直接测量。

Human 环境奖励保持 power 任务的形式：

```text
r_human_env = r_track + r_power + r_human_action_rate
r_human_action_rate = -0.1 * mean(max(abs(a_human_t - a_human_t-1) - 0.2, 0)^2)
```

动作变化惩罚作用于经过 `tanh` 的最终人体动作；回合第一步不惩罚动作变化。外骨骼获得同一人体功率 reward、一小部分 tracking shaping，以及 `tanh` 外骨骼动作的相邻步变化成本：

```text
r_exo_env = r_power + 0.10 * r_track - 0.05 * mean((a_exo_t - a_exo_t-1)^2)
```

外骨骼成本不除以 `dt`，也没有独立的力矩幅值惩罚；输出幅值由 `exo_effort_scale` 限制。`exo_task_reward_weight=0.10` 和 `exo_action_rate_weight=0.05` 可在环境配置中调整。

环境只提供上述两种 role-specific environment rewards。MAPPO-AMP learner 再将 Human 环境奖励与 AMP 风格奖励组合；exo role 不加 AMP：

```text
r_human = 0.5 * r_human_env + 0.5 * r_style
r_style = -2 * log(max(1 - sigmoid(discriminator(amp_obs)), 1e-4))
r_exo = r_exo_env
```

## 5. MAPPO-AMP learner

`agents/runner.py` 是任务本地的 skrl `Runner` 适配器，不改动安装的 skrl 或 multi/power 任务。它读取环境的 agent spaces，分别建立 `human`、`exo` 两套 policy 和 value 网络：

- 两个 Gaussian actor 各自读取对应角色的 observation。每个 actor 和自己的 critic 参数独立。
- 每个 critic 都读取同一份 58 维 centralized state；训练时集中利用状态，执行时 actor 只看本地 observation。
- 两个角色各有独立 rollout memory、GAE/return、PPO loss、optimizer 和 observation scaler。
- 一个任务共享 AMP discriminator、AMP observation scaler、专家 motion pool 和 replay pool；AMP 状态只放入 human rollout。

`MAPPOAMP` 基于 skrl `MAPPO`，自行实现 transition 存储、reward 合成、GAE、PPO 更新及 AMP discriminator 更新。每轮 rollout 结束时，Human PPO 使用 task/style 组合 reward，exo PPO 使用自己的 environment reward；随后更新 discriminator。跌倒或超时处会停止 GAE 递推，当前 `time_limit_bootstrap=false`。

### 从基础模型初始化和续训

新训练时 `--human_checkpoint` 指向训练好的 multi_power checkpoint：

- 冻结人体策略及其观测 scaler 从该 checkpoint 加载，之后不更新。
- AMP discriminator 和 AMP state scaler 从同一 checkpoint 加载，并在 exo 训练中继续训练。
- Human residual actor 的 actor observation scaler 从 baseline 加载；actor 权重本身为新初始化。
- Exo actor、两个 critic、critic/shared-state scalers 和 MAPPO optimizers 新初始化。
- 不迁移原 multi_power 的 value network 或 optimizer，因为双 actor critic 使用不同输入和优化方式。

双 actor 训练的 checkpoint 由 `--checkpoint` 恢复，必须包含 `human` 与 `exo` 两个 role。它不代替 frozen baseline，因此续训仍需 `--human_checkpoint` 指定同一个人体基础模型，并保持 residual/effort scale 等环境动作语义一致。`--human_checkpoint` 是冻结基座和 AMP 初始化；`--checkpoint` 是双 actor MAPPO-AMP 续训状态。

### YAML 训练参数

两份配置的 PPO/AMP 算法参数相同：

| 分组 | 参数 | 值 |
| --- | --- | --- |
| actor/critic | 每层宽度 | `[512, 256]`，ReLU，policy/value 分开 |
| Gaussian policy | 初始 log std | `-2.9`，可学习；裁剪范围 `[-8.0, -1.5]` |
| MAPPO rollout | `rollouts` | 32 个控制步/环境后优化 |
| MAPPO PPO | epoch / mini-batch | 6 / 4 |
| MAPPO 折扣 | `discount_factor`, `lambda` | `0.99`, `0.95` |
| MAPPO optimizer | learning rate | `1e-5` |
| MAPPO PPO clip | ratio / value | `0.2` / `0.2`，value clipping 开启 |
| MAPPO value loss | `value_loss_scale` | `2.5` |
| MAPPO entropy | `entropy_loss_scale` | `0.0` |
| AMP discriminator | 隐藏层 | `[1024, 512]`，ReLU，输出 1 logit |
| AMP memory | motion pool / replay pool | `200000` / `1000000` |
| AMP sampling | 专家刷新 / batch 上限 | 每 rollout `512` / 每 mini-batch `4096` |
| AMP optimizer | learning rate / grad clip | `1e-5` / `1.0` |
| AMP reward | human task/style 比例 | `0.5` / `0.5` |
| AMP loss/reward | loss scale / reward scale | `5.0` / `2.0` |
| AMP regularization | logit / gradient penalty / weight decay | `0.05` / `5.0` / `1e-4` |
| Logging | write interval | `100`；checkpoint interval `auto` |
| Trainer | random seed / class | `42` / `SequentialTrainer` |

AMP discriminator 跟随 Human 的 6 epochs × 4 mini-batches 更新，每个 rollout 共 24 次小批量更新。AMP 专家池在开始时随机初始化到配置容量，每轮再刷新 512 个专家样本；实际策略历史写入最多 100 万容量的 replay pool。

两个 YAML 之间当前只有实验目录和总训练 timesteps 不同：

| 任务 | 配置目录 | `trainer.timesteps` |
| --- | --- | ---: |
| 完整观测 | `exo_skeleton_mappo` | `402400` |
| Diffstate | `exo_skeleton_mappo_diffstate` | `600000` |

## 6. 训练、验证与续训管线

训练入口先由 `--task` 选择环境和它注册的 YAML，再创建 Direct MARL 环境和 `SkrlVecEnvWrapper`，通过 `ExoAMPRunner` 建立两个 actor/critic。新训练加载 `--human_checkpoint`；提供 `--checkpoint` 时则恢复双 actor。运行日志目录形如 `logs/skrl/<experiment_directory>/<时间>_mappo_amp/`，其中包含 `params/env.yaml`、`params/agent.yaml`、checkpoint 与 TensorBoard 记录。

完整观测版训练：

```bash
python scripts/skrl/train_exo_viser.py \
  --task Exo-Skeleton-MAPPO-Direct \
  --human_checkpoint /path/to/multi_power/checkpoints/agent_xxxxxx.pt \
  --num_envs 4096 --headless
```

Diffstate 版训练：

```bash
python scripts/skrl/train_exo_viser.py \
  --task Exo-Skeleton-MAPPO-Diffstate-Direct \
  --human_checkpoint /path/to/multi_power/checkpoints/agent_xxxxxx.pt \
  --num_envs 4096 --headless
```

只检查环境、空间、模型加载与 transition 接口，不执行 optimizer 更新：

```bash
python scripts/skrl/train_exo_viser.py \
  --task Exo-Skeleton-MAPPO-Direct \
  --human_checkpoint /path/to/multi_power/checkpoints/agent_xxxxxx.pt \
  --num_envs 2 --validate-only --headless
```

`--validate-only` 默认令 `human_residual_scale` 和 `exo_effort_scale` 为 0；命令行显式传入 scale 可覆盖默认。可用 `--validate_steps` 改验证步数。普通训练默认采用环境配置中的 `0.05` 残差系数与 `5.0 Nm` 助力上限。`--max_iterations N` 会将 trainer timesteps 设为 `N * rollouts`。

双 actor 续训示例：

```bash
python scripts/skrl/train_exo_viser.py \
  --task Exo-Skeleton-MAPPO-Direct \
  --human_checkpoint /path/to/multi_power/checkpoints/agent_xxxxxx.pt \
  --checkpoint /path/to/exo_run/checkpoints/agent_xxxxxx.pt \
  --num_envs 4096 --headless
```

标准版和 Diffstate 版的 exo actor 输入维度不同，应从相同任务生成并恢复双 actor checkpoint。Diffstate 配置的不同 log directory 也用于隔离实验结果。

## 7. 记录与可视化

- TensorBoard/checkpoint 由 skrl experiment logger 负责；训练入口另将实际环境和 agent 配置 dump 到每次 run 的 `params/`。
- 膝力矩绿色圆环是 GUI render callback 的显示辅助，不参与训练计算；`--no-show_exo_torque_marker` 可关闭。
- 环境 CSV 力矩记录只在单环境或 GUI 渲染场景下开启。CSV 同行包含时间/step、人体关节 `applied_torque`、14 个下肢关节的位置/速度/最终人体动作、左右 exo tanh action、对应的人体力矩估计和 17 维 raw residual action。4096 环境 headless 训练默认不会开启这份 CSV。
- `--record_motion` 是可选的单环境轨迹记录，会在 checkpoint 后额外记录所选环境，随后可用仓库 `scripts/viser_replay.py` 离线浏览；它不会启动 Viser 服务。`--record_motion_frames` 的单位是控制步，采样保存频率最高约 30 Hz。该记录会读取并缓存额外状态，会增加训练开销，不属于 PPO/AMP 更新所必需的步骤。

## 8. 需要保持一致的约束

1. `human_checkpoint` 必须是 55 输入、17 输出，且包含与当前 53 维/10 帧 AMP 定义兼容的 discriminator 和 scaler 的 multi_power checkpoint。
2. 人体资产、MotionLib 使用的 MJCF、AMP 动作 NPZ 应表示同一个关节/body 结构；换机器时检查绝对路径。
3. 更换基础模型或调整 `human_residual_scale`、`exo_effort_scale` 后，评估和续训都要使用相同语义；双 actor checkpoint 本身不携带冻结基座模型。
4. 两种 exo actor observation shape 不同，标准版与 Diffstate checkpoint 不应交叉加载。
5. 当前算法将 AMP 只加到 human role。外骨骼通过共享的人体功率项、较轻的目标跟踪项和动作变化成本获得学习信号；它没有独立 AMP discriminator，也没有显式能量幅值成本。
