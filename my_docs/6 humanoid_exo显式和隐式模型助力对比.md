# 6 humanoid_exo 显式和隐式模型助力对比

更新日期：2026-12-07。本文整理 `humanoid_exo_amp_skeleton` 中基于单一前进行走 motion 的两种膝关节助力建模方式、共同的 AMP 训练框架，以及已完成的仿真对比实验。内容用于论文第二章的算法与模型消融说明；不涉及多任务 MAPPO、域随机化 sim2sim 或 sim2real。

本文按训练时保存的 `params/env.yaml`、`params/agent.yaml`、checkpoint 和现有分析数据记录实验。当前源码和历史运行参数中的 USD 路径有差异，复现说明中单独列出，避免把现在的配置误当成训练当时的配置。

## 1. 对比目标与结论边界

本实验比较同一类人体骨骼行走控制和 AMP 训练框架下的两种助力执行模型：

1. **隐式模型（等效力矩）**：不创建独立外骨骼刚体，将策略产生的左右膝助力力矩直接施加到人体膝关节。
2. **显式模型**：在人体模型上加入左右外骨骼杆件、膝关节和穿戴连接约束，将策略力矩施加到外骨骼膝关节，再经模型约束作用于人体。

该对比关注显式建模后策略能否完成同一单 motion 行走、学习到的双膝助力曲线和人体机械功率估计有何变化。显式外骨骼在这里用于检验助力力矩模型的影响，不代表完成了真实电机辨识或人体代谢实验。

两种方式分别训练了策略，故现有结果是**两个训练完成的联合控制系统的对照**，不是把同一个固定策略切换到两种动力学模型上做严格等条件比较。当前也没有无助力基线、多随机种子或重复实验。因此，现有单次 rollout 可以描述力矩与功率曲线特征，不能据此宣称两模型统计等效，也不能计算相对无助力的人体功率降低率。

## 2. 仿真任务与两种助力模型

两个 Gym 任务共用 `HumanoidExoTorqueEnv` 和 `HumanoidExoTorqueBaseCfg`：

| 任务 ID | 助力施加对象 | 场景组成 |
| --- | --- | --- |
| `Humanoid-Exo-AMP-Skeleton-Direct` | 人体 `knee_y_r`、`knee_y_l` 关节 | 17 自由度人体；没有独立外骨骼 articulation |
| `Humanoid-Exo-Explicit-AMP-Skeleton-Direct` | 右、左 `exo_knee_y_r`、`exo_knee_y_l` 关节 | 同一人体，加左右独立外骨骼 articulation 和穿戴约束 |

隐式模型中，左右策略输出直接作为人体膝关节上的 feed-forward effort。该模型便于观察策略给出的等效膝助力，但不包含独立杆件、外骨骼惯性或人体—外骨骼连接力学。

显式模型将场景中的人体及左右外骨骼注册为三个 articulation。外骨骼各包含一根大腿杆、一根小腿杆和一个可驱动膝关节；左右共四根杆，模型记录的杆件总质量为 1.6 kg。杆件通过 USD 中的被动 D6 连接与人体大腿、小腿相连，重置时环境同步对齐外骨骼根位姿、速度及膝关节状态。训练运行配置把外骨骼膝执行器设为纯力矩控制（`kp=0`、`kd=0`），仿真 effort 上限为 60 N·m；策略给出的力矩范围为 ±10 N·m，所以正常策略输出范围低于该上限。显式模型没有单独建模电机、减速器和转子惯量。

两种模型使用相同的力矩动作定义：

$$
\tau_{exo}^{r,l}=10\tanh(a_{17,18})\;\mathrm{N\cdot m},
$$

其中输出顺序为右膝、左膝。差别在力矩施加的位置和力矩作用所经过的物理模型，而不是两套不同的策略接口。

## 3. 共同的观测、动作与 AMP 训练框架

### 3.1 参考动作和策略输入

两个任务均使用单一前进行走文件 `datas/lafan1/walk2_subject4_120hz.npz`。环境从该 motion 随机选取初始相位；AMP 使用参考 motion 的短历史片段作为风格专家样本。它提供“像该行走动作”的分布约束，并不对每个控制时刻施加逐帧姿态跟踪误差。

人体策略观测为 53 维，沿用原单 motion 骨骼环境的世界坐标轴约定：

| 特征 | 维度 | 说明 |
| --- | ---: | --- |
| 人体关节角 | 17 | Skeleton17 活动自由度，rad |
| 人体关节角速度 | 17 | 对应关节角速度，rad/s |
| 骨盆高度 | 1 | 世界坐标 Z |
| 骨盆朝向切向量与法向量 | 6 | 四元数转换得到的方向表示 |
| 骨盆线速度 | 3 | 世界坐标系 |
| 骨盆角速度 | 3 | 世界坐标系 |
| 左右足相对骨盆的位置 | 6 | 世界轴方向的相对位置，m |
| **合计** | **53** | 不包含独立外骨骼状态 |

AMP 判别器每个运动帧使用同样的 53 维特征，拼接当前帧及前一控制帧，输入维度为 106。外骨骼状态不进入策略观测。

### 3.2 动作与网络

这是一个单策略 actor 同时控制人体和助力，**不是双 actor MAPPO，也不是冻结人体策略加一个外骨骼策略**。动作维度为 19：

- 前 17 维映射为人体关节位置目标，按每个关节的 offset/scale 转换后裁剪到关节范围，再由人体 PD 执行器跟踪。
- 最后 2 维经过 `tanh` 与 10 N·m 幅度缩放，成为右、左膝助力力矩。

策略、value 和 AMP discriminator 使用 `[1024, 512]` 的 ReLU 隐藏层。策略是高斯 actor：训练中使用探索噪声，确定性评估使用策略均值动作。

新任务从原 17 维人体 AMP checkpoint 扩展初始化：

`logs/skrl/humanoid_amp_skeleton/humanoid_amp_skeleton_walk/2026-11-14_21-46-30_amp_torch/checkpoints/agent_200000.pt`

初始化时保留人体策略主干和原 17 个输出；新增两维输出的权重、偏置初始化为零，使初始助力均值为零。value、discriminator 及相应归一化统计也从原 checkpoint 迁移；策略优化器重新初始化。扩展后的 19 维策略随后整体继续训练，人体动作并未冻结。

### 3.3 奖励

环境任务奖励根据人体 PD 力矩估计人体机械功率。对第 j 个关节：

$$
\hat\tau_{h,j}=\mathrm{clip}\left(K_{p,j}(q_j^*-q_j)-K_{d,j}\dot q_j,\; -\tau_{lim,j},\;\tau_{lim,j}\right),
\qquad P_j=\hat\tau_{h,j}\dot q_j.
$$

按关节权重和正、负功率系数组合得到任务成本：

$$
C_h=\sum_j w_j\left[1.2\max(P_j,0)+0.25\max(-P_j,0)\right],
\qquad r_{power}=\frac{1}{1+C_h/1000}.
$$

关节权重按部位设置：髋 X/Y/Z 为 0.8/1.2/0.7，膝 Y 为 1.6，踝 X/Y/Z 为 0.8/1.2/0.7，腰 X/Y/Z 为 0.3/0.6/0.3。AMP 总奖励将任务奖励与风格奖励各设为 0.5：

$$
r=0.5r_{power}+0.5r_{style}.
$$

此任务没有 action-rate cost，也没有把外骨骼功率直接加入奖励。训练期间 TensorBoard 的 `human_power` 对应上述加权成本；它与后面分析中的人体正功率、绝对功率等物理量口径不同。

### 3.4 训练设置

两次训练保存的配置使用相同的算法与主要仿真参数，实验目录不同：

| 参数 | 设置 |
| --- | --- |
| 算法 | skrl AMP，单 actor |
| 随机种子 | 42 |
| 并行环境 | 4096 |
| trainer timesteps | 160000 |
| actor、value、discriminator 隐藏层 | 1024、512，ReLU |
| 学习率 | 1e-5 |
| rollout / epoch / minibatch | 32 / 6 / 4 |
| 物理仿真 / policy 控制频率 | 480 Hz / 120 Hz（每个动作持续 4 个物理步） |
| 回合长度 | 10 s；骨盆低于 0.5 m 时提前终止 |
| 参考动作 | `walk2_subject4_120hz.npz`，随机相位 reset |
| AMP task/style 权重 | 0.5 / 0.5 |

训练入口：

```bash
python scripts/skrl/train_viser.py \
  --task Humanoid-Exo-AMP-Skeleton-Direct \
  --algorithm AMP --headless --num_envs 4096

python scripts/skrl/train_viser.py \
  --task Humanoid-Exo-Explicit-AMP-Skeleton-Direct \
  --algorithm AMP --headless --num_envs 4096
```

## 4. 对比验证实验

### 4.1 数据采集方式

现有分析由 [analyze_assistance.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_exo_amp_skeleton/analyze_assistance.py) 的 `rollout` 模式重新运行策略得到，不是直接把训练 replay 当成最终测试。两侧分别加载各自 160000 步 checkpoint，使用确定性均值动作；设置 seed 42、16 个并行环境，只记录 env 0，以 120 Hz 连续采样 800 步（6.667 s）。分析配置覆盖为 `reset_strategy="random-start"`，即从 motion 起始帧开始。本次时序数据没有 episode reset，但包含 rollout 起始阶段，没有另外裁掉 warm-up。

复现这组采样的命令为：

```bash
python source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_exo_amp_skeleton/analyze_assistance.py \
  --mode rollout --steps 800 --num_envs 16 --device cuda:0
```

| 模型 | 评估 checkpoint |
| --- | --- |
| 隐式 | `logs/skrl/humanoid_exo_amp_skeleton/torque_walk/2026-12-03_21-57-24_amp_torch/checkpoints/agent_160000.pt` |
| 显式 | `logs/skrl/humanoid_exo_amp_skeleton/explicit_torque_walk/2026-12-03_14-04-18_amp_torch/checkpoints/agent_160000.pt` |

每种模型的两个代表性周期由最长无 reset 片段中的右膝屈曲角局部峰值划分。两组周期分别检测，不是把两条轨迹强行对齐；下表范围结束点为开区间：

| 模型 | 周期 1 | 周期 2 |
| --- | --- | --- |
| 隐式 | 0.4833–1.9333 s（1.450 s） | 1.9333–3.5583 s（1.625 s） |
| 显式 | 0.5083–1.9750 s（1.467 s） | 1.9750–3.5750 s（1.600 s） |

两个周期各自的双膝力矩统计如下。峰值和均值均按绝对力矩计算；曲线和更完整的 RMS、有符号均值见对应 `cycle_metrics.csv`。

| 周期 | 膝侧 | 隐式峰值 / 均值（N·m） | 显式峰值 / 均值（N·m） |
| --- | --- | ---: | ---: |
| 1 | 右 | 5.701 / 3.482 | 5.565 / 3.562 |
| 1 | 左 | 4.980 / 2.569 | 5.095 / 2.309 |
| 2 | 右 | 5.793 / 3.291 | 5.762 / 3.334 |
| 2 | 左 | 5.489 / 2.842 | 5.397 / 2.687 |

分析输出按 `analysis_data/implicit/` 和 `analysis_data/explicit/` 分开保存。完整 `timeseries.csv` 是本次原始时序主表；`cycle_1.csv`、`cycle_2.csv` 是周期切片；`cycle_metrics.csv` 和 `summary.json` 保存统计值；`metadata.json` 记录 checkpoint、采样方式和周期区间。

### 4.2 输出信号口径

- `assistance_torque_*_nm` 是经过 `tanh` 与 10 N·m 缩放的策略助力指令。
- `motor_output_torque_*_nm` 是 PhysX `get_dof_actuation_forces()` 读回的直接 effort。显式模型从外骨骼 articulation 读回；隐式模型从人体膝读回等效 effort。它不包含人体 PD 力矩或约束反力，也不是实体电机传感器数据。隐式任务没有单独的电机刚体。
- 人体 17 个关节的 PD 力矩由关节目标、`K_p`/`K_d`、关节状态及力矩上限估算，并排除外骨骼助力。
- 外骨骼机械功率按读回助力力矩乘外骨骼膝角速度计算；隐式模型因无独立外骨骼关节，使用人体膝角速度。`human_positive_power` 与 `human_abs_power` 是人体 17 关节估计机械功率汇总；`human_reward_power` 是训练奖励定义的加权成本。

由于外骨骼是理想纯力矩执行器，本次两种模型的指令与 PhysX effort 读回最大误差均为 0。这个结果说明仿真中读回的直接 effort 与提交指令一致，不能解释为实体电机跟踪精度。

### 4.3 全时段对比结果

下表为 800 帧单次 rollout 的统计，力矩峰值和均值均针对绝对值；功率为时间平均值。

| 指标 | 隐式等效力矩 | 显式外骨骼 | 显式相对隐式 |
| --- | ---: | ---: | ---: |
| 右膝力矩峰值绝对值（N·m） | 5.793 | 5.762 | −0.5% |
| 左膝力矩峰值绝对值（N·m） | 5.489 | 5.397 | −1.7% |
| 右膝平均绝对力矩（N·m） | 3.279 | 3.265 | −0.4% |
| 左膝平均绝对力矩（N·m） | 2.763 | 2.552 | −7.6% |
| 外骨骼正机械功率（W） | 9.589 | 6.793 | −29.2% |
| 外骨骼负功率绝对值（W） | 0.244 | 1.720 | — |
| 外骨骼绝对机械功率（W） | 9.833 | 8.513 | −13.4% |
| 人体正机械功率估计（W） | 69.089 | 73.692 | +6.7% |
| 人体绝对机械功率估计（W） | 139.716 | 147.811 | +5.8% |
| 人体奖励加权功率成本（W） | 114.279 | 122.693 | +7.4% |

结果显示，两种模型学到的膝力矩幅值在这次 rollout 中相近；显式模型的外骨骼绝对机械功率较低，但人体正功率、绝对功率和奖励加权成本的点估计均较高。外骨骼正、负机械功率方向分配也有差异。因此，不能据此说两者输出完全等效，也不能据此说显式模型使人体更省力或更节能。

### 4.4 图表清单

| 图 | 隐式结果 | 显式结果 | 内容 |
| --- | --- | --- | --- |
| 全时段电机/关节力矩 | [motor_output_torque.png](../logs/skrl/humanoid_exo_amp_skeleton/analysis_data/implicit/motor_output_torque.png) | [motor_output_torque.png](../logs/skrl/humanoid_exo_amp_skeleton/analysis_data/explicit/motor_output_torque.png) | 双膝助力指令与 PhysX effort 读回 |
| 代表周期力矩 | [motor_output_torque_cycles.png](../logs/skrl/humanoid_exo_amp_skeleton/analysis_data/implicit/motor_output_torque_cycles.png) | [motor_output_torque_cycles.png](../logs/skrl/humanoid_exo_amp_skeleton/analysis_data/explicit/motor_output_torque_cycles.png) | 两个检测周期内左右膝指令和读回曲线 |
| 膝运动学与功率 | [knee_kinematics_power.png](../logs/skrl/humanoid_exo_amp_skeleton/analysis_data/implicit/knee_kinematics_power.png) | [knee_kinematics_power.png](../logs/skrl/humanoid_exo_amp_skeleton/analysis_data/explicit/knee_kinematics_power.png) | 代表周期内膝角速度、助力力矩、外骨骼功率及人体膝 PD 功率 |
| 整体机械功率 | [mechanical_power.png](../logs/skrl/humanoid_exo_amp_skeleton/analysis_data/implicit/mechanical_power.png) | [mechanical_power.png](../logs/skrl/humanoid_exo_amp_skeleton/analysis_data/explicit/mechanical_power.png) | 全时段与周期范围内的双侧外骨骼功率和人体 17 关节功率 |

全部 CSV、JSON 与图均位于 [`logs/skrl/humanoid_exo_amp_skeleton/analysis_data/`](../logs/skrl/humanoid_exo_amp_skeleton/analysis_data/)；目录只分 `implicit/` 和 `explicit/` 两种模型。

## 5. 当前实验能支持什么，以及还不能支持什么

当前实验可以支持以下描述：

- 两种助力执行模型都能在给定单一 walk motion 的 AMP 任务中完成一段稳定的确定性仿真行走。
- 在各自策略产生的这次测试轨迹中，左右膝力矩幅值整体相近，能够绘制代表周期并定量报告峰值、均值与功率信号。
- 显式模型中的外骨骼膝力矩通过单独 articulation 及其人体连接约束施加；隐式模型则把对应力矩直接施加于人体膝。两种建模方式的物理作用路径不同。

当前证据还不能支持以下结论：

- 不能证明两种模型在统计意义上等效：目前每种模型只有一个 checkpoint、一个 seed、一条 env 0 rollout 和两个周期，没有跨 seed 或多次初始状态分布。
- 不能计算助力相对无助力带来多少人体功率下降：本组验证没有零助力条件。
- 不能把隐式/显式的功率差异单独归因于物理模型：两套模型分别训练，策略参数和模型动力学同时不同。
- 不能将人体 PD 功率估计等同于真实人体肌肉功率或代谢消耗，也不能将 PhysX effort 读回等同于实体电机输出测量。
- 不能据单 motion 结果推断复杂任务泛化或真实外骨骼人体适应效果。

如果要把模型差异写成更强的消融结论，后续应增加无助力对照，并对同一组评估初始相位/随机种子重复测试；报告步态跟踪、成功率和功率指标的均值与离散程度。若要隔离“模型表示”本身的影响，还应明确采用同策略跨模型评估，或采用一致的训练预算与评估条件，并在论文中说明策略是否分别训练。

## 6. 复现实验入口与文件

任务入口和主要实现：

- [humanoid_exo_torque_env.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_exo_amp_skeleton/humanoid_exo_torque_env.py)：动作映射、力矩施加、显式模型同步及人体功率奖励。
- [humanoid_exo_torque_env_cfg.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_exo_amp_skeleton/humanoid_exo_torque_env_cfg.py)：两种任务共用参数和 motion 配置。
- [checkpoint_utils.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_exo_amp_skeleton/checkpoint_utils.py)：17 维人体策略到 19 维人体加助力策略的初始化扩展。
- [analyze_assistance.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_exo_amp_skeleton/analyze_assistance.py)：确定性 rollout、数据采样、周期提取及分析图表。

当前运行参数的记录位置：

- 隐式训练：`logs/skrl/humanoid_exo_amp_skeleton/torque_walk/2026-12-03_21-57-24_amp_torch/params/`。
- 显式训练：`logs/skrl/humanoid_exo_amp_skeleton/explicit_torque_walk/2026-12-03_14-04-18_amp_torch/params/`。
- 分析结果：`logs/skrl/humanoid_exo_amp_skeleton/analysis_data/{implicit,explicit}/`。

历史训练保存的显式 `env.yaml` 使用外部路径 `/home/hy/workspace/humanoid-exo_model/usd/walk_exo_skeleton_body_usd_collision/walk_exo_skeleton_body_usd_collision.usd`。当前工作区 [humanoid_skeleton_exo_19.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/assets/humanoid_skeleton_exo_19.py) 中声明的 USD 路径与历史 `env.yaml` 不同，且声明位置当前不存在该文件。复现历史结果应以对应 run 的保存配置和 USD 资产版本为准；在当前工作区重新训练前应先核对资产路径。
