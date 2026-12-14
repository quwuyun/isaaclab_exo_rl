# 骨骼行走助力消融任务

| 任务 | 助力施加位置 | 日志目录（相对 `logs/skrl`） |
| --- | --- | --- |
| `Humanoid-Exo-AMP-Skeleton-Direct` | 人体 `knee_y_r`、`knee_y_l`，无外骨骼实体 | `humanoid_exo_amp_skeleton/torque_walk` |
| `Humanoid-Exo-Explicit-AMP-Skeleton-Direct` | 显式外骨骼 `exo_knee_y_r`、`exo_knee_y_l` | `humanoid_exo_amp_skeleton/explicit_torque_walk` |

两个任务使用 `humanoid_exo_torque_env.py` 和 `humanoid_exo_torque_env_cfg.py`。
人体观察保持原单 motion 骨骼任务的 53 维，AMP 保持两帧共 106 维；外骨骼状态不进入网络输入。
参考 motion 为 `datas/lafan1/walk2_subject4_120hz.npz`，其余物理、控制频率、终止和人体随机 motion 重置配置继承单 motion 骨骼环境。

策略保持 `53 → 1024 → 512` 的主干，输出由 17 维扩展为 19 维。
前 17 维保持人体 articulation 的原关节顺序和位置控制方式；最后两维依次为右、左膝助力。
环境对原始动作取 `tanh`，助力力矩为 `assistance_torque_scale * tanh(action)`，默认幅度为 10 N·m，在 `_apply_action` 中设置。
显式 USD 的人体、右外骨骼、左外骨骼分别注册为三个 articulation；人体和左右外骨骼膝关节 actuator 配置统一位于 `assets/humanoid_skeleton_exo_19.py` 的 `HUMANOID_SKELETON_EXO_19_CFG`；通过 USD 中原有连接约束相连；重置时同步人体和外骨骼的根部位姿、速度及膝关节状态。

环境任务奖励仅为人体功率奖励：人体力矩估计为 `kp * (target - q) - kd * dq`，按人体驱动器力矩上限裁剪。正功率按 `1.2`、负功率按 `0.25` 计成本，再按 multi-power 任务的 17 个关节权重求和；奖励为 `1 / (human_power / 1000 + 1)`，不包含助力力矩功率或 action-rate cost。
AMP 配置中 `task_reward_weight=0.5`、`style_reward_weight=0.5`，环境内不重复乘权重。训练时不传 `--stage` 即使用此固定权重。
skrl TensorBoard 记录 `human_power`、功率任务奖励，以及 AMP task/style/combined reward。

在项目根目录、Isaac Lab Python 环境中运行：

```bash
python scripts/skrl/train_viser.py --task Humanoid-Exo-AMP-Skeleton-Direct --algorithm AMP --headless
python scripts/skrl/train_viser.py --task Humanoid-Exo-Explicit-AMP-Skeleton-Direct --algorithm AMP --headless
```

`train_viser.py` 在未传 `--checkpoint` 时，会自动读取配置中的 `human_checkpoint`：

```text
logs/skrl/humanoid_amp_skeleton/humanoid_amp_skeleton_walk/2026-11-14_21-46-30_amp_torch/checkpoints/agent_200000.pt
```

迁移时保留原人体策略的全部权重和前 17 维标准差，新增两维输出层权重/偏置为零，初始助力均值为零；训练采样仍有 Gaussian 探索噪声。
同时加载 value、discriminator 和归一化统计，扩展后的策略整体继续训练；策略优化器重新初始化。
传 `--checkpoint <新任务19维checkpoint>` 则恢复新任务模型，不进行 17→19 维迁移。
可使用 `--num_envs`、`--max_iterations` 或 Hydra 的 `env.assistance_torque_scale=...` 覆盖相应配置。

网页回放需要在训练时添加 `--record_motion`，例如：

```bash
python scripts/skrl/train_viser.py \
  --task Humanoid-Exo-Explicit-AMP-Skeleton-Direct \
  --algorithm AMP --headless --num_envs 4096 \
  --record_motion --record_motion_env_id 0 --record_motion_frames 2400
```

显式任务默认同时录制人体 `robot` 和左右外骨骼 `exo_r`、`exo_l` 的几何、刚体位姿及关节位置；
绿色参考动作仍只包含人体。等效力矩任务继续只录制人体。两个任务都会保存左右助力力矩，
网页力矩圆环的满量程取自 `assistance_torque_scale`。其他任务的单对象录制方式保持一致，旧 NPZ 可继续读取。
若手动指定 `--record_motion_asset exo_r` 或 `exo_l`，则只录制指定的一侧。

```bash
python scripts/viser_replay.py --logdir logs/skrl/humanoid_exo_amp_skeleton --port 8080
```

录制文件保存在各次训练目录的 `replay/` 下，每个 checkpoint 保存后采集后续训练片段。
旧显式任务的 NPZ 没有外骨骼位姿，无法仅补几何恢复完整回放；需要使用 checkpoint 在仿真中重新采集。

## 助力分析

`analyze_assistance.py` 对比隐式（等效力矩）和显式外骨骼模型，默认输出到
`logs/skrl/humanoid_exo_amp_skeleton/analysis_data/`。

在 Isaac Lab Python 环境中运行，分别加载默认的两个 `agent_160000.pt` 重新仿真：

```bash
python source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_exo_amp_skeleton/analyze_assistance.py \
  --mode rollout --steps 800 --num_envs 16 --device cuda:0
```

每种模型记录 env 0，以确定性策略均值动作测试；控制步长为 120 Hz，800 步约 6.7 秒。
可用 `--torque_checkpoint`、`--explicit_checkpoint` 指定其他模型，用 `--output_dir` 指定输出目录。
推理时跳过 AMP 训练用的专家数据和回放缓冲初始化，不修改训练配置。

```text
analysis_data/
├── implicit/                       # 隐式／等效力矩模型
│   ├── timeseries.csv              # 本次完整测试时序数据
│   ├── cycle_1.csv, cycle_2.csv     # 两个代表性周期的数据切片
│   ├── motor_output_torque.png     # 完整时序电机输出与指令力矩图
│   ├── motor_output_torque_cycles.png # 两个周期的电机输出与指令图
│   ├── knee_kinematics_power.png   # 膝角速度、助力力矩和功率曲线
│   ├── mechanical_power.png        # 整体外骨骼和人体机械功率
│   ├── cycle_metrics.csv           # 每周期峰值、均值、RMS 与功率指标
│   ├── metadata.json               # 源文件、频率、周期范围、力矩来源
│   └── summary.json                # 全时段和周期统计
└── explicit/                       # 显式模型，文件名与 implicit 相同
```

**实际测试保存的数据对应 `implicit/timeseries.csv` 和 `explicit/timeseries.csv`**。
`cycle_1.csv` 和 `cycle_2.csv` 是各自完整时序的子集，保留原始 `sample_index` 和 `time_s`，
新增 `phase_percent`；周期索引范围在 `metadata.json` 中说明，结束索引不包含在内。
各自的 `cycle_metrics.csv` 给出双膝两周期的绝对峰值、绝对均值、有符号均值和 RMS，
`metadata.json` 记录本模型使用的 checkpoint、任务和采样信息。
分析目录只生成 `implicit/` 和 `explicit/`，重新运行时覆盖对应结果；
需要保留另一次测试时，可通过 `--output_dir` 指定新的输出目录。

力矩分别记录为：

- `assistance_torque_right_nm/left_nm`：策略动作经过 `tanh` 和幅度缩放后的助力指令。
- `motor_output_torque_right_nm/left_nm`：PhysX `get_dof_actuation_forces()` 读回的直接施加 effort。
  显式模型从左右外骨骼 articulation 读取；隐式模型从人体膝读取等效助力 effort。
  该读数与人体 PD 力矩分开，不使用混合了 PD 的 `robot.data.applied_torque`。
- `human_pd_torque_<joint>_nm`：人体各关节按任务公式和限幅计算的 PD 力矩估计。

显式外骨骼当前 `kp=kd=0`、纯力矩控制，策略幅度为 ±10 Nm，外骨骼 effort 限幅为 ±60 Nm，
没有额外电机动态，所以输出 effort 与指令通常重合。这里的“电机输出”是仿真关节端施加的力矩，
不是实体电机传感器测量或约束反力；隐式模型没有独立电机实体。
分析脚本会检查显式电机 `kp=kd=0`，避免将非零隐式 PD 驱动混入输出含义。

外骨骼机械功率优先使用读回力矩乘自身关节角速度，隐式模型乘人体膝角速度；
`command_power_*_w` 另存指令力矩估算值。人体机械功率按任务的 PD 力矩估计计算，
`human_signed_power_w` 为净功率、`human_positive_power_w` 为正功率之和、`human_abs_power_w` 为绝对功率之和；
`human_reward_power_w` 是奖励使用的关节权重和正负功率系数加权成本。

已有训练回放可以快速分析：

```bash
python source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_exo_amp_skeleton/analyze_assistance.py \
  --mode replay
```

旧 NPZ 只保存 `exo_torques` 指令，没有单独电机输出、人体驱动器力矩或 PD target。
此时输出力矩和人体功率列留空，电机图明确显示“未记录输出”，虚线仅绘制指令；外骨骼功率标为 `command_estimate`。
默认旧回放来自 `checkpoint_000144000.npz`，是训练片段，不能作为最终 `agent_160000.pt` 独立测试。
可用 `--torque_replay`、`--explicit_replay` 指定其他输入。

训练后的模型使用标准 `scripts/skrl/play.py --task <任务ID> --algorithm AMP --checkpoint <19维checkpoint>` 回放。
显式模型配置位于 `assets/humanoid_skeleton_exo_19.py`，加载
`/home/hy/workspace/humanoid-exo_model/usd/walk_exo_skeleton_body_usd_collision/walk_exo_skeleton_body_usd_collision.usd`。
