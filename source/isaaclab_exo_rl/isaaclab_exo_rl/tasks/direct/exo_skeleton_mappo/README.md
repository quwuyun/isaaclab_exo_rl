# Exo skeleton MAPPO task

## 1. 任务与基础 checkpoint

任务 ID：`Exo-Skeleton-MAPPO-Direct`。

本任务由原 `humanoid_exo_amp_skeleton` 更名为 `exo_skeleton_mappo`。原 `exo_amp_skeleton` 更名为 `humanoid_exo_amp_skeleton`（`Humanoid-Exo-AMP-Skeleton-Direct`），预留给外骨骼在人体上显式建模的消融，暂不改其环境内容。

在训练完成的 `Humanoid-AMP-Skeleton-Multi-Power-Walk-Direct` checkpoint 上冻结人体基础策略，再同时训练人体残差 actor 与外骨骼等效力矩 actor。两角色控制同一个17自由度人体，外骨骼没有额外的实体模型。

基础模型路径预留在 `exo_skeleton_mappo_env_cfg.py`：

```python
human_checkpoint: str = ""  # 填入最终 multi_power checkpoint 的绝对路径
```

也可在启动时覆盖，命令行优先于环境配置：

```bash
python scripts/skrl/train_exo_viser.py \
  --human_checkpoint /path/to/multi_power/checkpoints/best_agent.pt \
  --num_envs 4096 --headless
```

路径未设置时直接报错，不自动选择其他实验的 checkpoint。
`--human_checkpoint` 用于冻结基策略以及新训练的 AMP 初始化；`--checkpoint` 用于续训双角色模型，两者用途不同。双角色 checkpoint 不包含冻结基策略，因此续训必须继续指定同一个基础模型，并保持原动作 scale。

冻结模型需要55维输入、17维输出；AMP 输入与基线判别器也必须匹配，当前为10帧×53维=530维。策略和判别器权重使用 PyTorch 严格加载；应由使用者选择最终 multi_power 模型。冻结策略与膝力矩圆环工具位于本任务的 `utils/` 目录。

## 2. 动作和动力学

人体冻结基础网络输出原 Gaussian 均值 `u_base`，人体新 actor 输出残差 `u_residual`：

```text
a_h = tanh(u_base(o_h) + human_residual_scale * u_residual(o_h))
q_target = joint_midpoint + joint_half_range * a_h
```

残差加在原 `tanh` 之前，保留原人体动作定义。冻结网络和它的观测归一化器都不更新；残差 actor 是一个新网络，只更新残差参数。默认 `human_residual_scale=0.05`。

外骨骼新 actor 输出两膝动作：

```text
a_e = tanh(u_exo(o_e))
tau_e = exo_effort_scale * a_e
```

默认 `exo_effort_scale=5.0 Nm`，按 `knee_y_r`、`knee_y_l` 名称映射，避免依赖关节索引。`_apply_action()` 先设置人体17关节的位置目标，再设置两膝的前馈力矩。隐式执行器将 PD 驱动与前馈力矩共同作用于人体。GUI 默认在骨盆前方箭头旁显示两个膝关节绿色圆环：圆环位于膝轴（局部 Y）法平面内，半径按 `abs(exo_effort)/5 Nm × 5 cm` 缩放；零力矩隐藏。它只用 env 0 的渲染回调以最多30 Hz更新，不进入物理或训练观测。训练/播放可用 `--no-show_exo_torque_marker` 关闭。

两名 actor 的最后一个均值输出层初始化为0，因此确定性初始输出为零残差、零助力。训练采样存在 Gaussian 探索噪声，故训练初始每个采样动作不保证严格为零。

## 3. 观测与集中式状态

| 输入 | 维度 | 内容 |
| --- | ---: | --- |
| 冻结人体策略 | 55 | 原53维身体特征＋骨盆朝向局部系下的2维目标偏移 |
| 人体残差 actor | 55 | 与冻结人体策略相同 |
| 外骨骼 actor | 55 | 53维身体特征＋上一步两膝助力力矩，不包含目标XY |
| 两个 critic | 58 | 55维人体观测＋上一步两膝助力力矩＋目标剩余更新时间 |
| AMP 判别器 | 530 | 10帧×53维身体特征，不含目标与外骨骼动作 |

`_get_observations()` 复用 multi 的观测计算与朝向局部化，同时更新一次共享 AMP 历史，写入 `extras["amp_obs"]`。两角色共享人体运动，不需要两份 AMP 历史或两个判别器。

`_get_states()` 仅提供集中式 critic 的训练信息，actor 推理不读取该状态。目标计时器表示距离下次随机更新目标还有多少秒，不表示到达目标所需时间。

## 4. 奖励

目标跟踪 `r_tracking` 与 multi_power 的原 multi 部分相同：位置、朝目标速度、面向目标三项的权重为0.5、0.4、0.1。初始目标沿用 power 的重置朝向扇区和 motion reset 权重；后续目标按独立5–10秒计时器更新，首次进入容差后将剩余计时缩短至0.3秒，目标到达本身不终止回合。

功率函数和17关节权重直接复用 multi_power：

```text
P_j = tau_h,j * qdot_j
C = sum_j w_j * (1.2 * max(P_j, 0) + 0.25 * max(-P_j, 0))
r_power = power_reward_weight / (1 + C / power_reward_scale)
```

为了避免把外骨骼输出计为人体功率，人体力矩估计为：

```text
tau_h = clamp(computed_torque - joint_effort_target, -joint_effort_limits, joint_effort_limits)
```

先去除前馈助力，再限幅。助力为0时与 multi_power 的 `applied_torque` 估计一致。隐式执行器没有提供精确的实际 PD 驱动力矩读数，这里是其 PD 力矩估计，不是生理代谢功率测量。

环境返回两个角色不同的奖励：

```text
r_human_action_rate = -action_rate_weight * mean(max(abs(a_h,t - a_h,t-1) - action_rate_threshold, 0)^2)
r_human_env = r_tracking + r_power + r_human_action_rate
cost_action_rate = mean((a_e,t - a_e,t-1)^2)
r_exo = r_power + 0.10 * r_tracking - 0.05 * cost_action_rate
```

人体功率奖励的权重、尺度和关节权重直接复制 power 配置，当前 `power_reward_weight=1.0`、`power_reward_scale=1000`。人体动作变化项也复用 power 函数与配置，当前阈值0.2、权重0.1，作用于基座与残差合成后经过 `tanh` 的人体动作。外骨骼平滑项使用 `tanh` 后、乘Nm之前的外骨骼动作，与力矩上限解耦。两者均按相邻控制步差分计算，不除以dt；重置后的首步不施加动作变化惩罚。

人体 learner 再与 AMP 风格奖励组合，保持 multi_power 默认形式：

```text
r_human = 0.5 * r_human_env + 0.5 * r_style
r_style = -2 * log(max(1 - sigmoid(discriminator(amp_history)), 1e-4))
```

外骨骼直接使用 `r_exo`，不加入 AMP。两个角色都通过 PPO 的 clipped surrogate 更新；人体额外的 AMP 判别器负责提供风格奖励。

## 5. Learner、样本与初始化

任务使用本目录的 `agents/runner.py`、`agents/mappo_amp.py` 和 `agents/skrl_mappo_amp_cfg.yaml`，不修改安装的 skrl 算法或其他任务。

两个 actor 各自读取本地观测，两个独立 critic 读取同一58维状态，是集中式训练、分散式执行的 MAPPO 结构。人体与外骨骼有各自的 rollout memory、return、advantage、PPO loss 和优化器；一个角色的 reward 不会直接混入另一角色的 GAE。

AMP motion列表、权重、采样、重置、10帧窗口和局部化直接复用当前 multi_power。参考池200000、replay池1000000、每rollout刷新512个专家窗口、判别器每组最多4096个窗口；按人体6个epoch×4个mini-batch更新，每rollout默认24次判别器更新。判别器网络1024/512、损失和风格奖励系数与当前 multi_power 一致，学习率1e-5。

判别器使用独立Adam优化器和梯度裁剪1，因此优化步骤与原单actor AMP的联合优化器并非逐数值相同；样本定义、容量、更新次数、奖励和损失形式保持一致。

新训练从基础 checkpoint 迁移：冻结人体policy和它的归一化、判别器、AMP归一化、人体残差actor的初始观测归一化。残差actor均值头为零，两个新critic和优化器独立初始化，不复用原单actor价值网络。训练过程中判别器继续学习，基础人体策略继续冻结。

GAE在跌倒和回合截断处停止递推；当前 `time_limit_bootstrap=False` 与 multi_power 配置一致，不跨重置回合传播优势。

## 6. 环境一步执行流程

```text
_get_observations -> human/exo各自actor
    -> _pre_physics_step: frozen base + human residual; exo action -> Nm
    -> _apply_action: joint position targets + knee effort targets
    -> 4个物理步
    -> _get_dones: 共同跌倒/超时
    -> _get_rewards: human沿用power完整奖励；exo使用human power、tracking与自身action变化项
    -> 对结束环境reset并清零外骨骼历史
    -> _get_observations: 下一状态与共享AMP历史
    -> learner记录两角色transition与共享state
    -> rollout结束: AMP风格奖励、各角色GAE/PPO、共享判别器更新
```

自定义 `reset()` 的 `scene.write_data_to_sim()` 和 `sim.forward()` 用于补齐当前 Isaac Lab MARL reset 的初始运动学刷新，保留该过程以复现基线初始观测。

## 7. 基线检查、记录与评估

零残差、零助力播放：

```bash
python source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_skeleton_mappo/scripts/play_humanoid_exo_baseline.py \
  --checkpoint /path/to/multi_power/checkpoints/best_agent.pt \
  --num_envs 4
```

仅构建和采集少量transition，不执行PPO或判别器优化：

```bash
python scripts/skrl/train_exo_viser.py \
  --human_checkpoint /path/to/multi_power/checkpoints/best_agent.pt \
  --num_envs 2 --validate-only --headless
```

`--validate-only` 默认将两动作scale设为0，可显式覆盖；普通训练默认scale统一来自env cfg。

红色朝向箭头、蓝色目标柱默认开启，headless不创建；`--no-show_heading_marker` / `--no-show_goal_marker` 关闭对应显示。
`train_exo_viser.py` 是唯一的 exo 训练入口。省略 `--headless` 时 Isaac Sim 打开实时视窗；加 `--headless` 可关闭实时渲染，`--no-show_heading_marker` 和 `--no-show_goal_marker` 可分别隐藏红色朝向箭头与蓝色目标杆。轨迹录制单独由 `--record_motion` 启用，默认关闭；它不会启动 Viser，也不会额外推进仿真，只会在 checkpoint 后记录所选环境接下来的控制步。`--record_motion_frames 2400` 表示记录2400个控制步，在120 Hz下约20秒，最多保存600帧（30 Hz）。要浏览录制结果，另开普通 Python 进程运行 `python scripts/viser_replay.py --logdir logs/skrl/exo_skeleton_mappo --port 8080`；新版 Exo 录制可在 Viser 中通过“显示外骨骼膝力矩”开关查看两个膝轴绿色圆环，旧录制会自动禁用该选项。该录制会额外读取和缓存所选环境的状态，因此会增加训练开销；不需要回放时不要启用。现有 CSV 测试日志保留。

无界面评估：

```bash
python scripts/skrl/evaluate_skeleton.py \
  --task Exo-Skeleton-MAPPO-Direct \
  --baseline --human_checkpoint /path/to/multi_power/checkpoints/best_agent.pt \
  --seeds 42 43 44 --episodes 100 --num_envs 32
```

评估双actor时去掉 `--baseline`，增加 `--checkpoint /path/to/mappo_checkpoint.pt`；保留同一个基础人体checkpoint。
