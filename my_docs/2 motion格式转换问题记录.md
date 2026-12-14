# Motion 格式转换、采样与 USD 一致性问题记录

记录日期：2026-11-06，Asia/Shanghai。

本文整理 MimicKit PKL 转换为 IsaacLab Humanoid28 AMP 参考数据的原理、已定位的问题、实际 USD 检查过程，以及新增的 PKL 直接加载方式。核心结论是：文件能读取、viewer 中看起来自然、源运动 FK 检查通过，都不足以证明关节数据与训练实际使用的 USD 一致。必须验证同一组关节状态经目标 USD 的 FK 后，是否能重现参考数据保存的身体位姿。

## 1. 问题背景与结论

原步行任务使用官方 `humanoid_walk.npz`。替换为从 MimicKit 短步行 PKL 导出的 `humanoid_walk_120hz.npz` 后，纯 AMP 能学会行走，但出现髋部绕轴转动较大、外八字及脚底滑动等现象。参考文件在 `motion_viewer.py` 中看起来仍比较自然。

检查发现旧转换脚本中存在两处确定的运动学错误：

1. Humanoid28 的三轴球关节 DOF 使用指数映射向量（rotation vector / exponential map），旧脚本却把目标四元数分解成串联 XYZ 欧拉角后保存。
2. 旧脚本对 abdomen 的目标四元数额外取共轭，使 pelvis→torso 的关节旋转方向反转。实际 articulation root 是 torso，不意味着 abdomen 的 DOF 定义也需要反向。

此外，旧速度导出统一对位置分量做 `np.gradient()`，不符合官方 AMP 参考数据中球关节速度的约定。本次已将关节速度改为局部四元数的相邻旋转增量。

修复后的 `humanoid_walk_120hz_fixed.npz` 已经通过实际 IsaacLab USD 的全部 125 个原始帧 FK 检查，并非只有 CPU 推算结果。旧文件和原版 NPZ `motion_loader.py` 保留，便于继续对照。运动学一致性修复不直接等价于脚滑、接触与训练问题已经全部解决。

## 2. PKL 与 NPZ：容器不同，数据语义更重要

PKL 是 Python 对象序列化格式；NPZ 是包含多个命名 NumPy 数组的归档格式。两者本身不规定骨架、关节轴、旋转表示、单位或四元数顺序。把同一份错误数据从 PKL 改存 NPZ，不会修正运动；使用 PKL 直接训练，也不能跳过坐标与关节表示适配。

当前新增的 PKL loader 只针对下面这个已知的 MimicKit humanoid 格式。它不是任意 `.pkl` 文件的通用读取器，也不是 GMR 数据的通用适配器。

### 2.1 本项目使用的 MimicKit PKL

PKL 顶层是一个字典，包含：

| 字段 | 形状或取值 | 含义 |
| --- | --- | --- |
| `frames` | `(N, 34)`，N ≥ 2 | 源 humanoid 每帧的根状态与关节参数 |
| `fps` | 正数 | 源运动帧率 |
| `loop_mode` | 0 或 1 | MimicKit 的播放模式标记 |

每帧的 34 个数按以下方式排列：

| 列 | 内容 | 表示与坐标 |
| --- | --- | --- |
| `0:3` | pelvis 根位置 | 世界坐标，m |
| `3:6` | pelvis 根姿态 | 三维 rotation vector，rad；不是三项欧拉角，也不是四元数 |
| `6:34` | 28 个关节参数 | 按转换器 `MIMIC_DOF_NAMES` 的明确顺序排列 |

关节部分包含八组三轴球关节：abdomen、neck、左右 shoulder、左右 hip、左右 ankle；每组的三个数共同构成一个 rotation vector。左右 elbow 和左右 knee 为单轴关节，各占一个标量角度。

当前短步行源文件 [humanoid_walk.pkl](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/motions/datas/humanoid_walk.pkl) 为 125 帧、120 Hz，持续 `(125−1)/120 ≈ 1.0333 s`。其 neck 三项参数在全部 125 帧中都是 NaN，共 375 个非有限值。`--fixed-neck` 的含义是将整段运动的 neck_x/y/z 全部设为零；不是只修补少数坏帧。其他关节存在非有限值时仍应报错。

新放入 humanoid 任务目录的 [humanoid_walk_120hz.pkl](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/humanoid_walk_120hz.pkl) 与上述源文件的 frames 数组一致，包括这些 neck NaN。因此直接加载该 PKL 时也需要显式启用 fixed-neck。

### 2.2 目标 AMP NPZ 的九个字段

N 为帧数，D 为 DOF 数，B 为身体数量；当前 Humanoid28 对应 D=28、B=15。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `fps` | 标量 | 输出采样帧率 |
| `dof_names` | `(D,)` | 目标关节名称，决定 DOF 数组的列顺序 |
| `body_names` | `(B,)` | 身体名称，决定 body 数组的身体顺序 |
| `dof_positions` | `(N, D)` | 目标 DOF 位置；三轴球关节为 rotvec，单轴关节为角度，rad |
| `dof_velocities` | `(N, D)` | 目标关节速度；球关节为局部相对角速度，rad/s |
| `body_positions` | `(N, B, 3)` | 身体 link 坐标系原点的世界位置，m |
| `body_rotations` | `(N, B, 4)` | 身体 link 的世界姿态四元数，顺序为 wxyz |
| `body_linear_velocities` | `(N, B, 3)` | 所保存身体原点的世界线速度，m/s |
| `body_angular_velocities` | `(N, B, 3)` | 身体的世界角速度，rad/s |

身体原点不应直接等同于质心、脚底接触点或脚尖。跨模型比较时，同名身体还必须具有一致的 link frame 语义。root body 也不能仅靠 NPZ 中身体排列推断：这份源运动以 pelvis 为根组织 FK，但实际 Humanoid28 USD 的 articulation root 是 torso。

## 3. PKL→目标 AMP 数据的转换原理

主要实现为 [convert_mimickit_pkl.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/motions/scripts/convert_mimickit_pkl.py)。它针对已知源骨架和已知 Humanoid28 目标约定进行转换，主要处理表示、坐标系和已知 link frame 差异。它没有执行面向任意骨架的 IK 优化，也没有自动求解任意骨长的人体重定向。

### 3.1 源 rotvec、四元数与目标 DOF

对于源 rotation vector `r`，令旋转角 `θ=||r||`，旋转轴 `u=r/θ`，其 wxyz 四元数为：

```text
Q = [cos(θ/2), u sin(θ/2)]
```

零角附近使用连续的极限形式，避免除以零。三维 rotvec 的分量不能分别当作绕固定 X、Y、Z 的三个欧拉旋转角；只有小角度等特殊情形下两者才近似相同。

目标 Humanoid28 的三轴关节同样采用指数映射。因此转换时先得到正确的目标局部四元数，再取其最短弧 rotation vector，写入对应三个 DOF。四元数 Q 与 −Q 表示同一个旋转；恰好 180° 时存在不可避免的轴符号歧义，比较应以旋转是否一致为准。

### 3.2 肩部 link frame 与右肘符号

源 MimicKit 模型手臂零位沿侧向伸展，目标 Humanoid28 对应 link 约定不同。肩部采用已知的局部 frame correction：

```text
Q_target = Q_source × C
右肩 C：绕 X 轴 −π/2
左肩 C：绕 X 轴 +π/2
```

这是 link frame 的变换，需要与 FK 使用的目标 link 偏移一致；不能解释为在世界坐标中任意增加一个肩部动作。目标关节角与 body FK 必须使用相同的 correction。

当前已知映射还将 right_elbow 的单轴角度取反；left_elbow 和左右 knee 保持源符号。其他模型不能照搬这些特定规则。

### 3.3 从官方 NPZ 恢复目标固定 link 偏移

转换器通过参考 NPZ 的同名身体位姿恢复目标固定 offset。对 parent→child：

```text
offset_child = inverse(R_parent) × (p_child − p_parent)
```

对所有参考帧计算 offset，再对各分量取中位数；若任一分量相对中位数的最大偏差超过 2 mm，则认为参考中的该 link 偏移不够固定并报错。当前使用官方 [humanoid_walk.npz](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/humanoid_walk.npz) 作为目标名称与固定偏移来源。

转换器没有直接读取 USD。因此这一步准确的表述是“从已知匹配目标的参考 NPZ 恢复目标偏移”，而不是“已经直接验证 USD 骨长”。实际 USD 一致性由后面的独立工具验证。

### 3.4 正运动学生成身体状态

以源 pelvis 世界位置和姿态为起点，按固定 parent 关系逐级计算：

```text
p_child = p_parent + R_parent × offset_child
R_child = R_parent × R_joint
```

这里使用目标 offsets、已修正的肩部 frame、右肘符号和其他局部旋转。输出按目标 `body_names` 重排，四元数统一保存为 wxyz。`dof_positions` 和这条 FK 路径必须表示相同的局部旋转，不能分别沿两套不一致的数学约定生成。

### 3.5 关节速度与 body 速度采用不同约定

对三轴球关节，官方 AMP 参考数据采用相邻局部四元数增量：

```text
ΔQ[t] = inverse(Q[t]) × Q[t+1]
dof_velocity[t] = Log(ΔQ[t]) / dt
```

Log 返回最短弧 rotvec。这个量是在当前 child joint 局部坐标中表示的相对角速度近似，不是 `dof_positions` 三个 rotvec 分量的逐项导数。单轴关节采用目标标量角度的前向差分；末帧复用上一帧速度。修复时已用官方 NPZ 和本地 MimicKit/IsaacGymEnvs 实现对照该约定。

body 速度的含义不同：

- `body_linear_velocities` 对所保存世界位置求时间导数，内部帧使用中央差分。
- `body_angular_velocities` 由世界姿态增量 `Q_next × inverse(Q_previous)` 求世界角速度，内部帧时间跨度为 `2dt`，端点采用单侧相邻帧。

所以这两个四元数乘法顺序不能互换，也不能用同一段“对三个角度求导”的逻辑替代。body 的中央差分与官方数据可能使用的前向差分存在离散近似差异，这本身不是坐标表示错误。link 原点速度和 root COM 速度的严格关系仍需结合实际资产的 COM 偏移与 PhysX 速度接口验证；本次位姿检查没有覆盖这一点。

### 3.6 帧率处理只支持整除抽帧

转换器要求 `source_fps/output_fps` 为不小于 1 的整数，执行 `frames[::stride]`，例如 120→120 或 120→60。它不支持 60→120 上采样，也不支持 120→100 任意帧率重采样；抽帧没有增加插值或抗混叠滤波。

抽帧后至少保留两帧。输出持续时间为 `(N_output−1)/output_fps`，不是 `N_output/output_fps`。源 `loop_mode` 会验证，但现有 NPZ 九字段没有该字段；离线 NPZ 不会因此自动获得循环轨迹的根位移累计。直接 PKL loader 的循环处理见第 11 节。

## 4. 旧转换为什么能显示自然，却不能一致地驱动 USD

旧脚本的 `quat_to_serial_xyz()` 将目标四元数分解成 `Rx(x) Ry(y) Rz(z)` 的欧拉角，写入了应保存 rotvec 的三轴 DOF。USD 实际执行的是 `Exp([x,y,z])`，与 NPZ `body_rotations/body_positions` 所使用的源四元数 FK 不同。

abdomen 的额外 conjugate 又反转了 pelvis→torso 关节旋转。实际 FK 以 torso 为 articulation root 时，确实需要沿反方向的骨架边反解 pelvis，但这是 FK 遍历方向的处理，不能通过改变关节参数本身来代替。

这两类误差沿身体链条传播：pelvis 有几度旋转偏差时，经约 0.42 m 的大腿和约 0.41 m 的小腿，脚部位置就可能出现数厘米乃至十余厘米误差。旧报告的脚部误差不能解释成“脚的骨长差了 8 cm”。CPU 反解固定 offsets 后，其与官方和 USD 结果的差别都在亚微米量级，主要问题是旋转表示与腹部方向。

AMP 观测同时包含关节位置、关节速度、torso 状态，以及手足相对 torso 的位置。如果参考 DOF 经目标 USD 的 FK 无法产生参考保存的手足位置，判别器就会面对目标机器人无法同时满足的参考特征组合。策略可能在不同项之间折中。这是训练外八字和滑动值得优先排查的上游原因，但不表示它是全部动力学问题的唯一来源。

当前 120 Hz 控制由 `physics_dt=1/480 s`、`decimation=4` 得到。AMP 两帧历史按 `env.step_dt=1/120 s` 取样，当前帧与前帧相距约 8.33 ms。原始帧已经存在的几十毫米 FK 误差不能用增加 `num_amp_observations` 修复，也不能先归咎于摩擦或控制频率。

## 5. 各检查工具能证明什么

| 工具或检查 | 实际读取与比较内容 | 能发现什么 | 不能单独证明什么 |
| --- | --- | --- | --- |
| [原 NPZ motion_viewer.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/motion_viewer.py) | 直接逐帧画 `body_positions` 黑点 | 所保存身体点轨迹的视觉合理性 | DOF 与 body 是否自洽、USD 是否匹配、脚底姿态和接触是否正确 |
| [PKL motion_viewer_pkl.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/motion_viewer_pkl.py) | 通过新 PKL loader 内存转换后显示 body 点轨迹 | PKL 的读取、已知格式转换及点轨迹播放 | 与原点 viewer 相同，不能替代目标 USD FK |
| [check_motion_npz.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/motions/scripts/check_motion_npz.py) | 字段、形状、有限值、若干统计和四个时刻的 loader 采样 | 缺字段、NaN/Inf、明显数组结构错误等 | 全时间段采样正确、DOF→目标 USD FK 一致 |
| check_motion_npz 的 `--source-pkl` | 用 MimicKit 自己的模型做源 FK，与导出的 body poses 对比 | 源运动及已知 body frame correction 是否被保留 | 导出的 DOF 是否适配目标 USD |
| [check_motion_usd.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/scripts/check_motion_usd.py) `--mode frames` | 原始 NPZ DOF→实际 USD FK，对比 NPZ body poses | 目标关节表示、方向、frame、offset 是否一致 | 速度、PD 能力、接触和动力学可实现性 |
| check_motion_usd `--mode loader` | 分数帧 loader 输出的 DOF→USD FK，对比同时插出的 body poses | 采样/插值阶段新增的不一致 | 原始参考的接触真实性、所有边界和循环行为 |

原 viewer 只取 `body_positions`，没有从 `dof_positions` 在 USD 上重建身体；图中也没有完整脚底几何和碰撞接触。旧转换的 body poses 来自正确源旋转的 FK，因此 viewer 看起来自然与 DOF 写错可以同时发生。

`check_motion_npz --source-pkl` 曾经能够通过，也不矛盾：该检查主要验证源 FK 与输出 body poses，旧错误位于导出的 DOF 表示。该脚本当前只是打印四元数范数误差，并没有对此项设置失败阈值；loader 采样也只在 0、dt、片段中间和末端四个时刻检查输出是否有限。不要将“输出 OK”扩展解释成完整的目标骨架适配认证。

## 6. 实际 USD 检验的详细过程

操作说明另见 [humanoid_amp/scripts/README.md](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/scripts/README.md)。检查脚本使用 `HumanoidAmpWalkEnvCfg().robot`，加载与训练相同的 USD 配置，具体过程如下。

1. **读取并验证 NPZ。** 检查名称唯一性、形状、有限值和四元数范数；frames 模式直接读取整数原始帧，绕开 MotionLoader。
2. **建立单个真实 articulation。** 通过 IsaacLab 创建训练配置指定的 Humanoid28 USD，打印 USD 路径、DOF/body 名称和实际 root link。当前报告 root 为 `torso`，路径 `/World/Robot/torso`。
3. **按名称建立映射。** 分别将 USD 的 joint/body 名称映射到 NPZ，缺名称则报错；不靠数组长度和自然排列猜顺序。
4. **为每帧指定 root pose。** 从 NPZ 与实际 root 同名的 torso 取世界位姿，写入 USD root link。没有额外平移对齐，没有训练 reset 的 `+0.15 m`。
5. **写入目标关节状态。** 将同一帧 DOF 按映射写入 USD；joint velocities 置零以隔离几何问题。脚本统计硬限位越界，但不裁剪输入角度。
6. **调用 `sim.forward()`。** 让 Isaac 更新 articulation 的 FK，读取 `robot.data.body_link_pose_w`。全过程不调用 `sim.step()`、`env.step()`，不做物理积分、PD 跟踪或 IK。
7. **计算同名身体误差。** 位置误差为世界坐标距离的欧氏范数，换算为 mm。旋转误差为归一化四元数之间的 SO(3) 最短角距离，换算为 deg，对 Q/−Q 不敏感；实现使用符号对齐的四元数 chord distance，避免近零角 `acos` 的精度问题。
8. **输出报告。** 每帧 CSV 保存双方位置、四元数和误差；summary CSV 汇总每个 body 的 mean/P95/max；JSON 保存 USD/root/映射/限位计数/完成状态。

GUI 中绿色点为 NPZ 身体原点，洋红点为 USD FK 身体原点；默认还显示 torso 和双脚的姿态轴。root torso 被直接指定，所以其误差很小是检查构造的结果，不能单看 root 一项就认定整条 motion 正确。

## 7. 修复前后的实测结果

### 7.1 修复前：20261105_171218_722338

[原始检查 JSON](../logs/motion_usd_check/20261105_171218_722338/summary.json) 依次检查官方 `humanoid_walk.npz` 与旧 `humanoid_walk_120hz.npz`。实际 USD root 为 torso；无物理积分，两份文件均完成全部原始帧检查。

| 数据 | 身体 | 平均位置误差/mm | 平均旋转误差/deg |
| --- | --- | ---: | ---: |
| 官方 60 Hz | pelvis | 0.000135 | 0.0000178 |
| 官方 60 Hz | right_foot | 0.000458 | 0.0000329 |
| 官方 60 Hz | left_foot | 0.002319 | 0.0002865 |
| 旧转换 120 Hz | pelvis | 15.523857 | 3.804231 |
| 旧转换 120 Hz | right_foot | 78.941551 | 4.734068 |
| 旧转换 120 Hz | left_foot | 81.383967 | 4.969443 |

旧转换全部 body 的最大位置误差为 133.206018 mm，最大旋转误差为 9.318016°；官方最大位置误差为 0.141382 mm，最大旋转误差为 0.019783°。官方大部分误差更小，个别帧的最大值不应省略后称为严格零误差。

CPU 数值审计进一步用 `Exp(q)` 与实测 USD 局部旋转对照：官方和旧转换的八组三轴关节都符合指数映射，平均角误差约 `10⁻⁵°`，而六种串联欧拉顺序均不能解释旧转换数据。完整 CPU FK 能以不足 0.001 mm 的误差重建旧 USD 报告；分离修正腹部方向和其他三轴表示后，剩余误差随对应链条消除。这把根因从“可能的骨长或接触问题”收敛到了确定的关节表示与腹部方向错误。

### 7.2 修复后：20261105_194838_134838

修复另存为 [humanoid_walk_120hz_fixed.npz](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/humanoid_walk_120hz_fixed.npz)，没有覆盖旧转换文件。后续实际 IsaacLab 检查结果见 [fixed JSON](../logs/motion_usd_check/20261105_194838_134838/summary.json) 和 [fixed 汇总 CSV](../logs/motion_usd_check/20261105_194838_134838/00_humanoid_walk_120hz_fixed_frames_summary.csv)。

| 身体 | 平均位置误差/mm | 最大位置误差/mm | 平均旋转误差/deg |
| --- | ---: | ---: | ---: |
| pelvis | 0.000149 | 0.000359 | 0.0000139 |
| right_foot | 0.000464 | 0.000822 | 0.0000249 |
| left_foot | 0.000459 | 0.000724 | 0.0000255 |

该报告完成 125/125 帧，`all_complete=true`，`physics_steps_during_checks=0`。全部 body 的最大位置误差约 0.000822 mm，最大旋转误差约 0.0000544°，已降到当前计算链条的数值误差量级。这里验证的是实际 USD FK，不应再表述为“尚未运行 Isaac，仅做 CPU 反事实”。

报告仍记录 `left_knee` 有 5 帧超出 USD 硬限位；检查未裁剪这些角度。它与 FK 一致性是两个独立问题，应在动力学接触和动作可实现性阶段继续观察。

### 7.3 转换修复阶段的测试范围

修复阶段通过了 17 项转换测试，覆盖 rotvec 与非共线旋转、零角/小角/半周与四元数正负号、腹部方向、肩部 frame、右肘符号、名称重排、球关节局部速度、单轴差分、官方 qd 约定以及真实 PKL 的目标 FK 一致性。测试文件为 [test_convert_mimickit_pkl.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/motions/scripts/tests/test_convert_mimickit_pkl.py)。

另外对三条真实源片段各以 60/120 Hz 导出，共六种组合做过 CPU 数值一致性验证：`humanoid_walk.pkl`（125 帧）、`humanoid_long_walk1.pkl`（3936 帧）、`humanoid_long_walk2.pkl`（2948 帧），源帧率均为 120 Hz。它们不是六条都完成实际 USD 回放；实际 fixed USD 报告对应上述短步行片段。

## 8. 从项目根目录复现转换与验证

以下命令均在项目根目录 `/home/hy/workspace/isaaclab_exo_rl` 执行，使用平时能够运行 IsaacLab 任务的 Python 环境。

### 8.1 从源 PKL 重新导出 fixed NPZ

```bash
python source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/motions/scripts/convert_mimickit_pkl.py \
  --input source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/motions/datas/humanoid_walk.pkl \
  --output source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/humanoid_walk_120hz_fixed.npz \
  --reference-npz source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/humanoid_walk.npz \
  --fps 120 --fixed-neck
```

`--output` 指定已有文件时会重写该输出文件；应保留需要对照的旧文件路径。

### 8.2 检查文件结构并与 MimicKit 源 FK 对比

```bash
python source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/motions/scripts/check_motion_npz.py \
  --file source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/humanoid_walk_120hz_fixed.npz \
  --source-pkl source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/motions/datas/humanoid_walk.pkl \
  --mimickit-root /home/hy/workspace/MimicKit \
  --fixed-neck
```

### 8.3 检查实际 USD 原始帧 FK

```bash
python source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/scripts/check_motion_usd.py \
  --headless --mode frames \
  --file source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/humanoid_walk_120hz_fixed.npz
```

去掉 `--headless` 可观察绿色参考点与洋红色 USD 点、姿态轴。`--playback-speed 0.1` 可以放慢显示；播放速度不会改变 NPZ 的 fps 或检查的源帧状态。

### 8.4 原始帧通过后再查 NPZ loader 子帧

```bash
python source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/scripts/check_motion_usd.py \
  --headless --mode loader --subframes 0 0.25 0.5 0.75 \
  --file source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/humanoid_walk_120hz_fixed.npz
```

该模式调用的是 humanoid_amp 的原版 NPZ loader，不是新增 PKL loader，也不是 exo_amp 的同名文件。整数帧检查通过并不代表此模式已经通过；分数帧由于逐字段插值与非线性 FK 的差异，本来也不要求严格零误差。

### 8.5 运行转换器测试

```bash
python -m unittest discover \
  -s source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/motions/scripts/tests \
  -p test_convert_mimickit_pkl.py -v
```

## 9. 新增 PKL loader 与 viewer 的使用范围

本轮增加独立 [motion_loader_pkl.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/motion_loader_pkl.py)，接口为：

```python
MotionLoaderPKL(
    motion_file,
    device="cpu",
    *,
    reference_npz=None,
    fixed_neck=False,
    fps=None,
    body_com_offsets=None,
)
```

它只支持 MimicKit 的 `frames/fps/loop_mode` schema，在内存中复用修复后的 `convert_data`，生成 AMP 需要的目标 DOF、body poses 和速度张量，不必先在磁盘保存一个中间 NPZ。`reference_npz` 提供目标名称和固定 link offsets；`fps=None` 使用源帧率，显式指定 fps 时仍只支持前述整除抽帧。

直接读 PKL 省去了磁盘上的中间 NPZ，但表示转换、肩部 frame、右肘符号、目标 offsets、FK 和速度计算仍然必须执行。运行时转换与离线转换应共享同一实现，避免重新引入第二套数学约定。

新增独立 [motion_viewer_pkl.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/motion_viewer_pkl.py) 可从项目根目录运行：

```bash
python source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/motion_viewer_pkl.py \
  --file source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/humanoid_walk_120hz.pkl \
  --fixed-neck \
  --reference-npz source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/humanoid_walk.npz \
  --fps 120 --matplotlib-backend TkAgg
```

`--matplotlib-backend` 选择本机可用的交互后端；图形界面运行需要相应显示环境。该 viewer 与原 viewer 的证据边界相同：显示转换后的 body 点轨迹，不能代替实际 USD FK、接触或策略测试。

任务通过 factory 按扩展名分派 `.npz` 和 `.pkl`：NPZ 仍使用原 `MotionLoader`，PKL 使用 `MotionLoaderPKL`。环境新增三个配置字段：

| 配置 | 默认值 | 用途 |
| --- | --- | --- |
| `motion_fixed_neck` | `False` | PKL 转换时是否将整段 neck_x/y/z 置零 |
| `motion_reference_npz` | `None` | PKL 转换使用的目标参考 NPZ；None 使用 loader 的默认目标参考 |
| `motion_fps` | `None` | PKL 输出帧率；None 保持源帧率 |

当前 walk 配置已选择短步行 PKL，并显式固定缺失的 neck 通道：

```python
motion_file = os.path.join(MOTIONS_DIR, "humanoid_walk_120hz.pkl")
motion_fixed_neck = True
```

长步行源文件若没有缺失 neck 数据，则不需要为读取而清零 neck。

原 NPZ [motion_loader.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp/motions/motion_loader.py) 保持不变。PKL loader 为独立类，复用已验证转换映射；球关节通过局部四元数 SLERP，单轴关节标量插值，再统一执行目标 FK，生成身体位姿与速度。当前只处理单文件，支持源文件定义的循环时间和根位移累计，不支持多文件加权库。具体修复及对旧实现结论的更正见第 11 节。

早期的 18 项 CPU 测试仅验证当时的静态数组和采样接口。当前测试改为同时覆盖插值后的 FK、速度、循环边界以及原环境接口；不能把早期“六数组一致”当作当前唯一标准。前述实际 USD 报告仍只检验 fixed NPZ 原始帧，没有验证当前运行时 PKL 的动力学或训练效果。

### 9.1 为什么不能直接宣称支持 GMR PKL

本地 GMR 常见输出字段为 `fps/root_pos/root_rot/dof_pos/local_body_pos/link_body_list`，与 MimicKit 的 `frames` 不是同一 schema。它通常还依赖具体 robot 的关节顺序、关节类型与模型 FK；某些脚本没有保存完整 body poses 或名称。

四元数顺序也不能仅从字段名判断：本地 GMR 的 `smplx_to_robot_dataset.py` 保存前会将 MuJoCo wxyz 改为 xyzw，而 `xsens_bvh_to_robot.py` 的保存路径直接保留 `qpos[3:7]`。因此通用适配至少要明确源机器人模型、根 frame、DOF 名称/顺序和四元数顺序，再用目标模型生成缺失的 body 状态。当前 PKL loader 不把这些 GMR 文件当成 MimicKit 自动解析。

## 10. 后续验证顺序与当前边界

后续应按证据层级继续检查：原始帧目标 USD FK → loader 子帧与边界 → reset 初态/速度 → 接触与 PD 跟踪 → 纯 AMP 对照 → 单项任务奖励消融。当前 fixed 原始帧实际 USD FK 已通过，后面各层仍需各自验证。

原 NPZ loader 的问题继续作为独立工作项处理：

- `_compute_frame_blend()` 用 round 选择起始帧，部分子帧会产生负 blend，实际进入外推。
- 虽然 phase 被 clip，blend 仍使用原始 times；负时间历史采样不能笼统称为已经完整裁剪。
- rotvec 分量线性插值、body position 线性插值与 body quaternion SLERP 分别进行，不能自动保证子帧的 DOF→FK 与 body poses 完全一致。
- 当前 USD loader 模式检查不覆盖所有负时间、越界时间与循环语义；需要针对这些边界另行验证。

本次 fixed USD 报告没有推进物理积分，也没有验证速度字段、root link 与 COM 速度关系、接触力、支撑脚速度、摩擦、PD 饱和或训练成功率。参考脚部点低于某个高度阈值也不能直接当作真实接触标签。

AMP 风格奖励与任务奖励需要在参考数据和目标模型一致之后再比较。位姿修复完成后，仍可逐步加入目标速度、脚滑和平滑性等任务目标；但不能用判别器 loss 稳定或 viewer 自然，替代真实步态、落脚与动力学指标的检验。

## 11. 重新对照旧实现：保留环境，修复 PKL 加载契约

上一轮同时修改了环境的 link/COM 速度选路、AMP 历史移位和重置时间窗口，增加了定位问题的变量。按照本轮要求，已撤回这些环境改动，也撤回检查脚本上一轮新增的直接 PKL 支持。环境相对修改前快照仅多一行加载参数：

```python
body_com_offsets=dict(zip(self.robot.data.body_names, self.robot.data.body_com_pos_b[0])),
```

它只向 loader 提供目标模型已有的几何参数。`compute_obs`、`_get_observations`、AMP 历史移位、`collect_reference_motions`、随机 reset、原有 0.15 m 抬高及 COM 速度写入方法均恢复原样；奖励、PD、动作和任务配置不作调整。

### 11.1 对旧实现判断的更正

旧 `knee_effort_multi_amp/multi_motions` 的 loader 对当前真实 PKL 计算出的 torso、pelvis、双手、双脚世界位置，与已通过 USD 检查的 fixed 数据最大差约 `0.00042 mm`。肩部局部 frame 和骨架 offsets 可以相互配合而保持世界点相同。因此，之前“源骨架 FK 后直接重排就一定不适配”的判断过强。

旧球关节输出使用串联 XYZ，而当前 USD 需要旋转向量，这个表示差异仍有实际 USD 检查依据。但当前 clip 的旧髋坐标与正确坐标仅差约右 `1.32°`、左 `1.45° RMS`；肩坐标差约 `54°/58° RMS`，旧任务却锁住上肢，AMP 也不观察上肢关节。旧任务使用 44 维下肢特征，不观察根线速度；当前任务是 81 维全身特征。因此旧实现能够训练出自然步行是合理的，不能由这些偏差推出“当时不可能训练成功”，也不能证明当前完整观测应照搬其关节坐标。

旧多 motion wrapper 只有在未传 `motion_ids` 时才会覆盖 `times`；旧环境实际路径显式传入 IDs，该问题不能用于解释当时的训练结果。控制频率、观测和动作约束的差异应作为对照条件，而不是未经验证的步态根因。

### 11.2 明确修复：恢复源文件的循环语义

当前 PKL 为 `loop_mode=1`。125 帧首尾关节和根姿态完全一致，根位移差为 `[1.29895985, 0, 0] m`；所有身体扣除该平移后的首尾位置也一致。MimicKit 官方 motion library 和旧 loader 都按下面方式采样：

```text
cycles = floor(time / duration)
phase_time = time - cycles * duration
root_position = sample(phase_time) + cycles * root_delta_xy
```

负时间同样成立，因而原环境的 `[t, t-step_dt]` 可以自然跨越循环接缝，不需要修改环境采样区间。上一轮把 `loop_mode` 仅当元数据，负时间保持首帧并清零速度，丢失了原始循环定义；本轮已在 loader 内修复。

真实 clip 的 `t=-dt/2` 对比显示：冻结历史与正确循环历史的关节坐标最大差约 `2.18°`，关节速度最大差约 `8.72 rad/s`；本应约 `1.38 m/s` 的 torso 前进速度被清零。这是可复现的数据错误。但两帧、120 Hz 随机窗口跨起点的比例约为 `dt/duration ≈ 0.806%`，不能据此认定它解释了全部内扣；random-start 的起始历史则必定跨越接缝。

循环模式现在保留所有正负周期的运动速度，并累计水平根位移；非循环模式才在越界时保持端点并清零速度。帧索引用 floor，接近整数的浮点帧坐标先对齐，避免精确源帧误取前一区间。限位铰链的速度对实际标量路径求导，不对它擅自 unwrap。

### 11.3 速度适配放在 loader 内

目标 FK 内部始终传播 link 原点线速度与世界角速度；球关节速度采用 child-local 四元数增量，不对旋转向量三个分量直接求导。对子帧位置和姿态的有限差分用于验证速度，而不是只看张量形状。

本地 IsaacLab 的 `body_lin_vel_w` 是 COM 速度，原环境也通过 `write_root_com_velocity_to_sim` 写入重置速度。因此 loader 在接收真实目标 COM offsets 后，仅在输出处做一次转换：

```text
v_com = v_link + omega_world × (R_link_world @ com_offset_local)
```

link 位姿、角速度、内部子节点 FK 不受影响；按身体名称对齐 offsets，避免数组顺序假设。独立 viewer 未传此参数时仍返回 link 速度。没有硬编码人体 COM，也没有修改环境观测、判别器或 reset 的语义。

还需区分官方文件本身：官方 NPZ 的全部 link 线速度可由 `gaussian_filter1d(np.gradient(body_positions, dt, axis=0), sigma=2, axis=0, mode="nearest")` 重现，RMSE 约 `1.94e-7 m/s`，说明它保存的是平滑后的 link 原点速度。官方旧路径本来就与本地新 COM API 存在小差别；不能把该差别直接当作当前 PKL 步态异常的唯一原因。NPZ 路径保持原样，便于单独对照。

### 11.4 当前验证与边界

已通过 **28 项 PKL CPU 测试与 17 项转换器测试**。PKL 测试覆盖数据和名称映射、独立目标 FK、位姿/速度有限差分、球关节跨 π、限位铰链、精确帧索引、正负循环及根位移、原环境参考历史接口，以及 COM 转换、名称重排和输入校验。原 PKL、fixed NPZ、NPZ loader 未改写。此前原始帧实际 USD 报告不能替代此次运行时链路的动力学检查。

本轮没有启动新的 Isaac 仿真或训练，不能据 CPU 一致性宣称内扣或脚滑已经消失。接下来的对照应使用相同环境、相同奖励和相同训练设置，仅切换参考加载路径；不应同时调整 AMP 历史帧数、奖励或控制参数。需要比较新数据链路时，另建训练 run，从头训练，避免旧 checkpoint 的策略与标准化统计混入结果。
