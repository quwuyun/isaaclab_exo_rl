# GMR Motion 数据与 USD 任务适配

本文说明本目录 skeleton17 行走动作 NPZ 的字段、坐标语义，以及它如何由 Isaac Lab 任务加载并映射到 USD 骨架。它适用于 `walk2_subject4_120hz.npz`、`walk3_subject4_120hz.npz` 等由对应 skeleton17 MJCF 重定向生成的六字段文件，不适用于任意 NPZ 或官方示例 `humanoid_walk.npz`。

## NPZ 字段

`T` 为帧数，`B=85` 为 body 数。当前文件数组为 `float64`，名称数组为 Unicode；loader 读取后将数值数组转换为 `float32`。

| 字段 | 当前形状 | 单位 / 顺序 | 含义 |
| --- | --- | --- | --- |
| `fps` | `()` | 帧/秒 | 采样频率，当前为 `120`。 |
| `root_pos` | `(T, 3)` | 米，XYZ | 浮动根在世界坐标系的位置。 |
| `root_rot` | `(T, 4)` | 单位四元数，`xyzw` | 浮动根在世界坐标系的朝向。 |
| `dof_pos` | `(T, 21)` | 弧度 | 对应 MJCF 中 21 个标量 hinge 的角度，列顺序为 body XML 遍历顺序及每个 body 内的 joint 声明顺序；文件不含列名。 |
| `local_body_pos` | `(T, 85, 3)` | 米，XYZ | 每个 body link 原点的位置，表达在根平移为零、根旋转为单位旋转的坐标系中；根 pelvis 的位置为零。 |
| `link_body_list` | `(85,)` | 字符串 | `local_body_pos` 第二维的 body 名称及顺序。 |

`dof_pos` 的四个膝部 X/Z 锁定坐标列为 `[3, 5, 12, 14]`，值应为零；剩余 17 个是活动坐标。字段本身没有 joint 名称，因此必须使用匹配的 MJCF 来恢复列名和顺序。当前任务配置的 MJCF 见 [humanoid_amp_skeleton_env_cfg.py](../humanoid_amp_skeleton_env_cfg.py)。

NPZ 不存 `dof_velocities`、`body_positions`、`body_rotations` 或 body 线/角速度；这些量由 loader 根据根姿态、MJCF FK 和帧间差分在运行时生成。`link_body_list` 给出 body 列名，但没有 DOF 列名。

## 坐标与方向

- 该模型采用右手坐标系，局部 `+X` 向前、`+Y` 向左、`+Z` 向上。`root_pos`、`root_rot` 描述世界坐标系中的根变换；`root_rot` 存为 `xyzw`，而 Isaac Lab 内部张量使用 `wxyz`。重定向导出会把首帧根 XY 平移到原点，并按支撑脚高度对齐地面；因此 `root_pos` 是目标模型的世界轨迹，不是 BVH 的原始世界原点。
- `local_body_pos` 是根坐标系中的 link 原点，不是世界位置，也不是刚体质心。加载后的位置按 `body_pos_w = root_pos + R(root_rot) * local_body_pos` 还原。
- 本 skeleton17 行走数据中，人体局部 `+X` 是行走前向；但每条动作保留自己的世界 heading，并没有统一旋转到世界 `+X`。因此局部前向不能直接等同于世界 `+X`。
- `walk2_subject4_120hz.npz` 有 388 帧，时长 `(388-1)/120 = 3.225 s`。首帧局部 `+X` 旋转到世界后约为 `(-0.001, -0.988, 0.154)`，水平 heading 约 `-90.1°`；全段 heading 约在 `-96.7°` 至 `-89.7°`。根位置由约 `(0, 0, 1.017)` 移至 `(-0.033, -2.779, 1.016)`，平均世界水平速度约 `(-0.010, -0.862) m/s`。这表示人物沿自身前向行走，而自身前向大致朝世界 `-Y`。
- 对整条动作做固定世界 yaw 旋转时，关节角 `dof_pos` 及关节局部角速度不变；根朝向、根位置轨迹和线速度会随之旋转。根及各 body 的世界角速度向量分量也会旋转。若要把 `walk2_subject4` 改为面向世界 `+X`，须将整条根轨迹和根朝向绕世界 Z 轴旋转 `+90°`，不能只改四元数。

## Isaac Lab 加载与训练

[motion_loader_skeleton.py](./motion_loader_skeleton.py) 使用 `fps` 设置 `dt`，检查 NPZ shape、单位根四元数、body 名称及其与 MJCF 的匹配关系，然后：

1. 将根四元数从 `xyzw` 重排为 `wxyz`，并由根姿态和 `local_body_pos` 还原世界 body 位置。
2. 从匹配 MJCF 读取固定 body 姿态、hinge 轴、joint 顺序和四个膝锁。21 个源 hinge 中保留 17 个活动坐标；三轴 XYZ hinge 按 USD/PhysX 的球形关节旋转向量约定转换，单轴膝关节保留为标量 hinge。
3. 根据姿态和相邻帧差分计算速度。返回的 body 姿态为 `wxyz`，body 位置及线/角速度在世界系；关节速度按关节表示，其中球形关节速度是 child joint frame 下的相对角速度，不是旋转向量坐标的逐分量导数。插值时，位置和关节量线性插值，姿态使用 SLERP。

训练任务配置在 [humanoid_amp_skeleton_env_cfg.py](../humanoid_amp_skeleton_env_cfg.py)，当前 walk 任务选择 `walk2_subject4_120hz.npz`，默认 `reset_strategy="random"`。每次 reset 随机采样动作时刻，再将 pelvis 的世界位置、`wxyz` 朝向及速度写入 articulation 根状态；环境另将根 Z 抬高 `0.10 m` 以减少初始碰撞。loader 可接收 USD articulation 的 body COM 偏移，用 `v_com = v_link + omega_world × offset_world` 提供与 Isaac `body_lin_vel_w` 一致的质心线速度；body pose 仍对应 link 原点。

固定全局 heading 只改变世界系根状态和世界向量，不改变局部关节角及其屈伸符号。平坦、无世界方向偏好的训练通常可以直接使用当前 `-Y` heading；若奖励、障碍或下游控制指定了世界方向，则训练参考和目标方向应保持一致。

## 模型适配与检查

这些 NPZ 与生成它们的 skeleton17 模型绑定。换模型时应确认浮动根、body 层级与名称、body 原点位置、固定 body 四元数、21 个 hinge 的 XML 顺序、关节轴及参考角、四个膝锁和 17 个活动关节映射一致。位置由 NPZ 的 `local_body_pos` 还原，body 朝向则由 loader 按 MJCF 层级和固定变换做 FK；模型层级或固定姿态不同会导致位置与朝向不一致。不要仅凭数组下标把 NPZ 数据写入另一个 USD；任务需要用匹配 MJCF 解码源列，再按 articulation joint/body 名称映射。

建议按以下顺序检查：

1. 用 [motion_viewer_skeleton.py](./motion_viewer_skeleton.py) 查看世界 body 轨迹及 heading；点位预览不验证 USD 关节和物理动力学。
2. 在 Isaac Lab 任务中回放或从动作起始帧 reset，检查目标 USD 的整体朝向、关节姿态和地面关系。
3. 确认 `motion_file`、`motion_mjcf_file` 和 USD 资产路径指向同一模型版本。

本目录的 [check_motion_usd.py](./check_motion_usd.py) 和 [check_motion_q_dq.py](./check_motion_q_dq.py) 使用官方完整 motion schema，不能直接读取这里的六字段 skeleton17 NPZ。要用它们验证该格式，需先让检查器适配 `MotionLoaderSkeleton`。

本文件只描述动作数据和加载映射，不代表 IK 重定向误差、足底接触或训练策略的动力学跟踪已经通过验证。
