# 4 humanoid_amp_skeleton骨骼任务管线

更新日期：2026-12-01。本文整理 Skeleton17 从 MJCF/USD、GMR 重定向、单 motion AMP，到 MotionLib 多动作目标跟踪和 Multi-Power 的完整实现，以及训练中遇到的问题、诊断依据、已经采用的处理和仍需验证的方向。原《skeleton任务功率与评估说明.md》的功率、显示和评估内容已融入本文。

**阅读约定：**“当前实现”以本次核对的工作区代码为准；“实验观察”来自此前提供的训练记录和评估输出；“建议”不表示已经修改或验证。当前源代码会继续变化，复现实验必须同时保存 checkpoint、运行时配置和 motion 版本，不能用今天的 cfg 反推过去训练时的所有参数。

## 1. 任务目标与整体框架

任务路线为：先建立能在 PhysX 中控制的 17 自由度人体，验证动作数据和单动作模仿，再使用多动作风格先验学习目标点跟踪，最后在相同跟踪任务上引入机械功率成本和动作突变约束。

~~~mermaid
flowchart TD
    A[MJCF：骨骼、惯量、关节和简化碰撞] --> B[USD 导出与 Skeleton17 资产配置]
    C[LAFAN1 / AMC 来源动作] --> D[GMR 重定向、插值与动作检查]
    B --> D
    D --> E[六字段 Skeleton NPZ]
    E --> F[MotionLoaderSkeleton：单片段格式与关节适配]
    F --> G[单 motion AMP：验证数据与仿真接口]
    F --> H[MotionLibSkeleton：按权重管理多片段]
    H --> I[Reset 分布：初始化姿态与历史]
    H --> J[专家分布：AMP 专家窗口与缓存]
    I --> K[Multi：二维目标点跟踪]
    J --> K
    K --> L[Multi-Power：功率奖励与动作突变惩罚]
    K --> M[无界面评估、失败分组和 Viser 回放]
    L --> M
~~~

这里有三种不同的“参考”，应分开理解：

| 名称 | 用途 | 是否指定当前人体每一步必须跟踪的姿态 |
| --- | --- | --- |
| reset motion | 设置回合开始时的根、关节状态及初始 AMP 历史 | 只设置初始状态 |
| AMP expert motion | 提供判别器的正样本，定义允许的运动风格分布 | 否，没有逐时刻的姿态配对损失 |
| 当前目标点 | 给 policy 提供导航指令，通过任务奖励引导移动 | 指定位置任务，不指定关节轨迹 |

AMP 不要求先播放完 walk1 再切换 walk2。策略在仿真中连续动作，判别器判断它产生的短历史窗口是否像专家；目标奖励决定去哪里。动作之间的衔接由策略在物理系统中学习，MotionLib 本身不负责拼接轨迹。

## 2. 文件组织与三个任务的边界

任务目录为 `source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp_skeleton/`。

| 任务 | 环境 / 配置 | 主要用途 |
| --- | --- | --- |
| `Humanoid-AMP-Skeleton-Walk-Direct` | [单 motion 环境][single-env]、[单 motion 配置][single-cfg] | 验证一种 motion 的模仿、初始化和仿真稳定性 |
| `Humanoid-AMP-Skeleton-Multi-Walk-Direct` | [multi 环境][multi-env]、[multi 配置][multi-cfg] | 多动作 AMP 与二维目标跟踪基线 |
| `Humanoid-AMP-Skeleton-Multi-Power-Walk-Direct` | [power 环境][power-env]、[power 配置][power-cfg] | 继承 multi，增加功率奖励和较大动作变化惩罚 |

配套文件如下：

| 文件 | 职责 |
| --- | --- |
| [humanoid_skeleton_17.py][asset] | USD 路径、默认姿态、PhysX 和主动驱动增益 |
| [inspect_asset.py][inspect] | 加载资产及地面，检查实际关节/body 顺序、增益、限位等 |
| [motion_loader_skeleton.py][loader] | 读取一条六字段 NPZ，适配 MJCF 与 USD 的状态表示 |
| [motion_lib_skeleton.py][motionlib] | 管理多个 loader、专家采样权重和独立 reset 权重 |
| [motion_viewer_skeleton.py][motion-viewer] | 在训练前预览自定义 NPZ 的 body 轨迹 |
| [单 motion YAML][single-yaml] | 单动作 AMP 网络、优化和采样设置 |
| [multi YAML][multi-yaml] / [power YAML][power-yaml] | 多动作任务与 power 任务的独立训练配置 |
| [train_viser.py][train] | 训练、加载 checkpoint、可选轻量轨迹记录 |
| [evaluate_skeleton.py][evaluate] | 确定性评估、成功率及失败分组诊断 |
| [viser_replay.py][replay] | 轨迹记录器与独立浏览器回放 |
| [heading_marker.py][heading-marker] | 红色骨盆前向箭头的显示 |

单 motion 和 multi 是不同环境类。多动作局部化、目标生成和日志精简不能据此推断已经同步到单 motion。Power 则直接继承 multi：改动 multi 的目标、观测、reset 等公共行为，也会传递给 power；改动 power 特有奖励不会改变普通 multi。

## 3. 模型准备：MJCF、USD 与执行器

### 3.1 模型结构和自由度

当前资产引用：

- MJCF：`/home/hy/workspace/humanoid-exo_model/mjcf/walk_skeleton_body_usd_collision.xml`。
- USD：`/home/hy/workspace/humanoid-exo_model/usd/walk_skeleton_body_usd_collision/walk_skeleton_body_usd_collision.usd`。
- 此前使用的 GMR 自定义重定向目录：`/home/hy/workspace/GMR/custom_retarget/`。本次核对未找到该子目录，因此重定向步骤按已有实施记录整理，不表示此次重新执行或重新验收了该工程。

Skeleton17 使用右手系，人体局部 `+X` 向前、`+Y` 向左、`+Z` 向上。浮动根是 `pelvis`；当前环境观测、终止高度和目标跟踪的参考 body 也都是 `pelvis`。

源 MJCF 有 85 个 body、21 个标量 hinge 坐标。其中两膝各有 X/Z 两个锁定坐标，剩下 17 个活动自由度：

| 部位 | 单侧 / 组自由度 | 合计 |
| --- | ---: | ---: |
| 左右髋 X/Y/Z | 3 | 6 |
| 左右膝 Y | 1 | 2 |
| 左右踝 X/Y/Z | 3 | 6 |
| 腰 back X/Y/Z | 3 | 3 |
| 总计 | — | 17 |

当前 USD 仍含大量固定连接的骨骼 link：此前资产检查为 85 个刚体、84 个 joint，其中 77 个固定 joint，7 个可动多轴 joint 合计提供 17 DOF。**body 数、USD joint prim 数、策略动作维数是三种不同计数。**膝 X/Z 已在模型层锁定，不再给策略分配动作，也不需要在环境里将上肢动作清零。

实际 articulation 顺序由加载结果决定。环境通过 joint/body 名称建立 motion 索引和功率权重，不能照搬原胶囊 humanoid 的固定数组下标。

### 3.2 被动刚度阻尼与主动 kp/kd

MuJoCo 的被动关节 stiffness/damping 与位置驱动器的 kp/kd 语义不同。导出 USD 后，即使 drive 参数经过单位换算与 MJCF 数值对应，也不能由此认定它是合适的主动控制增益。

`ImplicitActuatorCfg(stiffness=None, damping=None)` 表示沿用资产中的 drive 值，不代表“不使用 PD”，也不自动把被动弹性与主动驱动分开。为使主动位置控制含义明确，资产配置已显式指定以下增益：

| 关节 | stiffness / kp | damping / kd |
| --- | ---: | ---: |
| 髋 X / Y / Z | 80 / 150 / 60 | 8 / 15 / 6 |
| 膝 Y | 160 | 12 |
| 踝 X / Y / Z | 40 / 100 / 25 | 4 / 10 / 3 |
| 腰 X / Y / Z | 75 / 100 / 75 | 6 / 10 / 6 |

左右同名关节使用相同配置。物理意义可近似写为 `τ = kp(q_target-q) - kd*q̇`，实际还受隐式求解、力矩/速度限制和接触约束影响。表中是 Isaac Lab 配置值；USD 角度驱动属性可能使用每度单位，比较原始 USD 数值时必须确认转换，最终以加载后的 `joint_stiffness/joint_damping` 为准。

这些是主动驱动参数，不是人体被动组织参数的辨识结果。新模型的惯量、碰撞和关节结构改变后，不能仅因为 DOF 更少就认为旧胶囊模型的控制参数可直接复用。

当前资产还设置关节仿真速度上限 50 rad/s、关闭 self collision、位置/速度求解迭代数为 8/2。Multi 地面静/动摩擦系数均为 1、恢复系数为 0。这些属于动力学配置，应与增益一起存档；提高求解迭代或摩擦并不自动修复错误 motion，也会影响性能或行为。

### 3.3 visual、collision 与仿真成本

骨骼 mesh 用于显示，简化下肢和足部碰撞体用于接触求解。两者没有必要外形完全相同，但接触几何、足底高度、质量和惯量必须合理。

此前出现多个环境中 visual 静止、碰撞体却正确运动的问题。当前场景加载在克隆前遍历源 Robot，对实例化的 `visuals` 执行 `SetInstanceable(False)`，并隐藏 `collisions` 的外观。这是当前已采用的加载处理，不必为了这一显示问题重新导出 USD。隐藏 collision 的可见性不会关闭碰撞。

物理频率固定为 480 Hz、控制频率固定为 120 Hz，并不意味着复杂模型与胶囊人的每步耗时相同。刚体、固定约束、接触对、求解器迭代、状态张量和 mesh 显示都会影响耗时。固定 link 融合可能降低成本，但必须正确合并质量/惯量、保留碰撞并重新核对 motion body 映射；不能仅合并 STL 外观就认定已经减少物理刚体。当前没有把刚体融合提速视为已经完成的优化。

## 4. 动作准备：重定向、格式与质量

### 4.1 数据演进

早期使用 LAFAN1 片段验证自定义 loader 和单动作 AMP；历史记录中曾生成 12 段、共 3256 帧的 Skeleton17 行走数据，并用 `walk2_subject4_120hz.npz`、`walk3_subject4_120hz.npz` 做初始验证。之后补充站立、左右转弯、起停及 AMC 来源的较丰富行走片段。该早期计数不是当前数据集规模。当前重定向后的任务数据归档在项目根目录 `datas`：

- 单 motion 配置从 `datas/lafan1` 读取，当前默认 `walk_neutral_standing.npz`。
- Multi 配置从 `datas/amc` 读取；`MOTIONS_DIR` 由配置文件位置反推项目根目录，避免依赖启动时的工作目录。
- USD 和匹配 MJCF 仍是本机绝对路径，迁移工程时还需修改。

历史上测试过前进、倒退和全向目标；当前 multi 的任务重点是步行及左右转向，显式 U-turn 文件已注释。不能把以前“固定朝向前后走”的目标定义套用到当前任务。

### 4.2 六字段 Skeleton NPZ

`T` 表示帧数，当前模型 `B=85`。数据字段为：

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `fps` | 标量 | 数据采样频率 |
| `root_pos` | `(T,3)` | pelvis 根在世界系的位置，米 |
| `root_rot` | `(T,4)` | 根世界单位四元数，`xyzw` |
| `dof_pos` | `(T,21)` | MJCF 标量 hinge 角，弧度，按源 MJCF 顺序 |
| `local_body_pos` | `(T,B,3)` | 根坐标系中的 body link 原点位置 |
| `link_body_list` | `(B,)` | 与 body 维对应的名称 |

文件没有 DOF 列名、body 姿态、关节速度或 body 速度，因此必须与生成它的 MJCF 配套。四个膝 X/Z 坐标应为零。21 维源坐标不能直接当作 17 维 USD 关节状态写入。

`local_body_pos` 既不是世界位置，也不是各 body 质心。还原关系为：

$$
\mathbf p_i^w=\mathbf p_{\rm root}^w+
R(\mathbf q_{\rm root}^w)\mathbf p_i^{\rm local}.
$$

这里的“local”使用 NPZ 的根坐标系；后文 AMP 的 heading frame 则是去除世界 yaw 的水平参考系，两者用途不同。

### 4.3 朝向、插值和动力学一致性

前进应根据速度在人体 forward 上的投影判定，不能只看世界 X/Y 的正负。早期面向世界 `-Y` 的前进数据本身可以使用，关键是根旋转、轨迹、观测和奖励的语义一致。后续已将使用的数据方向整理为更易理解的 `+X` 基准，但每条转弯片段仍必须保留其内部 heading 变化。

整体 yaw 变换应同时作用于根轨迹和根姿态：

$$
\mathbf p'_t=R_z(\alpha)(\mathbf p_t-\mathbf o)+\mathbf o',
\qquad
R'_t=R_z(\alpha)R_t.
$$

只旋转四元数不旋转路径，会造成身体面向与位移不一致。镜像也必须对根姿态、左右关节、轴符号和 body 位置一起处理，不能只交换左右名称。

已做过的重采样/插值和重定向处理涉及平移与标量角插值、旋转 SLERP、IK 姿态修正、速度限制和足底高度检查。插值能增加时间采样密度，但不会增加独立动作信息，也不会自动修复足底滑动、错误支撑或动力学不可行姿态。

### 4.4 后续数据质量处理的顺序

曾发现根线速度尖峰，并担心关节角速度的差分噪声。速度尖峰可能来自源数据跳变、重定向 IK 解切换、四元数符号/表示处理、边界差分或足部校正；仅凭根速度曲线不能断言全部关节都有同样问题。

建议逐片段检查根位移/速度、heading/yaw rate、关节角/速度、足底高度和接触阶段。处理时先定位姿态或轨迹是否真实跳变，再决定方法：

1. 小幅测量噪声可对平移、展开后的角变量及旋转使用合适的平滑，再一致地重新计算速度。
2. 四元数应保持符号连续，并使用旋转空间方法处理，避免直接对四个分量分别滤波。
3. 明显 IK 解跳变、足部穿地、姿态不合理时，应回到重定向约束或重新求解；滤波不能修复错误运动。
4. 平滑后重新检查足部接触和关节限位，避免削峰同时造成滑脚或步态相位失真。

这些是数据修复准则，当前任务 loader 没有自动“去尖峰”功能。不要只平滑供 AMP 使用的速度，却保留相矛盾的姿态轨迹。

### 4.5 面向当前步行跟踪任务的数据覆盖

当前不要求跑步或主动后退，但只用稳定匀速直线 walk 也不足以覆盖随机目标任务。后续补充建议如下，具体速度范围需与模型实际可行速度相匹配：

| 数据类型 | 需要覆盖的变化 | 对应任务环节 |
| --- | --- | --- |
| 稳定直行 | 低速、中速、较快步行，多步连续运动 | 远近目标的不同移动速度 |
| 连续起停 | 静止起步、低速加速、正常行走减速、短暂停顿再起步 | 首目标、接近目标和换点 |
| 左右转弯 | 小曲率到接近 90°，慢速转弯与行走中转弯 | 前向半圆的新目标 |
| 转向衔接 | 直走→转弯→直走、减速→转弯→重新加速 | 连续多个目标 |
| 短暂静止 | 自然双脚支撑与步态衔接 | 短暂停留和初始化，不必堆积长时间不动 |
| 左右镜像与多次重复 | 避免单一侧偏及单个片段风格主导 | 分布均衡和泛化 |

低速区间可优先检查约 0.2–0.5 m/s，中速/较快区间再围绕现有 1 m/s 目标速度展开；这只是数据设计参考，不是当前新增的采样分层。长片段中可包含多种自然衔接，但应裁掉重定向失败或与任务明显冲突的部分。

Long_walk 中有掉头不意味着整段文件必然有害；AMP 只是无目标条件的风格分布，少量掉头窗口是否干扰，需要看其实际占比。若明确不需要该行为，优先裁切并重新核对轨迹/边界，而不是为删几个坏窗口同时丢失大量高质量直行。Reset 则可以更保守，不必覆盖专家分布的所有行为。

## 5. MotionLoaderSkeleton：单文件适配层

[MotionLoaderSkeleton][loader] 保留接近官方 loader 的访问方式，例如 `sample`、`get_dof_index`、`get_body_index`。改变的是数据解码和模型映射，并非重新定义 AMP 算法。

处理流程为：

1. 检查 NPZ 字段、数组形状、根四元数和 body 名称。
2. 从匹配 MJCF 恢复 joint/body 层级、固定变换、关节轴、21 个源坐标及膝锁定信息。
3. 将根四元数从 `xyzw` 转为 Isaac Lab 使用的 `wxyz`。
4. 根据根变换及 `local_body_pos` 还原 body 世界位置，按 MJCF 层级和关节旋转计算 body 世界姿态。
5. 将串联 XYZ hinge 表示转换为 USD/PhysX 的球形关节旋转向量表示，保留单轴膝 Y，输出 17 维活动 DOF。
6. 根据相邻帧计算速度，提供关节位置/速度、body 位置/姿态、body 世界线速度/角速度。
7. 按请求时刻插值；标量和位置线性插值，姿态使用 SLERP。

三轴关节的速度是 child joint frame 下的相对角速度，不应简单理解为旋转向量三个分量的逐项导数。源 MJCF 与 USD 的轴和固定变换一致性是正确映射的前提。

环境还向 loader 传入 USD 的 body COM offset。Body pose 仍对应 link 原点；线速度可通过

$$
\mathbf v_{\rm COM}=\mathbf v_{\rm link}+
\boldsymbol\omega^w\times R(\mathbf q)\mathbf r_{\rm COM}^{b}
$$

转换为与仿真 `body_lin_vel_w` 一致的 COM 速度。任务跟踪奖励则用同一个 pelvis link 原点的控制步位移估算 XY 速度，避免把 link 位移和 COM 速度混用。

采样超出片段边界会 clamp 到 `[0,duration]`。历史窗靠近起点时会重复边界帧，不会跨文件补齐，不会自动循环或拼接到另一条 motion。对于非常短的片段或大量起点窗口，这种重复应纳入数据质量检查。

官方 motion loader/viewer 面向另一套完整 motion schema，不能只替换路径就播放此六字段 NPZ。专用 [motion_viewer_skeleton.py][motion-viewer] 的黑点表示 body/link 原点，不是所有关节、碰撞体或质心。它能检查运动学轨迹，不能验证 USD drive、质量和接触稳定性。

## 6. 单 motion AMP：先隔离验证基础链路

单 motion 阶段的目标是确认模型、loader、观测、动作和 reset 可用。此前已单独验证前进、左转和静止片段。当前 cfg 默认站立文件，任务 ID 中的 `Walk` 不等于当前一定使用行走片段。

当前单 motion 接口：

| 项目 | 当前设置 |
| --- | --- |
| 动作 | 17 维关节位置控制 |
| policy 观测 | 53 维 |
| 单帧 AMP 特征 | 53 维 |
| AMP 历史 | 2 帧，合计 106 维 |
| reference body / 浮动根 | pelvis / pelvis |
| 目标点 | 无 |
| learner reward 权重 | task=0，style=1 |

53 维身体特征由关节角 `17`、关节速度 `17`、pelvis 高度 `1`、姿态 tangent/normal `6`、pelvis 线速度 `3`、角速度 `3`、双足相对 pelvis 位置 `6` 组成。上肢在模型层锁定，AMP 不再含手部位置。

单 motion 环境当前保留其原有观测和历史实现，没有使用 multi 中新增的 heading-local 处理。其 legacy 环境奖励仍会计算部分功率和动作变化项，但配置 `task_reward_weight=0`，不参与最终任务/风格混合回报。不能因为该 helper 存在就认为单 motion 与 Multi-Power 是同一任务。

还有两处现存差异：单 motion 的 random reset 仍将根 Z 抬高 `0.10 m`，multi/power 是 `0.01 m`；单 motion 没有 multi 的 `_amp_reset_mask`，参考历史写入后首次 observation 仍会移位，default reset 也没有同等显式的历史重填。当前 single 默认 random，不能据此说每次默认训练都必然混入上回合历史，但需要知道两套环境的 reset 细节并不完全相同。

单动作成功是必要的接口检查，但专家动作更多、目标需要转向/起停后，状态分布和优化问题已改变，不能据此保证 multi 一定稳定。

## 7. Multi 观测、动作与 heading 局部化

### 7.1 动作从网络到驱动器

Gaussian policy 输出未限幅的 latent action `u_t`，环境先做：

$$
\mathbf a_t=\tanh(\mathbf u_t),\quad
\mathbf q_{\rm target}=
\frac{\mathbf q_{\max}+\mathbf q_{\min}}2+
\frac{\mathbf q_{\max}-\mathbf q_{\min}}2\odot\mathbf a_t.
$$

之后再按 soft joint limits clamp，并写入 position target。动作是关节位置目标的归一化参数，不是力矩，也不是在上一时刻位置上的增量。相同的归一化变化量，在限位范围不同的关节上对应不同的弧度变化。

### 7.2 Policy 与 AMP 分工

Multi policy 观测为 `55` 维：身体 `53` 维，加 heading frame 中的目标 XY 偏移 `2` 维。当前 actor 本身不接收 10 帧身体序列；10 帧历史属于 AMP 判别器输入。

| 特征 | 单帧维度 | 局部化处理 |
| --- | ---: | --- |
| 关节位置 | 17 | 不旋转 |
| 关节速度 | 17 | 不旋转 |
| pelvis 世界高度 | 1 | 保留高度 |
| pelvis tangent / normal | 6 | 绕世界 Z 去除共同 heading |
| pelvis 线速度 | 3 | 同上 |
| pelvis 角速度 | 3 | 同上 |
| 双足相对 pelvis 的位置 | 6 | 先减 pelvis 位置，再旋转 |
| 目标相对 pelvis 的 XY 偏移 | 2 | 只进入 policy，不进入 AMP |

当前 `compute_obs` 和 `compute_amp_obs` 的身体部分数值构成相同，代码保留两份写法以区分用途。没有为了复用而改掉原有 `obs`、`amp_obs` 名称。

### 7.3 localize_amp_observations 的真实含义

设历史排列为“最新帧在第 0 项”，最新 pelvis 的水平 heading 为 `ψ_t`。所有历史帧的世界向量共同变换为：

$$
\tilde{\mathbf v}_{t-k}=R_z(-\psi_t)\mathbf v_{t-k}.
$$

这表示**相对当前最新帧的水平朝向**，不是相对 episode 初始站姿，也不是分别把每一帧的根四元数改成单位四元数。

例如最近三帧 yaw 为 `20°、10°、0°`，以最新 `20°` 局部化后得到 `0°、-10°、-20°` 的相对关系。绝对世界 yaw 被消除，但窗口内的转向量仍存在；roll/pitch 也没有被清零。沿世界 Y 行走可以参考原来沿世界 X 的直行样本，而转向的角速度、速度方向和脚部位置仍需像专家。

代码操作的是姿态方向向量及速度/足部向量，不是直接修改原始根四元数。最新帧 tangent 的水平 yaw 被规范化，但身体倾斜及 normal 仍保留信息，不能理解为姿态整体恒为 `(1,0,0,0)`。

`localize_amp_observations` 用在两处：

- policy 身体观测：将单帧当作长度 1 的窗口处理。
- 判别器输入：仿真历史和专家历史都将整窗转换到其最新帧 heading。

Reset 调用 `collect_reference_motions(..., localize=False)`，是为了将**原始世界特征**写入内部历史缓冲；输出给 learner 时仍统一局部化。因此 `localize=False` 不意味着这个函数没有生效，也不会仅因为初始化使用世界特征就在第二帧产生世界 yaw 到局部 yaw 的突变。

此前 `35/36` 等固定切片已改为根据尾部六个 3D 向量推导起点，避免绑定 17 DOF 的绝对下标。它仍依赖“尾部六向量”的特征布局，今后增删特征必须同步核对 policy、专家和仿真窗口。

### 7.4 为什么仍保留速度特征

相同的关节角和足部位置可以对应静止、前摆、后摆或失衡下落。关节速度、根线/角速度能直接帮助判别器区分运动方向和节奏；更多历史姿态虽能部分推断速度，但不能据此认为速度特征没有意义。

速度来自差分并不是删除它的充分理由。当前选择是保持这些特征并改善轨迹与差分一致性。若要做“仅姿态 AMP”消融，需要同时改专家/策略特征、维度、归一化和判别器 checkpoint；即使还能学会，也属于不同的先验定义，不是对原算法的无影响清理。

## 8. MotionLib：专家分布与初始化分布分离

### 8.1 多片段采样接口

[MotionLibSkeleton][motionlib] 为每个文件创建一个单文件 loader，检查 DOF/body 顺序一致，并提供：

| 接口 | 功能 |
| --- | --- |
| `sample_motions(N)` | 按归一化 `motion_weights` 有放回抽 N 个 clip id |
| `sample_reset_motion(N, weights)` | 按独立 reset 权重抽 id；`None` 时回退到专家权重 |
| `sample_times(ids)` | 对每个 id 在其自身时长内均匀抽时刻 |
| `sample(ids,times)` | 按 id 分组调用 loader，再还原请求的 batch 顺序 |
| `get_dof_index/get_body_index` | 依据名称获得共同索引 |

每条历史窗口始终固定一个 clip id。Batch 内可以有不同动作，但窗口内不会从 walk 随机跳接到 turn。

当前专家采样不按目标位置或当前策略速度进行条件选择，也不会在目标转到左侧时专门匹配 left motion。目标指令由 policy 和任务奖励处理，判别器约束整体运动分布；这正是它与逐帧参考轨迹跟踪的区别。

### 8.2 当前 26 条专家 motion 的权重

以下是**本次源代码快照**，不代表过去所有评估均使用此表：

| 动作类别 | 文件 | 每条权重 | 类别权重 | 类别概率 |
| --- | --- | ---: | ---: | ---: |
| 普通 walk | walk1–walk10，10 条 | 1.0 | 10 | 18.87% |
| long walk 与镜像 | long_walk1–3 及各自 mirror，6 条 | 3.0 | 18 | 33.96% |
| 起停 | walk_start_stop1、walk_start_stop4 | 2.5 | 5 | 9.43% |
| 左右转弯 | right1–4、left1–4，8 条 | 2.5 | 20 | 37.74% |
| 合计 | 26 条 | — | 53 | 100% |

显式 U-turn 文件已注释；`long_walk4` 不在当前清单。**当前源配置的 walk8 仍在专家集，权重为 1.0；它在 reset 中为 0。**此前“walk8 两类权重都设 0”是评估对照，不能误写为当前已永久删除。

采样先选 clip，再均匀选时间：`P(clip=i)=w_i/Σw`，不会自动乘以片段时长。长短片段同权时，每条片段的总概率相同，短片段的单位时间采样密度更高。长文件中起步、转弯、停止占多少时间，才决定这些状态实际获得多少专家窗口；文件名不保证动作单一。

镜像文件也是独立条目，会增加该类别总概率。增加镜像或新文件时应重新计算类别总权重，不能只维持每条数字不变。

### 8.3 当前 reset 权重与流程

`motion_reset_weight` 当前为：

- `walk1–walk5` 各 `1.0`。
- `walk_start_stop4` 为 `0.5`。
- 其余全部 `0`。

归一化总权重为 `5.5`，每条 walk1–5 的概率约 `18.18%`，起停片段约 `9.09%`。Reset 不再从 long_walk、turn、walk6–10 中抽取，但这些动作仍可通过专家分布训练判别器。

实现保留了原 `sample_motions` 调用的注释，新增 `sample_reset_motion`。因此 reset 分布限制不会在第一个 rollout 后“失效”，也不会把 AMP 专家分布同步改窄。

随机 reset 的顺序为：

1. 按 reset 权重抽取每个待重置环境的 motion id。
2. `random` 在该 clip 内随机取时间；`random-start` 取时间 0。
3. 以相同 id/time 取 pelvis 根状态、17 个关节状态。
4. 根位置加环境 origin，Z 额外抬高 `0.01 m`；写入根 link pose、根 COM velocity、关节位置/速度。
5. 使用同一 id/time 构造初始历史，保留专家过去帧；`_amp_reset_mask` 避免紧接着重复移位而破坏配对。
6. 根据重置后的根位姿采样第一个目标，并初始化上一参考位置。

`default` 使用资产默认根与关节状态，AMP 历史用当前帧重复填充，没有真实运动过去。默认 reset 不是解决全部失稳的必要条件，资产默认姿态也必须能稳定接触地面。

随机到 walk 中段意味着带着参考速度进入接触过程，不是先静止再起步。额外抬高高度可以缓解穿透，却也会引入落地冲击。当前是 1 cm，不是早期 10 cm；能否取消还取决于各采样帧中**碰撞几何**的最低点，不能只看骨盆高度。

## 9. 目标生成、更新与 episode 生命周期

### 9.1 当前目标采样

设当前 pelvis XY 为 `p`，其局部 +X 的水平 heading 为 `ψ`，则目标为：

$$
\mathbf g=\mathbf p+\rho[\cos(\psi+\theta),\sin(\psi+\theta)].
$$

| 阶段 | 调用 | 角度分布 |
| --- | --- | --- |
| 回合 reset 后第一个目标 | `_sample_reset_goals` | 当前 reset pelvis 前方 `±10°` |
| 回合中的后续目标 | `_sample_goals` | 生成瞬间 pelvis 前方 `±90°` |

半径为均匀分布：

$$
\rho\sim U(\rho_{\min},5.0),\qquad
\rho_{\min}=\max(\text{goal_tolerance},\text{target_min_distance}).
$$

当前 `target_min_distance=0`，但实际下限不是零，而是 `goal_tolerance=0.4**0.4≈0.693 m`。这是当前代码表达式；旧记录中的 `sqrt(0.5)≈0.707 m` 属于旧参数，不能混用。当前 cfg 中关于旧平方距离阈值的注释没有跟随表达式更新，应以实际数值为准。

`target_min_distance` 设 0 保持当前采样规则；设 2 则变成 `[2,5]`。半径均匀不是扇形面积均匀，近距离每单位面积会更密集。

### 9.2 “前方 180°”保证什么

每次新目标都基于**当时**身体朝向生成，不是世界固定半圆，也不是基于上一个目标的方向。它移除了生成瞬间必须面向后方追点的要求，但不保证：

- 同一固定目标在整个追踪过程中始终位于身体前方；超调、横移或身体旋转后，它仍可能落到后侧。
- 旧、新目标向量之间的夹角不超过 90°；两者分别位于当前 heading 两侧时，夹角可很大。
- 大角度转身绝不会出现；失衡恢复和路径选择依然可能产生较大转动。

因此评估表中的“切换方向夹角 >90°”不直接证明 `_sample_goals` 失效，应同时看目标生成时相对 pelvis 朝向的角度。

### 9.3 到达后短延迟换点

当前规则是“到达或超时后更新目标”，不要求长期驻足：

1. 生成目标时，计时器 `T` 从 `U(5,10) s` 采样。
2. 计算当前目标奖励后，若 `d<goal_tolerance`，令 `T=min(T,0.3 s)`。
3. 每控制步扣除 `step_dt=1/120 s`，计时器到零后采样新目标。
4. 离开容差不会重新启动 0.3 s，也没有“连续停留 0.3 s”的要求。
5. 未到达时，仍在原 5–10 s 的时限到期后换点。

因此即使 1 s 就到达，也会约在首次进入容差后的 0.3 s 换点，不必等到 5 s。5–10 s 是未到达目标的超时范围，不是任何目标的最短存续时间。

目标更新不是 episode done。人体会连续追踪多个目标，直到跌倒或 20 s 超时。跌倒判据当前为 pelvis 高度低于 `0.5 m`；没有额外把倾斜、关节饱和或未到达目标直接设为 done。

## 10. 连续目标跟踪奖励

### 10.1 为什么修改早期奖励

早期版本存在几类冲突：

- 朝向 `clamp(cosθ,0,1)` 在后半平面形成平坦区，无法区分偏后与完全背向目标。
- 目标容差内将速度和朝向直接设为 1，边界两侧可能出现奖励跳变。
- 远近目标共用固定速度奖励，缺少接近时合理降低速度的引导。
- 长时间等待目标更新要求策略驻足，与以持续行走为主的数据分布存在冲突。
- 全方位随机目标带来后转和起停组合，专家覆盖与初始化冲击不足时更容易失败。

当前已采用前向扇形、短延迟换点及连续位置/速度/朝向公式。它借鉴 MimicKit 的任务分解，但当前距离相关速度和近目标朝向淡出是本任务的具体设计，不能写成完全复刻某个版本的 MimicKit。

### 10.2 公式和参数

定义：

$$
\mathbf e=\mathbf g-\mathbf p,\quad d^2=\|\mathbf e\|^2,\quad
\mathbf v=\frac{\mathbf p_t-\mathbf p_{t-1}}{\Delta t}.
$$

所有位置和速度均只取 XY，`p` 是同一个 pelvis link 原点。设 `s=target_slowdown_distance`、`v_max=target_speed`：

$$
\mathbf v^*(\mathbf e)=v_{\max}
\frac{\mathbf e}{\sqrt{d^2+s^2}},
\qquad
\|\mathbf v^*\|=v_{\max}\frac{d}{\sqrt{d^2+s^2}}.
$$

期望速度随距离连续变化：远处接近 `v_max`，接近目标时逐渐降到零，没有在容差边界改变公式。

$$
r_p=\exp(-k_p d^2),\qquad
r_v=\exp(-k_v\|\mathbf v-\mathbf v^*\|^2).
$$

设身体水平前向单位向量为 `f`，目标方向单位向量为 `ê`，`c=clamp(f·ê,-1,1)`，则：

$$
\beta=\frac{d^2}{d^2+s^2},\qquad
r_f=(1-\beta)+\beta\frac{1+c}{2}.
$$

远处更关注面向目标；接近目标时 `β→0`，朝向项平滑趋于 1，避免人物围着几乎重合的目标旋转。目标完全重合时 normalize 有数值保护，`β=0`，没有除以裸距离造成的未定义朝向。

$$
r_{\rm tracking}=w_p r_p+w_v r_v+w_f r_f.
$$

| 参数 | 当前值 | 作用 |
| --- | ---: | --- |
| `position_error_scale` / `k_p` | 0.5 | 距离误差指数衰减 |
| `velocity_error_scale` / `k_v` | 4.0 | XY 向量速度误差指数衰减 |
| `target_speed` / `v_max` | 1.0 m/s | 远距离期望速度的渐近值 |
| `target_slowdown_distance` / `s` | 1.5 m | 减速尺度，同时控制朝向淡出 |
| `position_reward_weight` / `w_p` | 0.5 | 位置贡献 |
| `velocity_reward_weight` / `w_v` | 0.4 | 速度贡献 |
| `facing_reward_weight` / `w_f` | 0.1 | 朝向贡献 |

速度项比较完整 XY 向量，因此横向偏移速度、逆向移动和远处超速都可能降低奖励。它不再只是“朝目标速度达到阈值后全部满分”。

### 10.3 容差与奖励的关系

`goal_tolerance` 只用于到达检测、更新计时器及目标半径下限，不作为奖励内硬切换的阈值。以当前约 0.693 m 的容差为例：

- `r_p≈exp(-0.5×0.693²)≈0.787`，加权位置贡献约 `0.393`。
- 理想速度大小仍约 `0.419 m/s`，不是 0。
- 到达边缘不会自动拿到跟踪奖励 1，也不要求在目标中心停稳。

因此“希望经过或减速靠近目标”和“统计上低速到达”是不同要求。当前 0.3 s 换点加上较宽容差，可能在充分停车之前就启动下一段；低速到达率下降不必然说明跟踪失败。

固定目标下，公式没有容差处的阶跃，但**换目标本身仍是离散任务事件**：目标观测、期望速度和奖励会变化，这是更新指令的结果。当前没有做目标方向或速度指令的低通插值。

远处位置奖励仍是稀疏于距离的指数形式，如 5 m 时 `r_p≈3.7×10^-6`。远处主要依靠速度与朝向项引导；近处则更强调位置和降低速度。大幅增加平衡、动作变化或低速奖励之前，应先判断其是否会鼓励站着不追目标。

## 11. AMP 数据管线：窗口、缓存与更新

本节依据当前安装的 SKRL Torch AMP 实现。字段 `reply_buffer` 是该版本实际使用的名称，语义是策略历史 replay buffer，配置时不能随意改拼写。

### 11.1 一条 AMP 样本是什么

当前 multi/power：

$$
D=53,\quad H=10,\quad D_{\rm AMP}=H D=530.
$$

一个样本是 `[t,t-Δt,…,t-9Δt]` 的完整窗口，展平为 530 维向量，MLP 不会自动把它当作 RNN 序列。相邻帧间隔为控制步 `1/120 s`，首尾跨度 `9/120=0.075 s`；“10 帧”不是 10 个 rollout，也不是 10 个物理步。

`collect_reference_motions(N)` 一次返回 `(N,530)`：

1. 一次抽 N 个 motion id。
2. 为每个 id 抽一个最新时刻 t。
3. 为其构造同一文件的 H 个历史时刻。
4. 一次批量采样 `N×H` 个状态、计算特征并恢复 `(N,H,53)`。
5. 整窗局部化后展平。

所以“新增 512 条专家历史”表示函数一次返回 512 个完整窗口，内部取 5120 帧状态；不是函数逐条调用 512 次，也不需要给每个仿真环境绑定一个专家。

### 11.2 三类存储

| 存储 | 当前容量 | 内容 | 生命周期 |
| --- | ---: | --- | --- |
| Rollout memory | `32×num_envs` | policy transition、reward、value、done 及完整 AMP 窗口 | 每轮收集并用于本轮 PPO/AMP 更新 |
| `motion_dataset` | 200000 窗口 | 专家正样本 | 启动时填满，之后环形刷新 |
| `reply_buffer` | 1000000 窗口 | 旧策略产生的 AMP 负样本 | 每轮优化后追加，满后覆盖旧窗口 |

另外，环境中的 `amp_observation_buffer` 只是每个环境当前的 `H×53` 滚动历史，大小为 `num_envs×H×53`，不是百万条 replay buffer。环境每步输出的窗口被存进 rollout；本轮更新后，这些窗口再被追加到 replay。

### 11.3 按一个仿真环境理解

假设 `num_envs=1`，其余 rollouts/epochs/minibatches 保持当前值：

1. 启动时，learner 用 `ceil(200000/512)=391` 次调用填充专家缓存，共生成 200192 条，环形容量最终保持 200000。
2. 环境 reset 一次，从 reset 分布取姿态及历史，然后 policy 连续与仿真交互。
3. 每步得到一条新的完整 AMP 窗口；32 步后 rollout 共 32 条 transition/window。
4. 更新开始时，`collect_reference_motions(512)` 再调用一次，刷新专家缓存中的 512 条。
5. 用当前判别器给这 32 条策略窗口计算风格奖励，和环境奖励组合，再计算 GAE/return。
6. 当前 rollout 分成 4 个 minibatch，每组 8 条；专家和历史回放各随机取总计 32 条并分 4 组。此时判别器的 4096 上限不会把 8 条扩增成 4096。
7. 6 个 epoch 重复使用这轮准备好的 minibatch，执行 24 次优化。
8. 将当前 32 条策略窗口追加到 replay，再开始下一轮交互。

如果 32 步中发生 reset，该环境会开始新 episode；reset 的调用频率取决于 done，不取决于 rollout 边界。专家刷新和环境初始化没有要求来自同一个片段。

### 11.4 当前 4096 个环境时的实际数量

每轮收集：

$$
N_{\rm rollout}=4096\times32=131072.
$$

PPO 按展平后的连续切片分成 4 组，每组 `32768` 条 transition。当前安装版 `Memory.sample_all` 没有对当前 rollout 随机打乱，按“时间×环境”布局，每组对应连续 8 个控制步的全部环境。SKRL 同时从专家缓存和 replay 各抽 `131072` 条，再分为 4 组；这两类池的采样才是有放回随机采样，池容量不是一次必须全部参与训练的数量。

判别器每组只截取各类前 `4096` 条，因而一次优化 minibatch 使用：

| 类别 | 样本数 | 来源 |
| --- | ---: | --- |
| 专家正样本 | 4096 | `motion_dataset` |
| 当前策略负样本 | 4096 | 按连续切片分组后的当前 rollout |
| 历史策略负样本 | 4096 | `reply_buffer`；首轮为空时回退到当前窗口 |

这三类分别前向通过**同一个**判别器。每条窗口输出一个 logit，4096 条得到 4096 个 logit；sigmoid 后可解释为专家概率。损失函数随后对样本求平均，不会先将 4096 个窗口平均成一个观测。

在当前 `4096×32` 的布局下，判别器截取每组前 4096 条，通常对应本 rollout 第 `0、8、16、24` 个控制步的全部环境窗口；它们仍各自包含 10 帧历史。PPO 则使用每组完整的 32768 条 transition。不能将这一实现描述为“从整轮当前窗口中随机取 4096 条”。

一次 rollout 更新为 `6×4=24` 次优化。专家、replay 和当前 minibatch 在更新开始时准备，本实现不是每个 epoch 都重新从全集抽样或打乱；24 次也不代表 24 批完全不同的专家数据。若之后要改当前负样本的随机覆盖，应作为算法采样变更单独验证，而不是在文档里假定它已经存在。

判别器 4096 的上限与 `num_envs` 没有一一对应关系：它限制的是**优化 minibatch 中每类窗口数量**，不是每步仿真采集数量。4096 环境采一步得到 4096 条，只是数量恰好相同。

### 11.5 判别器损失与风格奖励

当前判别器为 `530→1024→512→1` 的 MLP，隐藏层 ReLU。设 `D(x)=sigmoid(z(x))`：

$$
L_+=-\mathbb E_{x\sim{\rm expert}}\log D(x),
\quad
L_c=-\mathbb E_{x\sim{\rm current}}\log(1-D(x)),
\quad
L_b=-\mathbb E_{x\sim{\rm replay}}\log(1-D(x)).
$$

等量当前/历史负样本拼接后，分类损失为：

$$
L_{\rm BCE}=\tfrac12 L_++\tfrac14 L_c+\tfrac14 L_b.
$$

代码用 `BCEWithLogitsLoss` 直接处理 logit，避免先 sigmoid 再取 log 的不稳定计算。另加输出层权重正则 `0.05`、专家输入梯度惩罚 `5.0`、线性层权重衰减 `10^{-4}`，最后乘 `discriminator_loss_scale=5`。

当前风格奖励为：

$$
r_{\rm style}(x)=-2\log\big(\max(1-D(x),10^{-4})\big).
$$

策略越像专家，风格奖励越高。它不是原始 BCE loss，也不保证落在 `[0,1]`。实际用于 PPO 的奖励为：

$$
r_{\rm PPO}=0.5\,r_{\rm environment}+0.5\,r_{\rm style}.
$$

Actor、critic 和判别器在同一个 rollout 更新阶段执行优化；当前实现将 policy/value/discriminator loss 汇总反向更新，但它们的输入和监督信号各有分工。不会在每个物理步单独训练判别器，也没有为每条 motion 建立一个判别器。

### 11.6 权重、缓存与片段数的关系

专家缓存中的 clip 比例在统计上接近 `motion_weights`，不是精确固定配额。缓存存的是随机时间和插值后的窗口，不是把所有 NPZ 帧逐条拷贝进去。

新建一次续训进程会按当次配置重新填专家池。减少池容量不会改变采样概率的定义，但会增加有限样本误差、重复使用和少数类覆盖不足的风险。

每轮只刷新 512 条时，完全轮换 200000 容量约需 391 轮更新；replay 每轮追加 131072 条，百万容量大致覆盖最近 7.6 个 rollout 的窗口。两种池的“新旧速度”差别很大。

## 12. Multi-Power：功率与动作突变的独立扩展

### 12.1 子类设计

Power 没有重新实现 motion、观测、目标点和 AMP。`_get_rewards` 先调用 multi 的目标奖励/更新逻辑，再加两项：

$$
r_{\rm environment}
=r_{\rm tracking}+r_{\rm power}+r_{\rm action}.
$$

功率函数与动作突变函数均为独立 `@torch.jit.script` helper。普通 multi 没有新增这两个奖励，单 motion 保持自己的原有实现。

### 12.2 机械功率代理

对全部 17 个关节：

$$
P_j=\tau_j\dot q_j,\qquad
C_j=1.2\max(P_j,0)+0.25\max(-P_j,0),
\qquad
C=\sum_j w_j C_j.
$$

正机械功与负机械功的绝对值分别乘 1.2 和 0.25，再按关节加权；不是先对功率全取绝对值后再分正负。当前 `τ` 来自 `robot.data.applied_torque`。对于当前 `ImplicitActuator`，这个字段是框架根据 PD 误差和关节状态计算并限幅的驱动力矩估计，不能视为 PhysX 接触求解后实测的真实驱动力矩。Reward 在控制步结算时读取该字段和关节速度，没有对 4 个物理子步逐一积分。

| 关节组 | X 权重 | Y 权重 | Z 权重 |
| --- | ---: | ---: | ---: |
| 髋，左右同权 | 0.8 | 1.2 | 0.7 |
| 膝，左右同权 | 锁定 | 1.6 | 锁定 |
| 踝，左右同权 | 0.8 | 1.2 | 0.7 |
| 腰 back | 0.3 | 0.6 | 0.3 |

关节权重按 articulation 名称映射，避免依赖固定顺序。Y 轴屈伸关节权重更高，但其他活动 DOF 也有贡献。

$$
r_{\rm power}
=w_{\rm power}\frac{1}{1+C/S},
\qquad
w_{\rm power}=1.0,\quad S=1000.
$$

`power_reward_weight` 控制实际贡献，`power_reward_scale` 控制对功率变化的敏感程度。设 weight 为 0 可做对照，但不会自动关闭动作突变惩罚。该成本是基于估计驱动力矩的加权机械功率代理，不能直接称为人体代谢能耗、耗氧量或生理助力效果。

### 12.3 只惩罚较大的动作突变

动作项使用 `tanh` 后的归一化动作：

$$
r_{\rm action}=-w_a\frac1{17}\sum_{j=1}^{17}
\left[\max(|a_{t,j}-a_{t-1,j}|-\delta,0)\right]^2.
$$

当前 `δ=0.2`、`w_a=0.1`；reset 后首步屏蔽，避免跨 episode 比较动作。阈值内的正常变化不扣分。

这不是关节速度、角加速度、力矩平滑或位置增量惩罚，也没有除以 `Δt`。改变控制频率会改变相同阈值的物理意义；相同动作变化在不同关节上对应的弧度也不同。

由于 `a∈[-1,1]`，每关节最大差为 2，默认动作项理论下界为 `-0.1(2-0.2)^2=-0.324`，常见实际值应看日志。仅凭配置里 `0.1` 不能断言它主导了训练，也不能保证它足以防止摔倒。

### 12.4 奖励尺度与“省力但不愿迈腿”

普通跟踪奖励权重和为 1；增加 power 后环境奖励可以大于 1，这不违反 PPO 或 AMP 的要求。真正的问题是各项对行为和回报差异的影响：

- 低功率时 `r_power` 接近 1，可能与整个跟踪奖励的最大尺度相当。
- 高功率迈步会降低 power 分数；若跟踪改善补偿不足，可能形成慢走、停着或小步拖行的局部最优。
- 较大的动作变化惩罚也可能约束起步、跨步和失衡恢复，但当前有阈值，必须统计超阈值频率及实际扣分。
- AMP 风格奖励也参与竞争，专家低速/起停覆盖和策略判别得分会影响最终选择。

例如对单个状态，`r_power≈0.84` 且 weight=1 时，对应 `C≈1000(1/0.84-1)≈190.5`。若 0.84 是日志均值，这只能作等效尺度估计：非线性变换的均值不能精确反推出平均功率。这也不是“功率奖励占 PPO 回报 84%”；日志是环境内实际加权贡献，之后还有 task/style 混合，且风格奖励不以 1 为上限。

`reward-position/velocity/facing` 也已经乘各自的 `0.5/0.4/0.1`。若 facing 记录为 0.07，其未加权值约 0.7，而非朝向只做到了 7%。平均贡献大不等于学习梯度大，应结合状态、项的变化和消融判断。

推荐先从稳定 multi checkpoint 做 power 续训，固定评估协议，分别比较：原 multi、仅 power、仅动作突变、两者同时。功率项可降低 weight 或调整 scale，但不要同时改 goal、reset、gamma 和 motion 权重后把改善都归因于功率系数。

## 13. 当前超参数、显存和续训

### 13.1 当前 multi/power 训练快照

两份 YAML 的数值配置当前一致，主要日志目录不同：

| 项目 | 当前值 |
| --- | --- |
| 环境数 / episode | 4096 / 20 s，约 2400 控制步 |
| 物理 / 控制频率 | 480 / 120 Hz |
| policy / value | `55→1024→512→17` / `55→1024→512→1` |
| discriminator | `530→1024→512→1` |
| rollouts | 32 |
| learning_epochs / mini_batches | 6 / 4 |
| discount_factor / lambda | 0.995 / 0.95 |
| learning_rate | `1e-5`，无 scheduler |
| ratio_clip / value_clip | 0.2 / 0.2 |
| grad_norm_clip | 1.0 |
| value_loss_scale / discriminator_loss_scale | 2.5 / 5.0 |
| entropy_loss_scale | 0 |
| Gaussian initial_log_std / fixed_log_std | -2.9 / True |
| task / style 权重 | 0.5 / 0.5 |
| 专家池 / replay / 每轮专家刷新 | 200000 / 1000000 / 512 |
| discriminator_batch_size | 每组每类最多 4096 |
| time_limit_bootstrap | False |
| trainer.timesteps | 600000，可由 CLI 覆盖 |

训练日志中的 timestep 是一次向量化控制交互；4096 环境会同时产生 4096 条 transition。600000 timesteps 对应约 `600000/32=18750` 次更新，而不是只采集了 600000 条单环境样本。`--max_iterations` 在当前入口中会乘 rollouts 后覆盖总 timesteps。

### 13.2 标准差与 gamma

固定 log standard deviation 为 -2.9 时，latent Gaussian 的 `σ=exp(-2.9)≈0.055`。它提供训练探索噪声，mean 由状态网络输出；`fixed_log_std=True` 使这个标准差不学习，所以 TensorBoard 曲线近似恒定是预期行为。环境 `tanh` 后动作的实际方差还与 mean 和饱和程度有关，不是处处固定 0.055。

`discount_factor` 就是 `γ`。从 0.99 提高到 0.995 会提高远期奖励权重，粗略时间尺度 `1/(1-γ)` 从 100 增至 200 控制步，即约 0.83 s 到 1.67 s；这只是折扣尺度，不是策略只能看这么久。GAE 还受 `λ`、rollout 和 value bootstrap 影响。

提高 gamma 后曾观察到 value loss 振荡增大，也有后续评估成功率提升的记录。Return 尺度、目标非平稳和价值估计难度都会变化，不能单凭 value loss 变大否定它，也不能由一个 seed 就证明更优。当前源 YAML 为 0.995。

### 13.3 为什么 15/20 帧容易显存不足

显存主要不只用于网络，AMP 缓存会复制大量完整窗口。仅计算 float32 的三个 AMP 主存储：

$$
M\approx4D H(N_{\rm expert}+N_{\rm replay}+N_{\rm env}R)\ {\rm bytes}.
$$

代入 `D=53`、`R=32`、`N_env=4096`：

| H | 专家池 | replay | rollout AMP | 三者合计 |
| --- | ---: | ---: | ---: | ---: |
| 10 | 0.395 GiB | 1.974 GiB | 0.259 GiB | 2.628 GiB |
| 15 | 0.592 GiB | 2.962 GiB | 0.388 GiB | 3.942 GiB |
| 20 | 0.790 GiB | 3.949 GiB | 0.518 GiB | 5.256 GiB |

这里还没有计入 PhysX、原始 motion/body 张量、其他 rollout 字段、预处理、判别器前向/反向及专家/回放随机取样产生的临时张量。特别是当前实现先抽取整轮大小的专家/回放 batch，再截断为判别器上限，因此只降低 `discriminator_batch_size` 不会释放所有相关显存。

可按以下顺序控制显存：

1. 先缩小百万 replay 或专家缓存。若只想使 15 帧时两类长期池的原始占用近似保持 10 帧水平，可将容量约乘 `10/15`；这只是内存预算示例，不是已验证的最优采样容量。
2. 再降低 `num_envs`，同时减少 PhysX 状态、rollout 和临时 batch；两个长期池不会随环境数自动缩小。
3. 降低判别器 batch 可减少反向激活开销；降低 minibatch 样本量也会影响优化。
4. 若仍不足，再考虑单独改造数据存储/分块采样，而不是直接改全局框架影响已有任务。

15 帧的首尾时间跨度只有 `14/120≈0.117 s`，20 帧为 `0.158 s`。更多帧提供更长上下文，但不是自动覆盖一次完整起停，也不是优先于修复数据/任务逻辑的保证性改进。

### 13.4 缓存有没有可计算的下限

没有只由 motion 文件数或原始帧数决定的最优容量。专家采样允许插值和有放回抽样，容量小于“全部帧数”不等于一定无法使用。

对 clip 概率 `p_i`，池容量 M 中该 clip 的期望窗口数为 `Mp_i`，一次都没抽到的概率为 `(1-p_i)^M`。若关注 clip 中只占比例 `f_i` 的起停状态，则有效概率约为 `p_i f_i`；真正稀缺的往往是这些阶段，而不是整个文件。

这些公式可估计覆盖风险，但不保证独立性、动作多样性或不发生过拟合。实际应检查最小类别/最短阶段的窗口数、判别器泛化、成功率和风格质量。不能因为 motion 总帧数少，就认为百万缓存都是独立信息。

### 13.5 公平比较与 checkpoint 兼容

降低并行数会同时改变每轮样本量和同样 timesteps 下的总交互量。例如 4096→2048、rollout 仍 32 时，每轮 transition 减半。若 15 帧实验必须降环境数，最好增加一个“10 帧、相同低环境数及缓存”的对照，再比较 15 帧，避免将 batch 或数据预算变化误认为历史帧数的效果。

改变 H 会改变判别器输入维数和 AMP scaler 尺寸。10 帧 checkpoint 不能直接完整加载到 15 帧 AMP 网络；policy/value 的输入仍可相同，但若要迁移需明确选择性加载并处理新判别器/归一化，当前标准 `--checkpoint` 不是自动适配工具。

Multi→Power 在 H、观测/动作、模型和网络一致时可以加载完整 checkpoint。`--checkpoint` 会恢复已保存的网络、scaler 及 optimizer 等状态，但不是恢复整个仿真现场；环境、rollout、专家池、replay、trainer 计数和随机过程会重新建立。

所以续训的 TensorBoard 横轴和 `agent_160000.pt` 编号从新 run 计数，并不表示网络随机初始化。比较时要记录“从哪个 checkpoint 续训了多少步”，不能把父 run 的 600000 和子 run 的 160000 当作同一连续 event 文件。Optimizer 状态加载也可能带回原学习率，修改 YAML 后应核对实际优化器日志。

## 14. 评估：指标、失败分组与正确解读

### 14.1 评估行为

[evaluate_skeleton.py][evaluate] 在本管线用于 multi 和 multi_power 的目标跟踪评估，不是任意任务的通用成功率定义。它默认 headless，读取 policy 均值网络和 checkpoint 观测归一化做确定性推理，不进行 AMP/PPO 优化。

脚本按当前任务配置创建环境；它**不会为这两个任务自动完整恢复 checkpoint 同目录下的旧 env.yaml**。因此仅改当前 motion/reset/goal 配置再测旧模型，已经改变评估分布。

每个 seed 完成指定 episode 数，给各并行环境分配固定回合配额，避免先收集快速跌倒的回合导致偏差。统计在目标更新和自动 reset 前读取物理状态。评估不启动训练判别器和 AMP 样本池，也不录制 Viser；脚本会显式关闭环境 CSV 文件及物理回调，即使单环境评估也不会继续逐帧写 CSV。

### 14.2 指标定义

| 指标 | 分子 / 分母 |
| --- | --- |
| 整回合存活率 | 无跌倒且达到 episode 时限的回合 / 完成回合 |
| 跌倒率 | 跌倒结束的回合 / 完成回合 |
| 初始化后 1 s 内跌倒率 | 持续时间不超过阈值的跌倒回合 / 完成回合 |
| 至少到达一次目标的回合比例 | 曾进入过任一目标容差的回合 / 完成回合 |
| 整回合跟踪成功率 | 存活、至少结算一个目标周期、所有已结算目标都到达的回合 / 完成回合 |
| 目标到达率 | 曾进入容差的已结算目标 / 已结算目标 |
| 目标未到达率 | 整周期未进入容差的已结算目标 / 已结算目标 |
| 低速到达率 | 周期内曾在容差中且 XY 速度≤阈值的已结算目标 / 已结算目标 |
| 平均回合时长 | 完成回合持续时间的平均值 |

存活率以 **episode** 为单位；目标到达率以 **目标周期** 为单位，可以称为该口径下的目标成功率，但不能等同于回合成功率。

目标超时换点或跌倒时结算。跌倒前已到达的目标仍可记为到达，同时记为“跌倒关联”；跌倒前从未进入容差才是“跌倒漏目标”。回合到时但当前目标尚未到期的周期单列为截尾，不记漏目标，也不放入目标率分母。

低速到达只要求一次满足，默认阈值 0.2 m/s，不要求连续停稳，更不是训练 done 条件。若目标生成时已在容差内也可能计到达，比较时必须保持一致；当前按容差作为采样下限，通常已避免生成在范围内部。

### 14.3 失败分组

脚本已经扩展以下诊断：

| 分组 | 用于回答 |
| --- | --- |
| 目标生成时距离 | 远目标是否更难、时限是否足够 |
| 目标生成时相对 pelvis 朝向 | 是否集中失败在侧向或后方 |
| 旧、新目标方向夹角 | 是否与指令切换相关 |
| 目标结算时运动阶段 | 行走、加速、减速或静止关联 |
| 初始化 motion 类型和片段 | 哪些 reset 来源具有更高失败风险 |
| 初始化瞬时运动阶段 | 初始支撑/速度阶段是否相关 |
| 切换角度 × 事件阶段 | 是否集中于大角度变化及起步组合 |

诊断边界：

- 初始化阶段由采样时刻及未来约 0.4 s 的速度变化估计，不是人工接触标签。
- 运行阶段由骨盆速度快慢平滑趋势和阈值近似划分，跌倒用上一有效控制状态，仍可能把失衡前速度变化分类为“起步/加速”。
- “全部跌倒被归入加速”不证明加速是因果，也不证明专家起步片段是唯一问题。
- “上一目标已在容差内”基于切换瞬间的位置，不是独立的精确转角分类。
- 切换夹角不是人体累计 yaw 转角；分组发生时间也不同于初始化阶段。
- 4–6 m 是显示分箱，目标上限为 5 m 时，该箱实际只有 4–5 m 数据。
- 小样本组的 0% 或 100% 不能与大样本组直接比较，应保留计数并跨 seed 汇总。

当前评估脚本没有输出机械功率均值、每米能耗、动作超阈值率或饱和率。判断 power 是否真的节省运动成本，还需利用日志/测试 CSV 或另行扩展这些指标，不能仅凭功率 reward 更高得出结论。

## 15. Multi 和 Power 的实验问题、处理与结论

### 15.1 按任务演进归纳

| 阶段 / 问题 | 依据与解释 | 已采用的处理 / 尚需验证 |
| --- | --- | --- |
| 单片段可行，多片段跟踪明显更难 | 任务需要跨步态、转弯、起停，状态分布扩大 | 新增 MotionLib、目标观测和跟踪奖励，保留单片段验证入口 |
| 长距离目标下站着、步速慢 | 目标时限与实际速度不匹配，稀疏位置项及奖励冲突均可能参与 | 最大距离曾从 8 m 降到 5 m；单独缩距离重训未明显解决全部失败 |
| 后方目标和大角度转身易失败 | 早期 135–180° 组到达率明显低于正前方组 | 后续目标改为当前前方 ±90°，显式 U-turn 片段注释 |
| 初始化后冲击与转弯中段不稳定 | 随机姿态、非零速度和接触未建立共同影响 | reset 分布与专家分布解耦，限制 reset motion，首目标 ±30° 后进一步改 ±10° |
| walk1-only 也仍有约三分之一回合跌倒 | 后续目标切换与策略稳定性仍有问题 | 不把全部失败归因于初始化或某个 motion；继续分组诊断 |
| long_walk 中含转向/回头 | 文件名不等于纯直行 | 当前 long_walk 不参与 reset，但仍保留部分专家样本 |
| walk8 初始化风险高 | 具体片段早期跌倒率明显偏高 | 当前 reset 不包含 walk8；是否从专家集删除需训练消融 |
| 容差边界速度/朝向奖励跳变 | 旧版容差内直接赋 1 | 已改为全距离连续公式，容差只控制到达/更新 |
| 到达后长时间驻足与数据不匹配 | 持续步行为主，等待期可诱发不自然站立/再起步 | 已改首次到达后约 0.3 s 换点，不要求持续驻足 |
| 增加最小距离未必提高成功率 | 目标更远也增加移动量，减少简单目标；评估分布改变 | 参数已支持，当前取 0，实际下限仍为容差 |
| 续训初期稳定，训练后 min 回落 | 策略继续适应新分布，探索和优化可改变稳定基线 | 用固定评估及多个 checkpoint 选模型，不以 min 单独判断 |
| gamma=0.995 后 value loss 振荡 | Return 尺度和价值拟合难度变化 | 当前保留 0.995，以固定成功率和行为比较，而非只看 loss |
| AMP 增到 15 帧显存不足 | 百万 replay、专家池及临时批次都随 H 增大 | 优先预算缓存/并行数；目前不将 15 帧写为已完成验证 |
| Power 存活高但不愿迈腿 | 功率、动作项、跟踪与风格存在优化折中 | 需要分项消融和实际行为/成本统计，不能仅从两个系数直接定性 |

### 15.2 两个有代表性的 multi 评估

此前同为 seed=42、300 回合，任务规则与数据配置经历变化，结果用于说明诊断转移，不是严格单因素消融：

| 指标 | 仅 walk1 reset 的一次旧评估 | 连续奖励/短延迟换点后的另一轮评估 |
| --- | ---: | ---: |
| 存活率 | 65.67% | 76.33% |
| 回合跟踪成功率 | 65.33% | 73.00% |
| 目标到达率 | 89.47% | 94.05% |
| 低速到达率 | 79.42% | 15.06% |
| 1 s 内跌倒率 | 3.33% | 5.67% |

这说明到达/存活改善与“更容易低速到达”可以方向不同。短延迟换点降低长期驻足负担，但不保证停车；初始片段、策略和评估分布变化也会影响数据，不能从此表计算某一奖励项的净效果。

后一轮中，walk8 的 39 个初始化回合有 20 次跌倒，约 51.3%；10 次在 1 s 内，约 25.6%。相比之下，两条起停初始化共 45 回合仅 2 次跌倒且没有早期跌倒。这是值得优先排查 walk8 reset 的依据，仍不等于 walk8 所有专家窗口都错误。

随后两种 walk8 权重对照使用**同一 checkpoint，仅改评估配置**。确定性评估不训练判别器，因此单改专家权重本身不会让策略即时“少模仿 walk8”。如果还删除文件/改变候选集，reset 随机数映射与任务轨迹也可能变化，连锁影响整个回合。此类差异不能作为“删除专家 walk8 已训练得更好”的证据，需重新训练或预先固定 reset/goal 序列验证。

### 15.3 最近 power 评估暴露的主要问题

最近提供的 power 三 seed 汇总，每 seed 300 回合：

| 指标 | 结果 |
| --- | ---: |
| 存活率 | 92.67%（834/900） |
| 跌倒率 | 7.33%（66/900） |
| 1 s 内跌倒率 | 2.11%（19/900） |
| 回合跟踪成功率 | 79.22%（713/900） |
| 目标到达率 | 95.02%（3702/3896） |
| 低速到达率 | 58.09%（2263/3896） |
| 平均回合时长 | 18.69 s |

不是“所有跟踪都很差”，而是仍有局部失败，并且部分失败已从跌倒转向**活着但没有追到目标**：

- 194 个未到达目标中，66 个属于跌倒漏目标，约 128 个没有以跌倒结算。
- 4–6 m 箱的 789 个目标中未到达 93 个，约 11.8%；其中仅 13 个是跌倒漏目标，剩余约 80 个是未摔倒但超时未到。
- 静止组 57 个结算目标有 48 个漏目标，和可视化中“不愿迈腿”的观察一致，但阶段分类仍是启发式。
- 66 次跌倒里，约 51 次发生在首个目标阶段，说明剩余稳定性瓶颈仍值得从 reset 后接触与起步看起。

存活率 92.67% 与回合跟踪成功率 79.22% 的差距表明，优化不能只追求不摔。若为了增加存活再加强站立、平衡或低功率偏好，可能进一步增加漏目标。应先固定相同评估分布，对比原 multi 与 power 的远目标超时、速度、位移和实际功率，再决定调整功率权重还是动作项。

### 15.4 已保存 run 的配置对照

以下从各 run 的 `params/env.yaml`、`params/agent.yaml` 核对；共同日志根目录为 `logs/skrl/humanoid_amp_skeleton/`：

| run | 类型 | 初始扇形 | reset motion | gamma | 本 run 步数 |
| --- | --- | ---: | --- | ---: | ---: |
| `humanoid_amp_skeleton_multi_walk/2026-11-26_21-43-53_amp_torch` | multi 基准 | ±30° | walk1–10、start_stop1/4 各 1 | 0.99 | 600000 |
| `humanoid_amp_skeleton_multi_walk/2026-11-27_16-43-43_amp_torch` | multi 后续 run | ±10° | walk1–5 各 1，start_stop4 为 0.5 | 0.99 | 160000 |
| `humanoid_amp_skeleton_multi_walk/2026-11-28_13-38-45_amp_torch` | multi 后续 run | ±10° | 同上 | 0.995 | 160000 |
| `humanoid_amp_skeleton_multi_power_walk/2026-11-28_19-21-00_amp_torch` | power | ±10° | 同上 | 0.995 | 160000 |

上述均为 4096 环境、H=10、rollouts=32、mini_batches=4、学习率 `1e-5`，目标上限 5 m。最新 run 的显式 min 为 0；较早未保存该字段的 run 应按当时采样代码解释，不能把字段缺失当作数值已相同。

Power run 保存的参数为 power weight=1、scale=1000、action threshold=0.2、weight=0.1。两个重要基准 checkpoint 曾用于讨论：

- `2026-11-26_21-43-53_amp_torch/checkpoints/agent_600000.pt`。
- `2026-11-27_16-43-43_amp_torch/checkpoints/agent_160000.pt`。

参数文件不记录所有父 checkpoint 关系，也不冻结以后被覆盖的 motion 文件。续训关系应另存启动命令；“最后 checkpoint”“best_agent”和“评估最佳 checkpoint”不一定是同一个模型。

### 15.5 尚未修复的终止 AMP 窗口问题

当前 multi 没有在自动 reset 前单独保存 terminal AMP window。Isaac Lab 的 step 流程先计算 done/reward，对结束环境执行 reset，然后生成返回观测。此时 `extras["amp_obs"]` 对结束环境可能已经是新 episode 的初始化历史，SKRL 却将它作为刚才 transition 的 AMP 窗口。

这不是新增 `motion_reset_weight` 才产生的问题。此前随机 reset 同样会替换状态；现在 reset 与专家分布显式分离后，更容易看出终止动作和 returned window 不一致。`_amp_reset_mask` 解决的是新回合历史配对和移位，**没有保存跌倒前 terminal window**。

潜在影响是跌倒 transition 的风格分数和 replay 负样本混入重置后的正常窗口，削弱判别器对失败边界的学习。它不能单独解释全部摔倒，也不能由评估器在 reset 前读取状态就认为训练链路已被修复。

后续正确处理应在 reset 前从终止物理状态和旧历史构造 terminal window，在返回信息中为 done 环境替换对应 AMP 样本，同时保持 policy next observation 为 reset 后状态。专家、在线策略和 terminal 窗口必须采用相同特征顺序、局部化和时间排列。本次文档整理不修改该逻辑，当前仍需独立实现与验证。

## 16. TensorBoard、CSV 和可视化的分工

### 16.1 如何看训练质量

优先联合看 episode mean/max、加权跟踪分量、目标距离/速度、功率/动作贡献、AMP style 和固定评估，而不是只看总 reward：

| 现象 | 合理解释与检查 |
| --- | --- |
| max≈2400，mean≈1800，min 很低 | 部分回合能活满，但存在失败尾部；不表示统计必然错误 |
| mean 上升 | 通常生存改善，但不保证去追目标 |
| facing 持续上升，position 不变 | 朝向更好，可能仍慢走或不移动 |
| reward-power 上升，远目标漏点增加 | 可能在用更少运动换取功率回报 |
| value loss 波动 | 价值拟合/return 尺度变化，需看行为和成功率 |
| min 后期降低 | 罕见失败、分布变化和探索均可造成，不能仅靠延长训练解决 |

当前 SKRL 用最近完成 episode 的有界队列（最多 100 条，写日志后清理）计算 timestep min/mean/max，并在日志周期汇总。它不是所有环境当前 age 的最小值，也不是从训练开始的全局最小值。并行 4096 个环境时，少量很短回合就能显著拉低 min，而大部分环境仍可存活。

Min 理论上不必接近 2400 才算可用；它对极少数失败敏感。当前 DirectRLEnv 初始化和 reset 都将 `episode_length_buf` 置零，当前训练入口没有主动随机化 episode 进度，因此不能把初期 min=1 默认解释为“随机到回合末尾所以立刻超时”。应记录该步的 terminated/truncated、reset 后 pelvis 高度、初始速度、穿透和数值状态；参考帧可能已接近终止高度，物理冲击也可能在一个控制步内触发终止。只有核实某个历史版本确实随机化过回合进度，才能用部分回合解释它的启动统计。

评估器会正常 reset 并统计完整回合，因此其存活率比训练 min 更适合判断最终效果。它仍是在指定难度与分布下的结论，不代表所有姿态或任意目标都稳定。

### 16.2 日志和测试 CSV

Multi 已将重复环境奖励日志精简为 `extras["log"]`，由 trainer 记录；典型键包括：

- `reward-position/step`、`reward-velocity/step`、`reward-facing/step`：已乘任务子项权重。
- `task/goal_distance/step`、`task/goal_speed/step`、`task/toward_goal_speed/step`：距离与速度诊断。
- Power 额外的 `reward-power/step`、`task/human_power/step`、`reward-action_rate/step`。

测试 CSV 仍保留。当前环境在单环境或指定 render mode 的测试场景会安装物理回调，记录第一个环境的力矩、下肢关节位置/速度及动作。它可能按物理步写入并触发 GPU→CPU 同步，应与轻量 Viser 记录区分；普通多环境 headless 训练通常不触发此路径。

### 16.3 蓝柱和红色 heading marker

蓝色细柱表示当前目标位置，更新目标后移动；它只是可视化，不是有质量、碰撞的物体。红色粗箭头表示 pelvis 局部 +X 在地面的投影方向，高度随 pelvis 变化；不是目标方向、速度或受力方向。

`show_goal_marker` 与 `show_heading_marker` 默认开启，Isaac GUI 中才创建，heading 更新最多 30 Hz；headless 不创建这些显示标记。普通训练/播放入口可用 Hydra 设置：

~~~text
env.show_heading_marker=False
env.show_goal_marker=False
~~~

Viser 的“显示目标与骨盆朝向”选项共同控制红箭头和蓝柱，默认开启。红箭头由已有 pelvis pose 重建，不新增训练观测或必要的轨迹字段。

### 16.4 30 Hz Viser 记录与性能

`train_viser.py` 的 `--record_motion` 默认关闭。开启后，每次 checkpoint 保存触发记录**后续正常训练交互**中的指定一个环境，不增加仿真步，也不另跑策略。它不是从 PPO batch 直接导出：PPO batch 没有完整 visual body 的所有世界位姿和回放几何。

当前已做的记录优化：

- 控制仍为 120 Hz，轨迹最多 30 Hz，当前每 4 个控制步保存一帧。
- 先选择一个环境再取位姿，不把 4096 环境复制到 CPU。
- 使用有界 GPU 缓冲；片段结束时一次批量 CPU 传输，压缩和写盘交给后台线程。
- 跳过帧之间的 reset 标记仍会累计保留；body 几何单独导出复用。

`record_motion_frames` 名称沿用旧接口，实际单位是**记录窗口覆盖的控制步数**。2400 表示约 20 s 的训练交互，最多保存 600 帧，不是 2400 个 30 Hz 视频帧。当前不会因设置 2400 而额外仿真 2400 步。

窗口越长，状态读取、拷贝、缓存和写盘仍越多；后台写盘也不等于零成本。此前长记录窗口显著拖慢训练，当前已改为 30 Hz 和批量传输；如仍需判断成本，应在相同配置下对比关闭记录、短记录和长记录的实际吞吐，而不能只看启动时波动的 ETA。

Viser 是独立浏览进程。Multi 没有绿色参考人是当前设计：它使用 `_motion_lib`，没有唯一连续参考相位；记录器的绿色参考只对 `_motion_loader` 生成独立循环。即使单 motion 有绿色参考，也不意味着与策略每一帧相位配对。

[test_viser_replay.py][replay-test] 用 CPU fake env 验证记录触发、节流、目标/reset 标记、长窗口和文件读写；它不验证 Isaac 渲染或策略质量。

## 17. 当前可复现流程与命令

以下命令从项目根目录运行，使用已配置 Isaac Lab 的 Python 环境；路径占位符需替换。

### 17.1 资产与数据检查

~~~bash
python source/isaaclab_exo_rl/isaaclab_exo_rl/assets/inspect_asset.py \
  --asset HUMANOID_SKELETON_17_CFG --steps 10 --headless

python source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp_skeleton/motions/motion_viewer_skeleton.py \
  --file datas/amc/walk1.npz
~~~

新数据接入顺序是：检查格式与模型匹配 → viewer 检查方向/足部/尖峰 → 单 motion AMP → 纳入 MotionLib → 固定协议评估 multi。重定向、viewer 和单 motion 成功各自只证明对应环节，不能跳过动力学任务验证。

### 17.2 训练和续训

~~~bash
# 单 motion：实际文件以 single cfg 为准
python scripts/skrl/train_viser.py \
  --task Humanoid-AMP-Skeleton-Walk-Direct \
  --algorithm AMP --num_envs 4096 --headless

# 多 motion 目标跟踪
python scripts/skrl/train_viser.py \
  --task Humanoid-AMP-Skeleton-Multi-Walk-Direct \
  --algorithm AMP --num_envs 4096 --headless

# 从兼容的 multi checkpoint 继续训练 power
python scripts/skrl/train_viser.py \
  --task Humanoid-AMP-Skeleton-Multi-Power-Walk-Direct \
  --algorithm AMP --num_envs 4096 --headless \
  --checkpoint /path/to/multi/checkpoints/agent.pt \
  --max_iterations 5000
~~~

上例 `5000×32=160000` 个本 run 控制交互。默认不加 `--stage`，使用 YAML 的固定 task/style 权重；该选项会启用另一套阶段权重调度，不能无意中混入基线对照。

可选记录：

~~~text
--record_motion --record_motion_frames 2400 --record_motion_env_id 0
~~~

### 17.3 无界面评估

~~~bash
# 每 seed 300 个完整回合
python scripts/skrl/evaluate_skeleton.py \
  --task Humanoid-AMP-Skeleton-Multi-Walk-Direct \
  --checkpoint /path/to/multi/checkpoints/agent.pt \
  --seeds 42 43 44 --episodes 300 --num_envs 32

python scripts/skrl/evaluate_skeleton.py \
  --task Humanoid-AMP-Skeleton-Multi-Power-Walk-Direct \
  --checkpoint /path/to/power/checkpoints/agent.pt \
  --seeds 42 43 44 --episodes 300 --num_envs 32 \
  --stop_speed 0.2 --early_failure_time 1.0
~~~

可选 `--reset_strategy random`、`random-start`、`default`。该脚本不是 Hydra 训练入口，不能假定任意 `env.xxx=...` 都会被接受。比较 reset 策略时，其余配置及成功口径要固定。

### 17.4 播放和回放

~~~bash
python scripts/skrl/play.py \
  --task Humanoid-AMP-Skeleton-Multi-Power-Walk-Direct \
  --algorithm AMP --num_envs 1 \
  --checkpoint /path/to/power/checkpoints/agent.pt

python scripts/viser_replay.py \
  --logdir logs/skrl/humanoid_amp_skeleton --port 8080
~~~

`play.py` 展示策略行为，不计算上述成功率；Viser 展示之前保存的轨迹，不重新执行 checkpoint。

## 18. 后续验证与实验归档

当前主线已经完成模型和格式适配、单动作验证、MotionLib 多动作、独立 reset 采样、前向目标、连续奖励、到达后短延迟换点、power 子类和失败分组评估。尚不能写成已经解决的内容包括：所有 motion 尖峰清理、terminal AMP window 修正、15/20 帧的公平对照，以及 power 对实际运动成本和风格质量的独立收益。

后续建议按因果更清晰的顺序验证：

1. 固定当前目标/初始化分布和多 seed 评估，选取稳定 multi checkpoint。
2. 修复并验证终止 AMP 窗口；清理高风险 motion、补低速与连续起停/左右转弯数据，分别做对照。
3. 在相同数据与任务下比较 gamma、历史帧数和缓存；显存限制引起的并行数变化也要有匹配基线。
4. 由相同 multi checkpoint 分支训练 power 与动作项的消融，联合观察存活、目标到达、远目标超时、运动速度和机械功率。
5. 区分“任务更容易”“策略更稳定”和“相同行为下更省力”，不要用单一总 reward 代替这三项结论。

每次实验至少归档：启动命令、父 checkpoint、代码版本/差异、`params/env.yaml`、`params/agent.yaml`、motion 文件及校验值、采样权重、控制/物理频率、训练交互预算、评估 seeds/episode 数、原始统计输出及可选回放。先确定比较协议，再解释成功率变化，才能将这条管线用于论文中的可靠对照。

[asset]: ../source/isaaclab_exo_rl/isaaclab_exo_rl/assets/humanoid_skeleton_17.py
[inspect]: ../source/isaaclab_exo_rl/isaaclab_exo_rl/assets/inspect_asset.py
[single-env]: ../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp_skeleton/humanoid_amp_skeleton_env.py
[single-cfg]: ../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp_skeleton/humanoid_amp_skeleton_env_cfg.py
[multi-env]: ../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp_skeleton/humanoid_amp_skeleton_multi_env.py
[multi-cfg]: ../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp_skeleton/humanoid_amp_skeleton_multi_env_cfg.py
[power-env]: ../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp_skeleton/humanoid_amp_skeleton_multi_power_env.py
[power-cfg]: ../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp_skeleton/humanoid_amp_skeleton_multi_power_env_cfg.py
[loader]: ../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp_skeleton/motions/motion_loader_skeleton.py
[motionlib]: ../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp_skeleton/motions/motion_lib_skeleton.py
[motion-viewer]: ../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp_skeleton/motions/motion_viewer_skeleton.py
[single-yaml]: ../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp_skeleton/agents/skrl_walk_amp_cfg.yaml
[multi-yaml]: ../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp_skeleton/agents/skrl_multi_walk_amp_cfg.yaml
[power-yaml]: ../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp_skeleton/agents/skrl_multi_power_walk_amp_cfg.yaml
[heading-marker]: ../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp_skeleton/utils/heading_marker.py
[train]: ../scripts/skrl/train_viser.py
[evaluate]: ../scripts/skrl/evaluate_skeleton.py
[replay]: ../scripts/viser_replay.py
[replay-test]: ../scripts/test_viser_replay.py
