# Isaac Lab 外部项目初始化与基础 Exo AMP 流程

整理日期：2026-10-20。本文依据本机 `/home/hy/IsaacLab` 的模板生成器及当前 `isaaclab_exo_rl` 实现编写。前半部分可用于从空目录复现外部项目，后半部分记录当前 `exo_amp` 的设计和运行方法。文中的创建、安装和 Git 命令是操作说明；已有项目按对应阶段使用即可。

## 1. 环境、官方框架和自己的项目分别放什么

当前目录关系：

```text
/home/hy/
├── IsaacLab/                          # 官方框架源码，提供 isaaclab.* 等包
├── miniconda3/envs/env_isaaclab/       # Python、依赖及安装信息
├── isaacsim_assets/                   # 本机仿真资产
└── workspace/
    └── isaaclab_exo_rl/               # 自己的代码、任务、文档和 Git 仓库
```

| 部分 | 职责 |
| --- | --- |
| Isaac Sim | 提供仿真应用、USD 场景、PhysX 物理和渲染等能力 |
| Isaac Lab | 提供机器人资产接口、并行场景、RL 环境基类、配置和任务工具 |
| SKRL | 提供当前任务使用的 AMP、PPO 更新、网络、采样缓存和训练器 |
| `isaaclab_exo_rl` | 定义自己的机器人配置、观测、动作、奖励、重置和训练入口 |
| Conda 环境 | 让运行脚本使用一致的 Python、依赖版本及 Isaac Sim 环境配置 |

安装后的 `isaaclab` 可以像其他 Python 包一样导入；它同时依赖 Isaac Sim 的运行环境。本机官方框架通过源码安装使用，editable 安装会使导入指向源码目录，因此仍应保留 `/home/hy/IsaacLab`。

自己的项目不需要复制官方的 `isaaclab/assets`、`isaaclab/envs` 等实现。例如：

```python
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab_exo_rl.assets import HUMANOID_28_CFG
```

前两行使用官方框架，第三行使用自己的资产配置。Python 依据当前环境中的包安装信息查找模块；两个仓库在文件系统中是否相邻，不决定这些导入能否成功。

以下流程以已经验证可用的 `env_isaaclab` 为基础。新电脑应先按所用 Isaac Lab 版本的官方安装说明配置匹配的 Isaac Sim、Python、PyTorch 和驱动；生成一个外部项目不会自动完成整套仿真环境安装。本机当前使用 Python 3.10、Isaac Sim 4.5。

## 2. 从空文件夹生成官方模板

### 2.1 准备目录并启动生成器

下面展示创建全新项目的流程。当前 `isaaclab_exo_rl` 已存在，保留已有内容，后续直接进入安装和运行阶段。

```bash
conda activate env_isaaclab
mkdir -p /home/hy/workspace/isaaclab_exo_rl
cd /home/hy/IsaacLab
./isaaclab.sh --new
```

也可以用 `./isaaclab.sh -n`。该命令会先安装模板生成器所需依赖，再进入交互选择。

按本机生成器的提示填写：

| 提示 | 建议填写或选择 |
| --- | --- |
| Task type | `External` |
| Project path | `/home/hy/workspace` |
| Project name | `isaaclab_exo_rl` |
| Isaac Lab workflow | `Direct \| single-agent` 和 `Manager-based \| single-agent` |
| RL library | 当前任务使用 `skrl`；需要保留其他训练入口时可额外选 `rsl_rl` |
| SKRL algorithms | `PPO` 和 `AMP` |

**`Project path` 是父目录。** 本机生成器按 `os.path.join(project_path, project_name)` 创建最终目录。因此上面的配置输出到 `/home/hy/workspace/isaaclab_exo_rl`；若把该最终目录也填进 `Project path`，会再嵌套一层同名目录。新建时目标文件夹可以预先为空，也可以交给生成器创建。

同时选择两种 workflow 会得到两套独立的模板任务，后续可以逐个开发。当前外骨骼任务先沿用 Direct 实现。

### 2.2 理解生成后的结构

```text
isaaclab_exo_rl/
├── .git/                                      # 生成器初始化的 Git 仓库
├── .gitignore
├── .vscode/                                   # 编辑器配置
├── README.md
├── scripts/
│   ├── list_envs.py
│   ├── zero_agent.py
│   ├── random_agent.py
│   ├── skrl/
│   │   ├── train.py
│   │   └── play.py
│   └── rsl_rl/                                # 选择该库时生成
└── source/
    └── isaaclab_exo_rl/                        # 安装入口
        ├── setup.py
        ├── pyproject.toml
        ├── config/extension.toml
        └── isaaclab_exo_rl/                    # 真正的 Python 包
            ├── __init__.py
            └── tasks/
                ├── __init__.py
                ├── direct/isaaclab_exo_rl/
                │   ├── __init__.py             # Gym 任务注册
                │   ├── isaaclab_exo_rl_env.py
                │   ├── isaaclab_exo_rl_env_cfg.py
                │   └── agents/
                └── manager_based/isaaclab_exo_rl/
                    ├── __init__.py
                    ├── isaaclab_exo_rl_env_cfg.py
                    ├── mdp/
                    └── agents/
```

`source/isaaclab_exo_rl` 是包含 `setup.py` 的安装目录；内部同名目录是导入时的包。安装成功后，无需手动把每个任务目录加入 `PYTHONPATH`。

## 3. 安装项目并配置编辑器

### 3.1 在正确的 Conda 环境中安装

```bash
conda activate env_isaaclab
cd /home/hy/workspace/isaaclab_exo_rl
which python
python -m pip install -e source/isaaclab_exo_rl
```

本机 `which python` 应指向：

```text
/home/hy/miniconda3/envs/env_isaaclab/bin/python
```

`-e` 表示 editable 安装：修改当前项目中的 Python 实现通常可直接生效；修改依赖或安装配置后再安装一次。该安装只对所用 Python 环境生效，切换其他 Conda 环境后需要重新确认依赖和安装。

可检查项目包的解析位置：

```bash
python -c 'import importlib.util; print(importlib.util.find_spec("isaaclab_exo_rl"))'
```

依赖尚未安装时，先按当前官方仓库的说明安装 Isaac Lab 及所选 RL 库；本机源码安装入口为 `/home/hy/IsaacLab/isaaclab.sh -i skrl`。已有正常工作的环境可直接复用。

启动任务时继续使用模板的 `zero_agent.py`、`train.py`、`play.py`。这些脚本会先通过 `AppLauncher` 启动 Isaac Sim，再导入依赖仿真运行时的模块。

### 3.2 处理 VS Code 波浪线与跳转

在 VS Code 打开整个 `/home/hy/workspace/isaaclab_exo_rl`，使用 **Python: Select Interpreter** 选择 `env_isaaclab`。本机 `.vscode/settings.json` 中可使用：

```json
{
  "python.defaultInterpreterPath": "/home/hy/miniconda3/envs/env_isaaclab/bin/python",
  "python.analysis.extraPaths": [
    "${workspaceFolder}/source/isaaclab_exo_rl",
    "/home/hy/IsaacLab/source/isaaclab",
    "/home/hy/IsaacLab/source/isaaclab_assets",
    "/home/hy/IsaacLab/source/isaaclab_tasks",
    "/home/hy/IsaacLab/source/isaaclab_rl"
  ]
}
```

`extraPaths` 应指向包的父目录，例如 `/home/hy/IsaacLab/source/isaaclab`。这些路径帮助 Pylance 分析源码；实际运行依靠 Python 环境中的安装信息。

模板还提供 `.vscode/tools/setup_vscode.py`，可在激活环境后运行，或通过 VS Code 的 `setup_python_env` 任务补充 Isaac Sim 扩展路径。该工具可能重写 `extraPaths`，运行后检查自己的官方包路径和解释器设置是否仍完整。机器相关的绝对路径需在其他电脑上重新配置。

## 4. 验证初始模板任务

### 4.1 查看注册的任务

```bash
cd /home/hy/workspace/isaaclab_exo_rl
python scripts/list_envs.py
```

当前生成的两个初始任务 ID 为：

| workflow | Task ID |
| --- | --- |
| Direct | `Template-Isaaclab-Exo-Rl-Direct-v0` |
| Manager-Based | `Template-Isaaclab-Exo-Rl-v0` |

模板基于 Cartpole，适合先用零动作或 PPO 验证安装、仿真和训练链路。生成了 `skrl_amp_cfg.yaml` 仅代表有算法配置文件；实际 AMP 任务还需要实现参考动作采样、AMP 观测等接口。

### 4.2 零动作检查

```bash
python scripts/zero_agent.py \
  --task Template-Isaaclab-Exo-Rl-Direct-v0 \
  --num_envs 4
```

需要无窗口运行时加 `--headless`。验证环境创建、物理步进和重置过程，检查完成后手动停止脚本。

### 4.3 小规模 PPO 训练检查

```bash
python scripts/skrl/train.py \
  --task Template-Isaaclab-Exo-Rl-Direct-v0 \
  --algorithm PPO \
  --num_envs 64 \
  --max_iterations 20 \
  --headless
```

Manager-Based 模板可使用同样入口，替换 `--task` 即可。检查训练能完成更新，并在输出目录生成参数记录和 checkpoint；短训练用于验证流程，策略效果需要另行评估。

## 5. 把原有任务迁入外部项目

原任务位置：

```text
/home/hy/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/knee_effort_humanoid_amp
```

当前迁入位置：

```text
source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/
```

迁移时需要处理的内容：

1. 将任务环境、配置、算法 YAML、motion loader 和所用参考动作文件放到自己的包中。
2. 将自定义 `HUMANOID_28_CFG` 放入 `isaaclab_exo_rl/assets/`，并在其 `__init__.py` 中导出。
3. 统一环境类名和配置类名，修正项目内导入及 Gym 注册入口。
4. 将参考动作路径改为基于配置文件 `__file__` 的路径，检查 USD 资产路径和日志路径。
5. 确认训练脚本导入了 `isaaclab_exo_rl.tasks`，随后执行零动作、旧模型推理和小规模训练验证。

当前关键结构：

```text
source/isaaclab_exo_rl/isaaclab_exo_rl/
├── assets/
│   ├── __init__.py
│   └── humanoid_28.py
└── tasks/
    └── direct/
        └── exo_amp/
            ├── __init__.py
            ├── exo_amp_env.py
            ├── exo_amp_env_cfg.py
            ├── agents/
            │   ├── __init__.py
            │   ├── skrl_amp_cfg.yaml
            │   ├── skrl_ppo_cfg.yaml
            │   └── rsl_rl_ppo_cfg.py
            └── motions/
                ├── __init__.py
                ├── motion_loader.py
                ├── motion_viewer.py
                ├── humanoid_walk.npz
                ├── humanoid_run.npz
                └── humanoid_dance.npz
```

当前任务注册的核心关系为：

```python
gym.register(
    id="Exo-AMP-Direct-v0",
    entry_point=f"{__name__}.exo_amp_env:ExoAmpEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.exo_amp_env_cfg:ExoAmpWalkEnvCfg",
        "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_amp_cfg.yaml",
        # 当前文件另保留了 PPO 等配置入口
    },
)
```

这里 `ExoAmpWalkEnvCfg` 继承 `ExoAmpEnvCfg`，为 `motion_file` 提供 `humanoid_walk.npz`。基类中的 `motion_file = MISSING` 必须由具体任务补齐。

本次迁移遇到的两个实际问题可作为后续检查项：

| 报错或现象 | 原因和处理 |
| --- | --- |
| `ModuleNotFoundError: No module named 'assets'` | `from assets import ...` 会寻找顶层 `assets` 包。当前使用 `from isaaclab_exo_rl.assets import HUMANOID_28_CFG` |
| 配置检查提示 `motion_file` 缺失 | 注册到了尚未填完整的基类；当前入口改为 `ExoAmpWalkEnvCfg` |
| `list_envs.py` 不显示 `Exo-AMP-Direct-v0` | 当前脚本只展示包含 `Template-` 的 ID。若要展示 Exo，需要扩展筛选条件；该筛选只影响列表展示 |

## 6. 当前 Exo AMP 在基础框架上的设计

### 6.1 目标与各层职责

当前任务将人体运动风格学习与双膝辅助控制放在同一个训练过程中：策略同时输出人体位置目标和双膝辅助力矩，AMP 提供参考步态的风格奖励，自定义任务奖励鼓励降低估计的人体关节功率。

| 层次或文件 | 已实现的内容 |
| --- | --- |
| Isaac Lab / Isaac Sim | 并行环境、资产读写、物理仿真、基类 step/reset 生命周期 |
| [exo_amp_env.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/exo_amp_env.py) | 动作分流、状态观测、功率奖励、终止、参考动作重置和自定义记录 |
| [exo_amp_env_cfg.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/exo_amp_env_cfg.py) | 仿真与控制频率、并行数、空间维度、机器人和 motion 配置 |
| [humanoid_28.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/assets/humanoid_28.py) | 项目自有的人体资产配置及本地 USD 路径 |
| [motion_loader.py](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/motions/motion_loader.py) | 读取参考动作、按名称对齐关节与刚体、采样和插值 |
| [skrl_amp_cfg.yaml](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/agents/skrl_amp_cfg.yaml) + SKRL | 网络与超参数配置；AMP 判别器训练、风格奖励和 PPO 更新 |
| [scripts/skrl/train.py](../scripts/skrl/train.py) | 启动仿真、加载注册配置、包装环境、创建 Runner，以及可选的阶段权重调度 |

当前迁移保留原任务的主要控制和奖励逻辑，新增了外部包组织、清晰的任务注册和项目内路径。基础 AMP 的优化过程继续由 SKRL 提供。

```mermaid
flowchart LR
    O[81维人体状态] --> P[联合策略 Actor]
    P --> H[28维人体位置动作]
    P --> E[2维双膝辅助动作]
    H --> S[Isaac Sim物理仿真]
    E --> S
    S --> O
    S --> R[人体功率任务奖励]
    S --> A[两帧AMP状态 162维]
    M[参考动作 MotionLoader] --> D[AMP判别器]
    A --> D
    D --> W[风格奖励]
    R --> U[SKRL AMP训练与PPO更新]
    W --> U
    U --> P
```

### 6.2 一套策略联合控制人体和双膝辅助力矩

动作张量形状为 `[num_envs, 30]`：

```text
action[:, :28]  → 按机器人关节顺序生成全身位置目标
action[:, 28:]  → right_knee、left_knee 的额外前馈力矩
```

当前映射为：

```python
q_target = 0.5 * (q_upper + q_lower) + (q_upper - q_lower) * a_human
tau_exo = 100.0 * a_exo
```

`_pre_physics_step()` 保存并拆分动作，`_apply_action()` 分别调用 `set_joint_position_target()` 和指定膝关节的 `set_joint_effort_target()`。人体和辅助控制作用于同一人体模型的膝关节；当前属于单智能体联合策略。

人体动作的缩放采用完整关节范围 `q_upper - q_lower`。`100` 是辅助力矩动作的缩放系数，当前策略配置关闭动作裁剪，不能直接把它理解为严格的 ±100 N·m 输出边界。

环境还调整了驱动参数：写入仿真的 stiffness/damping 乘以 `0.5`，执行器对象中的 stiffness/damping 再分别按代码路径乘以 `0.05` 和 `0.04`。这些设置用于当前实验，实际驱动力取决于隐式执行器和仿真配置。

### 6.3 状态、参考动作和 AMP 接口

Actor 和 Critic 当前使用同一组 81 维观测：

| 分量 | 维度 |
| --- | ---: |
| 28 个关节位置 | 28 |
| 28 个关节速度 | 28 |
| torso 高度 | 1 |
| torso 姿态的 tangent/normal 表示 | 6 |
| torso 世界系线速度 | 3 |
| torso 世界系角速度 | 3 |
| 双手、双脚相对 torso 的位置 | 12 |
| 合计 | 81 |

关键刚体位置通过减去 torso 位置得到相对位置，保留世界坐标轴方向。观测中没有逐帧目标姿态或参考动作相位；当前运动模仿主要依靠 AMP 对状态序列风格的约束。

`_get_observations()` 同时维护 `[num_envs, 2, 81]` 的历史，将当前帧和上一帧展平成 `[num_envs, 162]`，通过 `extras["amp_obs"]` 提供给 AMP。`collect_reference_motions()` 对参考动作使用同一套 `compute_obs()`，提供匹配格式的专家样本。参考两帧的间隔使用 motion loader 的 `dt`。

### 6.4 以人体机械功率代理量设计任务奖励

奖励计算先从膝关节 `applied_torque` 中扣除指令辅助力矩，作为人体承担力矩的估计，再计算绝对关节功率：

```text
人体膝关节力矩估计 = applied_torque - commanded_exo_torque
P_upper = Σ |τ_j · qdot_j|                         上身14个关节
P_lower = Σ w_j · |τ_j · qdot_j|                   下身14个关节
P = 0.3 × P_upper + 0.7 × P_lower
r_task = 1 / (1 + P / 1000)
```

当前下身权重按 `HUMAN_LOWER_JOINTS` 的顺序为：

```text
[0.8, 1.2, 0.7, 0.8, 1.2, 0.7, 1.6, 1.6, 0.8, 1.2, 0.7, 0.8, 1.2, 0.7]
```

双膝对应 `1.6`，使这些关节的功率对奖励有更大影响。功率越低，任务奖励越接近 1。这是根据仿真力矩和速度构造的机械功率代理目标，人体力矩分解采用指令扣除法；其物理解释和真实代谢节省效果需要进一步验证。

默认配置将两类奖励合并：

```text
r_total = 0.5 × r_task + 0.5 × r_style
```

其中 `r_style` 由 SKRL 的 AMP 判别器计算。项目还在 `train.py` 中加入可选 `--stage`：分 20 个阶段调整权重，阶段索引 `k = 0,...,19` 时，`w_style = 0.95^k`、`w_task = 1 - w_style`。启用后会动态覆盖 YAML 的固定权重，并记录阶段和权重。

### 6.5 重置、终止与实验记录

默认 `reset_strategy="random"`：从参考步行动作随机采样时刻，写入 root 位姿、速度、关节位置和速度，同时初始化 AMP 历史。root 位置叠加各并行环境的原点，并上抬 `0.15 m` 以减少初始地面穿透。

每回合配置为 10 秒；torso 高度低于 `0.5 m` 提前终止，达到回合长度后超时重置。

当前记录功能包括：

| 输出位置 | 内容 |
| --- | --- |
| `logs/skrl/exo_amp/walk/<experiment>/` | SKRL 训练数据、`params/` 配置快照和 `checkpoints/` |
| `runs/exo_amp/exo_amp/<timestamp>/` | 自定义任务奖励、回合累计奖励和 AMP 观测统计 |
| `datas/tasks/direct/exo_amp/torque-effort_logs/` | 条件启用的 CSV：第一个环境的关节力矩、下身位置/速度及动作 |

CSV 文件创建条件为 `num_envs == 1` 或 `render_mode is not None`；辅助动作列记录的是策略动作，需要按缩放系数换算为指令力矩。自定义 TensorBoard 的奖励来自环境任务奖励，评估总奖励时还要结合 SKRL 的风格奖励记录。

代码中的 `max_episodes = 800` 是自定义回合奖励数组的容量；训练时长由算法配置和命令行参数决定。该数组按回合索引写入，单环境回合数超过容量时需要扩展记录方式。

## 7. 当前参数和常用运行命令

### 7.1 基础参数快照

| 参数 | 当前值 |
| --- | --- |
| Task ID | `Exo-AMP-Direct-v0` |
| 环境类 / 具体配置类 | `ExoAmpEnv` / `ExoAmpWalkEnvCfg` |
| 仿真步长 / 控制间隔 | `dt=1/60 s`，`decimation=2`，控制周期 `1/30 s` |
| 默认并行环境数 | 4096，可用 `--num_envs` 覆盖 |
| Policy / Critic / AMP 输入维度 | 81 / 81 / 162 |
| 动作维度 | 30，即 28+2 |
| Policy、Value、Discriminator 隐藏层 | `[1024, 512]`，ReLU |
| rollout 长度 | 16 |
| 每轮 learning epochs / mini-batches | 6 / 2 |
| 学习率 / gamma / GAE lambda | `5e-5` / `0.99` / `0.95` |
| seed | 42 |
| trainer.timesteps | 200000 |

当前 `train.py` 将 `--max_iterations K` 换算为 `trainer.timesteps = K × rollouts`。因此默认配置对应约 `200000 / 16 = 12500` 次 rollout 更新，每次更新采样 `16 × num_envs` 条 transition。并行环境数不额外乘入这里的 `trainer.timesteps`。

### 7.2 Exo 零动作与短训练

先激活环境并进入项目根目录：

```bash
conda activate env_isaaclab
cd /home/hy/workspace/isaaclab_exo_rl
```

零动作检查：

```bash
python scripts/zero_agent.py --task Exo-AMP-Direct-v0 --num_envs 4
```

小规模 AMP 训练：

```bash
python scripts/skrl/train.py \
  --task Exo-AMP-Direct-v0 \
  --algorithm AMP \
  --num_envs 64 \
  --max_iterations 20 \
  --headless
```

这里为 320 次并行控制步，共采样 `320 × 64 = 20480` 条 transition。需要阶段权重调度时加 `--stage`。

正式训练可使用配置中的默认训练时长；并行数根据显存和实际吞吐选择：

```bash
python scripts/skrl/train.py \
  --task Exo-AMP-Direct-v0 \
  --algorithm AMP \
  --num_envs 4096 \
  --headless
```

当前注册还保留 PPO 等配置入口；上述 AMP 基线要显式传入 `--algorithm AMP`，使训练脚本读取 `skrl_amp_cfg_entry_point`。

### 7.3 加载迁入的旧模型

```bash
python scripts/skrl/play.py \
  --task Exo-AMP-Direct-v0 \
  --algorithm AMP \
  --num_envs 4 \
  --checkpoint logs/skrl/exo_amp/walk/2025-11-18_22-26-15_amp_torch/checkpoints/best_agent.pt
```

使用其他模型时替换 checkpoint 路径。加 `--headless` 可进行无窗口推理；直观看步态时使用带窗口运行。普通 play/zero 脚本持续运行，检查完成后手动停止。

本次迁移已完成旧模型的无窗口运行验证：4 个环境运行 900 次控制步，共 3600 条 transition；Policy 观测 `[4,81]`、动作 `[4,30]`、AMP 观测 `[4,162]`、参考样本 `[128,162]` 均符合接口，数据均为有限值。期间无跌倒，每个环境经历 3 次超时重置。该结果验证了模型加载与环境运行链路，步态质量和辅助收益可继续结合可视化与对照实验评估。

## 8. Git：从模板仓库到自己的远程仓库

### 8.1 检查生成器创建的本地仓库

本机生成器会依次执行 `git init`、暂存模板和尝试创建 `Initial commit`。当前项目已有 `.git` 和初始提交，可直接继续管理自己的迁移内容。

```bash
cd /home/hy/workspace/isaaclab_exo_rl
git status
git log --oneline -3
```

若 Git 尚未配置身份，可在项目中设置：

```bash
git config user.name "YOUR_NAME"
git config user.email "YOUR_EMAIL"
```

若生成器因身份配置失败而未创建提交，完成设置后正常暂存、提交即可。手工创建且没有 `.git` 的项目才需要先运行 `git init`。

### 8.2 确认哪些文件进入仓库

应跟踪任务实现、算法配置、资产配置、脚本、必要的参考动作及文档。训练日志、缓存、机器本地设置和大型生成文件按用途忽略。

当前模板 `.gitignore` 已忽略常见缓存、`logs/`、`runs/`、`outputs/`、视频，以及所有 `.usd/.usda/.usdc/.usdz` 文件。针对本项目新增输出，可按需要补充：

```gitignore
# Exo 实验输出
/datas/tasks/direct/exo_amp/torque-effort_logs/

# 模型权重：需要版本化发布时另行使用 Git LFS 或显式管理
*.pt
*.pth
```

`.gitignore` 对已经被跟踪的文件不自动取消跟踪。准备提交时检查暂存内容，保留迁移代码原有的版权和许可证说明。

当前资产配置中仍使用本机绝对路径：

```text
/home/hy/isaacsim_assets/Assets/Isaac/4.5/Isaac/IsaacLab/Robots/Classic/Humanoid28/humanoid_28.usd
```

上传 Python 配置不会上传该 USD。其他电脑需要自行准备对应资产并配置路径；参考动作、checkpoint 也应明确提供来源或下载方式。仓库可保留 `.npz` 参考动作，但大体积数据适合用 Git LFS 或外部存储。

### 8.3 提交模板或迁移基线

下面的命令用于首次整理提交；提交前核对实际差异：

```bash
git status --short
git diff
git add README.md .gitignore source scripts my_docs
git diff --cached --stat
git diff --cached
git commit -m "Add external Exo AMP task and setup guide"
```

本文整理时，当前尚未跟踪的业务目录为 `assets/` 和 `tasks/direct/exo_amp/`；它们需随迁移基线一起提交。具体状态以后续 `git status` 为准。本机 `.vscode/settings.json` 含绝对路径，跨机器共享时可采用通用模板或本地配置方式。

### 8.4 关联远程并推送

先在 GitHub/GitLab 创建自己的空仓库，远端初始化时可不自动添加 README 或许可证文件，便于与已有本地历史衔接。将下例 `YOUR_ACCOUNT` 换成自己的账号，并确认 SSH 已配置：

```bash
git branch -M main
git remote -v
git remote add origin git@github.com:YOUR_ACCOUNT/isaaclab_exo_rl.git
git push -u origin main
```

若已有 `origin`，先检查它是否指向目标仓库；需要更换时使用 `git remote set-url origin ...`。这些操作用于自己的外部项目仓库，官方 Isaac Lab 仓库继续作为依赖保留。

### 8.5 后续开发与复现

后续修改可按功能创建分支，再检查、提交和推送：

```bash
git switch -c feat/exo-reward-update
# 修改、检查并验证任务后，选择实际修改的文件暂存
git add source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp
git diff --cached
git commit -m "Update Exo AMP reward"
git push -u origin feat/exo-reward-update
```

在新电脑上复现时：安装匹配的 Isaac Sim/Isaac Lab 环境 → 克隆自己的仓库 → 激活环境 → 执行 `python -m pip install -e source/isaaclab_exo_rl` → 准备资产和参考动作 → 零动作检查 → 模型推理或短训练。

为复现实验，README 或依赖文档中同时记录 Isaac Lab commit、Isaac Sim/Python/PyTorch/SKRL 版本、资产来源及运行命令。当前训练脚本还会在每次实验的 `params/` 下保存环境和算法配置，可与对应 checkpoint 一起归档。

## 9. 相关入口

- [项目 README](../README.md)
- [任务注册](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/__init__.py)
- [环境实现](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/exo_amp_env.py)
- [环境配置](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/exo_amp_env_cfg.py)
- [AMP 算法配置](../source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/exo_amp/agents/skrl_amp_cfg.yaml)
- [训练入口](../scripts/skrl/train.py) / [推理入口](../scripts/skrl/play.py)
- 本机官方模板说明：`/home/hy/IsaacLab/docs/source/overview/own-project/template.rst`
- 本机生成器路径逻辑：`/home/hy/IsaacLab/tools/template/generator.py`
