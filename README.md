# IsaacLab Exoskeleton RL

基于 Isaac Lab、PyTorch 和 skrl 的人体行走模仿与膝关节外骨骼助力研究项目。主要包含 AMP 骨骼行走、目标跟踪与人体功率优化、单 motion 显式/等效力矩助力对比，以及冻结人体基座策略后的 MAPPO+AMP 残差与助力训练，支持不同观测和域随机化（DR）任务。

## 安装

先按 [Isaac Lab 官方文档](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) 安装相互匹配的 Isaac Sim、Isaac Lab 和 PyTorch。在该 Python 环境中进入本项目根目录，执行：

```bash
python -m pip install -e source/isaaclab_exo_rl
python -m pip install "skrl==1.4.3" matplotlib "viser>=1.0.30,<2"
```

当前开发环境中的版本为 Isaac Lab `0.47.1`、skrl `1.4.3`、PyTorch `2.7.0+cu128`；训练入口要求 skrl 至少为 `1.4.3`。其他 Isaac Lab/Isaac Sim 组合需自行验证。以下命令均从项目根目录运行；显存不足时减小 `--num_envs`。

## 资源准备

模型、motion 和预训练 checkpoint 独立于源码管理，目前本 README 暂无统一下载地址。运行前按任务准备：

| 资源 | 位置或配置 |
| --- | --- |
| 人体 USD | `source/isaaclab_exo_rl/assets/walk_skeleton_body_usd_collision/` |
| 显式外骨骼 USD | `source/isaaclab_exo_rl/assets/walk_exo_skeleton_body_usd_collision/` |
| 28 自由度人体 USD（对应任务使用） | `source/isaaclab_exo_rl/assets/Humanoid28/` |
| 单 motion 数据 | `datas/lafan1/`，助力对比使用 `walk2_subject4_120hz.npz` |
| 多 motion 数据 | `datas/amc/`，具体文件及权重见对应环境配置 |
| 骨骼 MJCF/XML | `motion_mjcf_file`，用于 motion 的关节与刚体信息重建 |
| 人体基座与助力 checkpoint | 自行存放，通过配置或命令行指定路径 |

USD 应保留整个资源目录及引用文件。部分配置中的 MJCF 和默认 checkpoint 路径来自开发机器，首次运行需改为本机路径；训练命令可追加 `env.motion_mjcf_file=/path/to/walk_skeleton_body_usd_collision.xml` 覆盖 MJCF 路径。模型、数据和权重遵循各自的来源与许可，详见 [第三方说明](THIRD_PARTY_NOTICES.md)。

## 任务与训练入口

| 任务 ID | 用途 | 训练脚本 |
| --- | --- | --- |
| `Humanoid-AMP-Walk-Direct-v0` | 28 自由度人体 AMP | `train_viser.py` |
| `Humanoid-AMP-Skeleton-Walk-Direct` | 单 motion 骨骼 AMP | `train_viser.py` |
| `Humanoid-AMP-Skeleton-Multi-Walk-Direct` | 多 motion、目标跟踪 | `train_viser.py` |
| `Humanoid-AMP-Skeleton-Multi-Power-Walk-Direct` | 目标跟踪与人体功率优化 | `train_viser.py` |
| `Humanoid-Exo-AMP-Skeleton-Direct` | 单 motion 等效力矩助力 | `train_viser.py` |
| `Humanoid-Exo-Explicit-AMP-Skeleton-Direct` | 单 motion 显式外骨骼助力 | `train_viser.py` |
| `Exo-Skeleton-MAPPO-Direct` | 人体残差与外骨骼双 actor | `train_exo_viser.py` |
| `Exo-Skeleton-MAPPO-Diffstate-Direct` | 双 actor 使用不同观测 | `train_exo_viser.py` |
| `Exo-Skeleton-MAPPO-Diffstate-DR-Direct` | 不同观测与域随机化 | `train_exo_viser.py` |

**1. 训练或准备人体基座。** 单 motion 前进行走示例显式指定参考样本；当前该任务默认 motion 为站立样本：

```bash
python scripts/skrl/train_viser.py \
  --task Humanoid-AMP-Skeleton-Walk-Direct \
  --algorithm AMP --headless --num_envs 4096 \
  env.motion_file=datas/lafan1/walk2_subject4_120hz.npz
```

MAPPO 使用 multi-power 人体基座，对应训练命令为：

```bash
python scripts/skrl/train_viser.py \
  --task Humanoid-AMP-Skeleton-Multi-Power-Walk-Direct \
  --algorithm AMP --headless --num_envs 4096
```

**2. 训练助力策略。** 单 motion 助力从 17 维人体基座扩展为 19 维输出并继续训练，示例为等效力矩任务：

```bash
python scripts/skrl/train_viser.py \
  --task Humanoid-Exo-AMP-Skeleton-Direct \
  --algorithm AMP --headless --num_envs 4096 \
  env.human_checkpoint=/path/to/single_motion_human.pt
```

显式对比将任务 ID 替换为 `Humanoid-Exo-Explicit-AMP-Skeleton-Direct`，使用同一个人体基座。两者固定奖励权重对比时不添加 `--stage`。

MAPPO 则冻结 multi-power 人体基座，训练人体残差 actor 与外骨骼 actor。DR 示例：

```bash
python scripts/skrl/train_exo_viser.py \
  --task Exo-Skeleton-MAPPO-Diffstate-DR-Direct \
  --human_checkpoint /path/to/multi_power_human.pt \
  --headless --num_envs 4096
```

续训时在对应训练命令上添加 `--checkpoint /path/to/agent.pt`。单 actor 助力续训应使用已经扩展为 19 维输出的 checkpoint；MAPPO checkpoint 不包含冻结人体基座，续训还需指定原来的 `--human_checkpoint`，并保持对应配置一致。

## 查看训练与回放

训练输出保存到 `logs/skrl/`，其中包含 checkpoint 和 `params/` 配置。查看训练曲线：

```bash
tensorboard --logdir logs/skrl
```

两个训练脚本均可追加 `--record_motion --record_motion_env_id 0 --record_motion_frames 2400`，在 checkpoint 保存后录制所选环境的后续训练片段。`2400` 表示控制步数，位姿最多按 30 Hz 保存到该次运行的 `replay/`。训练脚本不会自动启动网页。

另开终端运行回放服务，在浏览器访问 `http://127.0.0.1:8080`：

```bash
python scripts/viser_replay.py --logdir logs/skrl --port 8080
```

这些 NPZ 是训练轨迹；评估固定 checkpoint 需重新推理。单 actor AMP 策略可用 Isaac Sim 窗口播放：

```bash
python scripts/skrl/play.py \
  --task Humanoid-Exo-AMP-Skeleton-Direct --algorithm AMP \
  --checkpoint /path/to/assistance_agent.pt --num_envs 4
```

单 motion 显式/等效力矩模型的独立测试、膝关节力矩及人体/外骨骼功率分析，见 [助力任务说明](source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_exo_amp_skeleton/README.md#助力分析)。默认分析结果在 `logs/skrl/humanoid_exo_amp_skeleton/analysis_data/implicit/` 和 `explicit/`。

## 代码与文档

- `source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/`：环境、奖励、任务配置和算法。
- `source/isaaclab_exo_rl/isaaclab_exo_rl/assets/`：人体及外骨骼模型配置；USD 资源位于上表的独立目录。
- `scripts/skrl/`、`scripts/viser_replay.py`：训练、播放、评估与网页回放入口。
- [my_docs/](my_docs/)：任务框架、数据转换及实验记录。

## 许可证

本项目代码采用 [BSD-3-Clause](LICENSE)，保留 Isaac Lab 上游版权声明。第三方代码、依赖、模型、motion 和 checkpoint 按各自许可使用，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
