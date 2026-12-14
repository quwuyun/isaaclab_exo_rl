# Copyright (c) 2026
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from .exo_skeleton_mappo_diffstate_env_cfg import ExoSkeletonMappoDiffstateEnvCfg


@configclass
class ExoSkeletonMappoDiffstateDREnvCfg(ExoSkeletonMappoDiffstateEnvCfg):
    """Diffstate fine-tuning with actuator, contact, and observation randomization."""

    # 整体助力损耗
    exo_assistance_gain_range = (0.8, 1.0)
    # 每个控制步的外骨骼力矩噪声标准差，单位 Nm
    exo_torque_noise_std = 0.05
    # 控制延迟控制步数
    exo_delay_steps = (0, 2) # 1/120*2=16.7ms
    # 接触材质参数；弹性以 restitution（回弹系数）表示
    ground_static_friction_range = (0.8, 1.2)
    ground_dynamic_friction_range = (0.8, 1.2)
    ground_elasticity_range = (0.0, 0.2)
    # 外骨骼五类观测的加性高斯噪声标准差
    exo_joint_pos_noise_std = 0.02  # 14 维关节角度，rad
    exo_joint_vel_noise_std = 0.10  # 14 维关节角速度，rad/s
    exo_foot_pos_noise_std = 0.01  # 足部相对位置，m
    exo_pelvis_orientation_noise_std = 0.01  # 骨盆方向向量分量，无量纲
    exo_pelvis_ang_vel_noise_std = 0.02  # 骨盆角速度，rad/s

