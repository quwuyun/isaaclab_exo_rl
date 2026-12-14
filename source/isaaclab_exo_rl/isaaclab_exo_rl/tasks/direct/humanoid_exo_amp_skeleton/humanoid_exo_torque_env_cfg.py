# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os

from isaaclab.utils import configclass

from isaaclab_exo_rl.assets import HUMANOID_SKELETON_17_CFG, HUMANOID_SKELETON_EXO_19_CFG

from ..humanoid_amp_skeleton.humanoid_amp_skeleton_env_cfg import (
    MOTIONS_DIR,
    HumanoidAmpSkeletonEnvCfg,
)


@configclass
class HumanoidExoTorqueBaseCfg(HumanoidAmpSkeletonEnvCfg):
    """Shared 53-feature human observation and 19-output assistance action space."""

    observation_space = 53
    action_space = 19
    amp_observation_space = 53
    action_rate_weight = 0.0
    power_reward_weight = 1.0
    power_reward_scale = 1000.0
    power_joint_weights = {
        "hip_x": 0.8, "hip_y": 1.2, "hip_z": 0.7,
        "knee_y": 1.6,
        "ankle_x": 0.8, "ankle_y": 1.2, "ankle_z": 0.7,
        "back_x": 0.3, "back_y": 0.6, "back_z": 0.3,
    }
    assistance_torque_scale = 10.0
    explicit_exoskeleton = False
    human_checkpoint = (
        "logs/skrl/humanoid_amp_skeleton/humanoid_amp_skeleton_walk/"
        "2026-11-14_21-46-30_amp_torch/checkpoints/agent_200000.pt"
    )
    motion_mjcf_file = "/home/hy/workspace/humanoid-exo_model/mjcf/walk_skeleton_body_usd_collision.xml"


@configclass
class HumanoidExoTorqueWalkCfg(HumanoidExoTorqueBaseCfg):
    robot = HUMANOID_SKELETON_17_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    motion_file = os.path.join(MOTIONS_DIR, "walk2_subject4_120hz.npz")


@configclass
class HumanoidExoExplicitTorqueWalkCfg(HumanoidExoTorqueBaseCfg):
    robot = HUMANOID_SKELETON_EXO_19_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    explicit_exoskeleton = True
    motion_file = os.path.join(MOTIONS_DIR, "walk2_subject4_120hz.npz")
