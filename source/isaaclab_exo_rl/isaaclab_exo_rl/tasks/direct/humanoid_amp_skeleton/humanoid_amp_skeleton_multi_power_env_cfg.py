# Copyright (c) 2026
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from .humanoid_amp_skeleton_multi_env_cfg import HumanoidAmpSkeletonMultiWalkEnvCfg


@configclass
class HumanoidAmpSkeletonMultiPowerEnvCfg(HumanoidAmpSkeletonMultiWalkEnvCfg):
    """The multi-motion tracking task with an always-active human power reward."""

    power_reward_weight = 1.0
    power_reward_scale = 1000.0
    action_rate_threshold = 0.2  # Allowed per-step change of each tanh-bounded action.
    action_rate_weight = 0.1  # Penalize only changes beyond the threshold; 0 disables it.
    # All 17 DOFs contribute; sagittal Y axes receive the larger weights.
    power_joint_weights = {
        "hip_x": 0.8, "hip_y": 1.2, "hip_z": 0.7,
        "knee_y": 1.6,
        "ankle_x": 0.8, "ankle_y": 1.2, "ankle_z": 0.7,
        "back_x": 0.3, "back_y": 0.6, "back_z": 0.3,
    }
