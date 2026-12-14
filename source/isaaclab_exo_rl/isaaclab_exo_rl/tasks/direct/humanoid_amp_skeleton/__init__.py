# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
AMP Humanoid locomotion environment.
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Humanoid-AMP-Skeleton-Walk-Direct",
    entry_point=f"{__name__}.humanoid_amp_skeleton_env:HumanoidAmpSkeletonEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.humanoid_amp_skeleton_env_cfg:HumanoidAmpSkeletonWalkEnvCfg",
        "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_walk_amp_cfg.yaml",
    },
)

gym.register(
    id="Humanoid-AMP-Skeleton-Multi-Walk-Direct",
    entry_point=f"{__name__}.humanoid_amp_skeleton_multi_env:HumanoidAmpSkeletonMultiEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.humanoid_amp_skeleton_multi_env_cfg:HumanoidAmpSkeletonMultiWalkEnvCfg",
        "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_multi_walk_amp_cfg.yaml",
    },
)

gym.register(
    id="Humanoid-AMP-Skeleton-Multi-Power-Walk-Direct",
    entry_point=f"{__name__}.humanoid_amp_skeleton_multi_power_env:HumanoidAmpSkeletonMultiPowerEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.humanoid_amp_skeleton_multi_power_env_cfg:HumanoidAmpSkeletonMultiPowerEnvCfg",
        "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_multi_power_walk_amp_cfg.yaml",
    },
)
