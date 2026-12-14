# Copyright (c) 2026
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents


gym.register(
    id="Exo-Skeleton-MAPPO-Direct",
    entry_point=f"{__name__}.exo_skeleton_mappo_env:ExoSkeletonMappoEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.exo_skeleton_mappo_env_cfg:ExoSkeletonMappoEnvCfg",
        "skrl_mappo_amp_cfg_entry_point": f"{agents.__name__}:skrl_mappo_amp_cfg.yaml",
    },
)

gym.register(
    id="Exo-Skeleton-MAPPO-Diffstate-Direct",
    entry_point=f"{__name__}.exo_skeleton_mappo_diffstate_env:ExoSkeletonMappoDiffstateEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.exo_skeleton_mappo_diffstate_env_cfg:ExoSkeletonMappoDiffstateEnvCfg",
        "skrl_mappo_amp_cfg_entry_point": f"{agents.__name__}:skrl_mappo_amp_diffstate_cfg.yaml",
    },
)

# 域随机化任务
gym.register(
    id="Exo-Skeleton-MAPPO-Diffstate-DR-Direct",
    entry_point=f"{__name__}.exo_skeleton_mappo_diffstate_dr_env:ExoSkeletonMappoDiffstateDREnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.exo_skeleton_mappo_diffstate_dr_env_cfg:ExoSkeletonMappoDiffstateDREnvCfg",
        "skrl_mappo_amp_cfg_entry_point": f"{agents.__name__}:skrl_mappo_amp_diffstate_dr_cfg.yaml",
    },
)
