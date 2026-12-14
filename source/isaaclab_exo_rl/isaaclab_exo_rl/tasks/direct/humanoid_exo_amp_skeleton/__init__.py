# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Equivalent knee assistance and explicit exoskeleton AMP ablations."""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="Humanoid-Exo-AMP-Skeleton-Direct",
    entry_point=f"{__name__}.humanoid_exo_torque_env:HumanoidExoTorqueEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.humanoid_exo_torque_env_cfg:HumanoidExoTorqueWalkCfg",
        "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_exo_torque_amp_cfg.yaml",
    },
)

gym.register(
    id="Humanoid-Exo-Explicit-AMP-Skeleton-Direct",
    entry_point=f"{__name__}.humanoid_exo_torque_env:HumanoidExoTorqueEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.humanoid_exo_torque_env_cfg:HumanoidExoExplicitTorqueWalkCfg",
        "skrl_amp_cfg_entry_point": f"{agents.__name__}:skrl_exo_explicit_torque_amp_cfg.yaml",
    },
)
