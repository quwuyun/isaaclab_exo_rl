# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
from dataclasses import MISSING

from isaaclab_exo_rl.assets import HUMANOID_28_CFG  # 本项目模型

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass

MOTIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "motions")


@configclass
class HumanoidAmpEnvCfg(DirectRLEnvCfg):
    """Humanoid AMP environment config (base class)."""

    # env
    episode_length_s = 10.0
    decimation = 4  # 4 physics steps per 120 Hz policy action

    # spaces
    observation_space = 81
    action_space = 28
    state_space = 0
    num_amp_observations = 2  # 约16.9ms
    amp_observation_space = 47 # 47=81-28-6 固定上肢、去手相对位置

    early_termination = True
    termination_height = 0.5

    # Task reward
    action_rate_weight = 0.5
    power_reward_scale = 1000.0

    motion_file: str = MISSING
    # Options for MimicKit Humanoid28 PKL input. NPZ continues to use its stored arrays.
    motion_reference_npz: str | None = None  # None: bundled official humanoid_walk.npz
    motion_fixed_neck: bool = False  # Explicitly set all neck channels to zero for incomplete PKLs.
    motion_fps: float | None = None  # None: source fps; otherwise integer-divisor downsampling.
    reference_body = "torso"
    reset_strategy = "random"  # default, random, random-start
    """Strategy to be followed when resetting each environment (humanoid's pose and joint states).

    * default: pose and joint states are set to the initial state of the asset.
    * random: pose and joint states are set by sampling motions at random, uniform times.
    * random-start: pose and joint states are set by sampling motion at the start (time zero).
    """

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 480,  # 480 Hz physics / decimation 4 = 120 Hz control
        render_interval=decimation,
        physx=PhysxCfg(
            gpu_found_lost_pairs_capacity=2**23,
            gpu_total_aggregate_pairs_capacity=2**23,
        ),
    )

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=10.0, replicate_physics=True)

    # robot
    robot: ArticulationCfg = HUMANOID_28_CFG.replace(prim_path="/World/envs/env_.*/Robot").replace(
        actuators={
            "body": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                stiffness=None,
                damping=None,
                velocity_limit_sim={
                    ".*": 100.0,
                },
            ),
        },
    )


@configclass
class HumanoidAmpWalkEnvCfg(HumanoidAmpEnvCfg):
    # motion_file = os.path.join(MOTIONS_DIR, "humanoid_walk.npz")  # 官方npz 
    # motion_file = os.path.join(MOTIONS_DIR, "humanoid_walk_120hz_fixed.npz")  # 脚本pkl转换npz
    
    # 采用pkl作为motion参考，原pkl为mimickit与源数据，缺少neck关节
    motion_file = os.path.join(MOTIONS_DIR, "humanoid_walk_120hz.pkl")
    motion_fixed_neck = True

