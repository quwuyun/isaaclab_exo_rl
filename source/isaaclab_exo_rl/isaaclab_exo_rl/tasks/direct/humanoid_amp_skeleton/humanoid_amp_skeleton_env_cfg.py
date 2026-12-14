# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
from dataclasses import MISSING
from pathlib import Path

from isaaclab_exo_rl.assets import HUMANOID_SKELETON_17_CFG  # 本项目模型

from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass

PROJECT_ROOT = Path(__file__).resolve().parents[6]
MOTIONS_DIR = os.path.join(PROJECT_ROOT, "datas", "lafan1")


@configclass
class HumanoidAmpSkeletonEnvCfg(DirectRLEnvCfg):
    """Humanoid AMP environment config (base class)."""

    # env
    episode_length_s = 10.0
    decimation = 4  # 4 physics steps per 120 Hz policy action

    # spaces
    observation_space = 53  # 17 q + 17 dq + 13 torso features + 6 foot positions
    action_space = 17
    state_space = 0
    num_amp_observations = 2  # current frame and one previous control frame
    amp_observation_space = 53

    early_termination = True
    termination_height = 0.5
    show_heading_marker = True  # Render-only red pelvis heading arrow; no headless work.

    # Task reward
    action_rate_weight = 0.5
    power_reward_scale = 1000.0

    motion_file: str = MISSING
    # The six-field GMR NPZ omits joint names and body rotations; read them from its MJCF.
    motion_mjcf_file = "/home/hy/workspace/humanoid-exo_model/mjcf/walk_skeleton_body_usd_collision.xml"
    reference_body = "pelvis"  # Observation and termination reference; the articulation root is pelvis.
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
    robot: ArticulationCfg = HUMANOID_SKELETON_17_CFG.replace(prim_path="/World/envs/env_.*/Robot")


@configclass
class HumanoidAmpSkeletonWalkEnvCfg(HumanoidAmpSkeletonEnvCfg):
    # motion_file = os.path.join(MOTIONS_DIR, "walk2_subject4_120hz.npz")
    # motion_file = os.path.join(MOTIONS_DIR, "walk3_subject4_120hz.npz")

    # motion_file = os.path.join(MOTIONS_DIR, "forward_walk2_subject4_120hz.npz")
    # motion_file = os.path.join(MOTIONS_DIR, "backward_walk3_subject4_120hz.npz")
    # motion_file = os.path.join(MOTIONS_DIR, "turn_left_walk1_subject1_120hz.npz")
    # motion_file = os.path.join(MOTIONS_DIR, "turn_right_walk1_subject1_120hz.npz")
    motion_file = os.path.join(MOTIONS_DIR, "walk_neutral_standing.npz")
