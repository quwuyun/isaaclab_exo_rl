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
MOTIONS_DIR = os.path.join(PROJECT_ROOT, "datas", "amc")


@configclass
class HumanoidAmpSkeletonMultiEnvCfg(DirectRLEnvCfg):
    """Humanoid AMP environment config (base class)."""

    # env
    episode_length_s = 20.0
    decimation = 4  # 4 physics steps per 120 Hz policy action

    # spaces
    observation_space = 55  # 53 heading-local humanoid features + heading-local XY target offset
    action_space = 17
    state_space = 0
    num_amp_observations = 10  # current frame and one previous control frame
    amp_observation_space = 53

    early_termination = True
    termination_height = 0.5

    motion_files: list[str] = MISSING
    motion_weights: list[float] = MISSING
    motion_reset_weight: list[float] | None = None  # Reset only; None uses motion_weights.
    # The six-field GMR NPZ omits joint names and body rotations; read them from its MJCF.
    motion_mjcf_file = "/home/hy/workspace/humanoid-exo_model/mjcf/walk_skeleton_body_usd_collision.xml"
    reference_body = "pelvis"  # Observation and termination reference; the articulation root is pelvis.
    reset_strategy = "random"  # default, random, random-start
    """Strategy to be followed when resetting each environment (humanoid's pose and joint states).

    * default: pose and joint states are set to the initial state of the asset.
    * random: pose and joint states are set by sampling motions at random, uniform times.
    * random-start: pose and joint states are set by sampling motion at the start (time zero).
    """

    # Sample beyond the arrival tolerance, within +/-90 degrees of the current heading.
    target_min_distance = 0.0
    target_max_distance = 5.0
    target_reset_half_angle = 10.0  # Degrees on each side of the reset pelvis heading.
    target_change_interval = (5.0, 10.0)  # Seconds; timeout for targets not reached.
    goal_tolerance = 0.4**0.4  # MimicKit's squared-distance threshold is 0.5 m^2.
    target_reached_delay = 0.3  # Seconds after first arrival; no stop/continuous dwell required.
    show_goal_marker = True  # Display only; headless runs never create Isaac Sim markers.
    show_heading_marker = True  # Render-only red pelvis heading arrow, updated at up to 30 Hz.
    target_speed = 1.0  # 饱和速度
    target_slowdown_distance = 1.5  # Metres; also fades the facing requirement near the target.

    position_error_scale = 0.5
    velocity_error_scale = 4.0
    position_reward_weight = 0.5
    velocity_reward_weight = 0.4
    facing_reward_weight = 0.1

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
class HumanoidAmpSkeletonMultiWalkEnvCfg(HumanoidAmpSkeletonMultiEnvCfg):
    # Add mirror clips explicitly here with one matching entry in motion_weights.
    motion_files = [
        os.path.join(MOTIONS_DIR, "walk1.npz"),
        os.path.join(MOTIONS_DIR, "walk2.npz"),
        os.path.join(MOTIONS_DIR, "walk3.npz"),
        os.path.join(MOTIONS_DIR, "walk4.npz"),
        os.path.join(MOTIONS_DIR, "walk5.npz"),
        os.path.join(MOTIONS_DIR, "walk6.npz"),
        os.path.join(MOTIONS_DIR, "walk7.npz"),
        os.path.join(MOTIONS_DIR, "walk8.npz"),
        os.path.join(MOTIONS_DIR, "walk9.npz"),
        os.path.join(MOTIONS_DIR, "walk10.npz"),

        os.path.join(MOTIONS_DIR, "long_walk1.npz"),
        os.path.join(MOTIONS_DIR, "long_walk1_mirror.npz"),
        os.path.join(MOTIONS_DIR, "long_walk2.npz"),
        os.path.join(MOTIONS_DIR, "long_walk2_mirror.npz"),
        os.path.join(MOTIONS_DIR, "long_walk3.npz"),
        os.path.join(MOTIONS_DIR, "long_walk3_mirror.npz"),

        os.path.join(MOTIONS_DIR, "walk_start_stop1.npz"),
        os.path.join(MOTIONS_DIR, "walk_start_stop4.npz"),

        os.path.join(MOTIONS_DIR, "walk_turn_right1.npz"),
        os.path.join(MOTIONS_DIR, "walk_turn_left1.npz"),
        os.path.join(MOTIONS_DIR, "walk_turn_right2.npz"),
        os.path.join(MOTIONS_DIR, "walk_turn_left2.npz"),
        os.path.join(MOTIONS_DIR, "walk_turn_right3.npz"),
        os.path.join(MOTIONS_DIR, "walk_turn_left3.npz"),
        os.path.join(MOTIONS_DIR, "walk_turn_right4.npz"),
        os.path.join(MOTIONS_DIR, "walk_turn_left4.npz"),

        # os.path.join(MOTIONS_DIR, "walk_uturn_left1.npz"),
        # os.path.join(MOTIONS_DIR, "walk_uturn_right1.npz"),
    ]

    motion_weights = [*([1.0] * 10), *([3.0] * 6), *([2.5] * 2), *([2.5] * 8)]
    motion_reset_weight = [*([1.0]*5), *([0.0]*5), *([0.0]*6), *([0.0]*1), *([0.5]*1), *([0.0]*8)]  # Reset only; None uses motion_weights.
