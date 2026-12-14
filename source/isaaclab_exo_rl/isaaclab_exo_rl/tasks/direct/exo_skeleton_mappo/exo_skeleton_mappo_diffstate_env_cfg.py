# Copyright (c) 2026
# SPDX-License-Identifier: BSD-3-Clause

import os
from pathlib import Path

from isaaclab_exo_rl.assets import HUMANOID_SKELETON_17_CFG

from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectMARLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass

PROJECT_ROOT = Path(__file__).resolve().parents[6]
MOTIONS_DIR = os.path.join(PROJECT_ROOT, "datas", "amc")


@configclass
class ExoSkeletonMappoDiffstateEnvCfg(DirectMARLEnvCfg):
    """Human AMP residual and PPO assistance on a frozen multi-power policy."""

    # env
    episode_length_s = 20.0
    decimation = 4  # 4 physics steps per 120 Hz policy action

    # spaces
    possible_agents = ["human", "exo"]
    observation_spaces = {"human": 55, "exo": 43}
    action_spaces = {"human": 17, "exo": 2}
    # Original human observation, previous assistance (Nm), goal timer (s).
    state_space = 58
    num_amp_observations = 10
    amp_observation_space = 53

    early_termination = True
    termination_height = 0.5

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
    ]
    motion_weights = [*([1.0] * 10), *([3.0] * 6), *([2.5] * 2), *([2.5] * 8)]
    motion_reset_weight = [*([1.0] * 5), *([0.0] * 5), *([0.0] * 6), *([0.0] * 1), *([0.5] * 1), *([0.0] * 8)]
    motion_mjcf_file = "/home/hy/workspace/humanoid-exo_model/mjcf/walk_skeleton_body_usd_collision.xml"
    reference_body = "pelvis"
    reset_strategy = "random"  # default, random, random-start

    # Target tracking, matching the multi_power task.
    target_min_distance = 0.0
    target_max_distance = 5.0
    target_reset_half_angle = 10.0
    target_change_interval = (5.0, 10.0)
    goal_tolerance = 0.4**0.4
    target_reached_delay = 0.3
    show_goal_marker = True
    show_heading_marker = True
    target_speed = 1.0
    target_slowdown_distance = 1.5

    position_error_scale = 0.5
    velocity_error_scale = 4.0
    position_reward_weight = 0.5
    velocity_reward_weight = 0.4
    facing_reward_weight = 0.1

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 480,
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

    # Same always-active human power reward as the multi_power task.
    power_reward_weight = 1.0
    power_reward_scale = 1000.0
    action_rate_threshold = 0.2
    action_rate_weight = 0.1
    power_joint_weights = {
        "hip_x": 0.8, "hip_y": 1.2, "hip_z": 0.7,
        "knee_y": 1.6,
        "ankle_x": 0.8, "ankle_y": 1.2, "ankle_z": 0.7,
        "back_x": 0.3, "back_y": 0.6, "back_z": 0.3,
    }


    # Exo MAPPO additions.
    human_checkpoint: str = "logs/skrl/humanoid_amp_skeleton/humanoid_amp_skeleton_multi_power_walk/2026-11-28_19-21-00_amp_torch/checkpoints/agent_160000.pt"  # Fill in the final multi_power checkpoint, or pass --human_checkpoint.
    human_residual_scale = 0.05  # 人体残差输出系数
    exo_effort_scale = 5.0  # tanh后action系数 Nm
    exo_joint_names = ["knee_y_r", "knee_y_l"]
    show_exo_torque_marker = True  # GUI-only, render-callback visual
    # Exo receives human power + a small tracking term - action-change cost.
    exo_task_reward_weight = 0.10  # 外骨骼对任务的考虑
    exo_action_rate_weight = 0.05
