# Copyright (c) 2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import csv
import os
import time

import gymnasium as gym
import numpy as np
import torch

from isaaclab.envs import DirectMARLEnv

from ..humanoid_amp_skeleton.humanoid_amp_skeleton_multi_env import HumanoidAmpSkeletonMultiEnv
from ..humanoid_amp_skeleton.humanoid_amp_skeleton_multi_power_env import (
    HumanoidAmpSkeletonMultiPowerEnv,
    compute_action_rate_reward,
    compute_power_reward,
)
from ..humanoid_amp_skeleton.motions import MotionLibSkeleton
from .exo_skeleton_mappo_diffstate_env_cfg import ExoSkeletonMappoDiffstateEnvCfg
from .utils.exo_knee_torque_marker import ExoKneeTorqueMarker
from .utils.frozen_human_policy import FrozenHumanPolicy


class ExoSkeletonMappoDiffstateEnv(DirectMARLEnv):
    """Frozen human base policy with residual and assistance action interfaces.

    The environment supplies role-specific task and effort rewards.  AMP style
    reward is added only to the human role by the task-local learner.
    """
    cfg: ExoSkeletonMappoDiffstateEnvCfg
    def __init__(self, cfg: ExoSkeletonMappoDiffstateEnvCfg, render_mode: str | None = None, **kwargs):
        # Validate the checkpoint before starting a simulation context.
        self._is_closed = True
        self.base_policy = FrozenHumanPolicy(cfg.human_checkpoint, cfg.sim.device)
        self.EXO_KNEE_BODY_NAMES = ("tibia_r", "tibia_l")
        super().__init__(cfg, render_mode, **kwargs)

        self.dof_lower_limits = self.robot.data.soft_joint_pos_limits[0, :, 0]
        self.dof_upper_limits = self.robot.data.soft_joint_pos_limits[0, :, 1]
        self.action_offset = 0.5 * (self.dof_upper_limits + self.dof_lower_limits)
        self.action_scale = 0.5 * (self.dof_upper_limits - self.dof_lower_limits)
        self.exo_joint_indices = [self.robot.data.joint_names.index(name) for name in cfg.exo_joint_names]
        self.exo_knee_body_indices = [self.robot.data.body_names.index(name) for name in self.EXO_KNEE_BODY_NAMES]

        self._motion_lib = MotionLibSkeleton(
            motion_files=cfg.motion_files,
            motion_weights=cfg.motion_weights,
            device=self.device,
            mjcf_file=cfg.motion_mjcf_file,
            body_com_offsets=dict(zip(self.robot.data.body_names, self.robot.data.body_com_pos_b[0])),
        )
        self.ref_body_index = self.robot.data.body_names.index(cfg.reference_body)
        self.foot_body_indexes = [self.robot.data.body_names.index(name) for name in ("talus_r", "talus_l")]
        self.motion_dof_indexes = self._motion_lib.get_dof_index(self.robot.data.joint_names)
        self.motion_ref_body_index = self._motion_lib.get_body_index([cfg.reference_body])[0]
        self.motion_pelvis_body_index = self._motion_lib.get_body_index(["pelvis"])[0]
        self.motion_foot_body_indexes = self._motion_lib.get_body_index(["talus_r", "talus_l"])
        self.amp_observation_size = cfg.num_amp_observations * cfg.amp_observation_space
        self.amp_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.amp_observation_size,)
        )
        self.amp_observation_buffer = torch.zeros(
            (self.num_envs, cfg.num_amp_observations, cfg.amp_observation_space), device=self.device
        )
        self._amp_reset_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.goal_positions_w = self.scene.env_origins.clone()
        self.goal_positions_w[:, 2] = 0.0
        self.previous_reference_pos_w = torch.zeros((self.num_envs, 3), device=self.device)
        self.goal_time_left = torch.zeros(self.num_envs, device=self.device)
        self.reward_components = {}
        self._setup_power_reward()
        # Keep lower-limb CSV columns in the articulation's joint order.
        self.HUMAN_LOWER_JOINTS = [
            name for name in self.robot.data.joint_names if name.startswith(("hip_", "knee_", "ankle_"))
        ]
        self.human_lower_dof_indices = [self.robot.data.joint_names.index(name) for name in self.HUMAN_LOWER_JOINTS]

        self._human_obs = torch.zeros((self.num_envs, 55), device=self.device)
        self.exo_effort = torch.zeros((self.num_envs, len(self.exo_joint_indices)), device=self.device)
        self.exo_actions = torch.zeros_like(self.exo_effort)
        self.previous_exo_actions = torch.zeros_like(self.exo_effort)
        # Final bounded human command used by the controller and CSV logger.
        self.actions = torch.zeros((self.num_envs, 17), device=self.device)
        self.human_residual_actions = torch.zeros_like(self.actions)
        self.previous_actions = torch.zeros_like(self.actions)
        self._setup_torque_logging(render_mode)

    def _setup_scene(self):
        HumanoidAmpSkeletonMultiEnv._setup_scene(self)
        self._exo_knee_torque_marker = None
        if self.cfg.show_exo_torque_marker and self.sim.has_gui():
            self._exo_knee_torque_marker = ExoKneeTorqueMarker(self)

    # Reuse the tested task logic. These methods do not call the single-agent base.
    _setup_power_reward = HumanoidAmpSkeletonMultiPowerEnv._setup_power_reward
    _sample_goals = HumanoidAmpSkeletonMultiEnv._sample_goals
    _sample_reset_goals = HumanoidAmpSkeletonMultiEnv._sample_reset_goals
    _reset_strategy_default = HumanoidAmpSkeletonMultiEnv._reset_strategy_default
    _reset_strategy_random = HumanoidAmpSkeletonMultiEnv._reset_strategy_random
    collect_reference_motions = HumanoidAmpSkeletonMultiEnv.collect_reference_motions

    def _setup_torque_logging(self, render_mode: str | None) -> None:
        """Append assistance, human PD estimates and raw residuals to the CSV."""
        self.log_torque = True
        self.torque_log_dir = os.path.join(self.cfg.log_dir or os.path.dirname(__file__), "torque_logs")
        self.torque_log_file = None
        self.torque_writer = None
        self.timestep = 0
        if self.num_envs != 1 and render_mode is None:
            return

        os.makedirs(self.torque_log_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.torque_log_path = os.path.join(self.torque_log_dir, f"torque_{timestamp}.csv")
        try:
            self.torque_log_file = open(self.torque_log_path, "w", newline="", encoding="utf-8")
            self.torque_writer = csv.writer(self.torque_log_file)
            headers = (
                ["timestamp", "timestep"]
                + list(self.robot.data.joint_names)
                + [f"pos_{name}" for name in self.HUMAN_LOWER_JOINTS]
                + [f"vel_{name}" for name in self.HUMAN_LOWER_JOINTS]
                + [f"action_{name}" for name in self.HUMAN_LOWER_JOINTS]
                + [f"exo_action_{name}" for name in self.cfg.exo_joint_names]
                + [f"human_torque_est_{name}" for name in self.HUMAN_LOWER_JOINTS]
                + [f"residual_action_{name}" for name in self.robot.data.joint_names]
            )
            self.torque_writer.writerow(headers)
        except OSError as error:
            self.log_torque = False
            print(f"[ERROR] 力矩日志创建失败：{error}")
            return
        self.sim.add_physics_callback("torque_log_callback", self._record_data)
        print(f"[INFO] 力矩日志启动成功！保存至：{self.torque_log_path}")

    def _record_data(self, dt: float):
        """Record env 0 at the same physics callback as the original logger."""
        if not self.log_torque or self.torque_writer is None:
            return
        data = self.robot.data
        lower = self.human_lower_dof_indices
        values = torch.cat(
            (
                data.applied_torque[0],
                data.joint_pos[0, lower],
                data.joint_vel[0, lower],
                self.actions[0, lower],
                self.exo_actions[0],
                self._get_human_torques()[0, lower],
                self.human_residual_actions[0],
            )
        ).cpu().tolist()
        self.torque_writer.writerow([self.sim.current_time, self.timestep] + values)
        if self.timestep % 100 == 0:
            print(f"[INFO] 已记录{self.timestep}步力矩数据，当前时间：{self.sim.current_time:.2f}s")
        self.timestep += 1

    def reset(self, seed: int | None = None, options: dict | None = None):
        # This Isaac Lab version's MARL reset omits the initial kinematics forward
        # performed by DirectRLEnv. Preserve the original baseline observation.
        if seed is not None:
            self.seed(seed)
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.obs_dict = self._get_observations()
        self.agents = [agent for agent in self.possible_agents if agent in self.obs_dict]
        return self.obs_dict, self.extras

    def _pre_physics_step(self, actions: dict[str, torch.Tensor]):
        with torch.no_grad():
            # Preserve the actor's raw output before residual scaling and tanh.
            if self.torque_writer is not None:
                self.human_residual_actions.copy_(actions["human"])
            base_actions = self.base_policy(self._human_obs)
            human_actions = base_actions + self.cfg.human_residual_scale * actions["human"]
            self.actions = torch.tanh(human_actions)
            self.exo_actions = torch.tanh(actions["exo"])
            self.exo_effort = self.cfg.exo_effort_scale * self.exo_actions

    def _apply_action(self):
        HumanoidAmpSkeletonMultiEnv._apply_action(self)
        self.robot.set_joint_effort_target(self.exo_effort, joint_ids=self.exo_joint_indices)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        # Also updates the original AMP history once, shared by the two roles.
        self._human_obs = HumanoidAmpSkeletonMultiEnv._get_observations(self)["policy"]
        exo_obs = compute_exo_obs(self._human_obs, self.human_lower_dof_indices)
        return {"human": self._human_obs, "exo": exo_obs}

    def _get_states(self) -> torch.Tensor:
        return torch.cat((self._human_obs, self.exo_effort, self.goal_time_left[:, None]), dim=-1)

    def _get_rewards(self) -> dict[str, torch.Tensor]:
        # Reuse tracking, target timers and logs; evaluate human power only once.
        task_reward = HumanoidAmpSkeletonMultiEnv._get_rewards(self)
        power_reward, power_components = compute_power_reward(
            self._get_human_torques(),
            self.robot.data.joint_vel,
            self.power_joint_scale,
            self.cfg.power_reward_scale,
            self.cfg.power_reward_weight,
        )
        human_action_rate_reward = compute_action_rate_reward(
            self.actions,
            self.previous_actions,
            self.cfg.action_rate_threshold,
            self.cfg.action_rate_weight,
        )
        # Match power: the first command has no previous action in this episode.
        human_action_rate_reward = torch.where(self.episode_length_buf > 1, human_action_rate_reward, 0.0)
        self.previous_actions.copy_(self.actions)
        human_reward = task_reward + power_reward + human_action_rate_reward
        # Discrete action-change penalty on bounded outputs, independent of Nm
        # scaling. This is a per-control-step difference, without division by dt.
        action_rate_cost = torch.square(self.exo_actions - self.previous_exo_actions).mean(dim=1)
        action_rate_cost = torch.where(self.episode_length_buf > 1, action_rate_cost, 0.0)
        self.previous_exo_actions.copy_(self.exo_actions)
        exo_reward = (
            power_reward + self.cfg.exo_task_reward_weight * task_reward
            - self.cfg.exo_action_rate_weight * action_rate_cost
        )
        self.reward_components["reward_power"] = power_reward.detach()
        self.reward_components["human_power"] = power_components["human_power"].detach()
        self.reward_components["reward_action_rate"] = human_action_rate_reward.detach()
        self.extras["log"].update(
            {
                "reward-power/step": power_reward.mean(),
                "task/human_power/step": power_components["human_power"].mean(),
                "reward-action_rate/step": human_action_rate_reward.mean(),
                "reward/human_environment/step": human_reward.mean(),
                "reward/exo_action_rate/step": (-self.cfg.exo_action_rate_weight * action_rate_cost).mean(),
                "reward/exo_environment/step": exo_reward.mean(),
            }
        )
        return {"human": human_reward, "exo": exo_reward}

    def _get_human_torques(self) -> torch.Tensor:
        # ImplicitActuator's computed_torque includes the feedforward effort.
        # Remove assistance BEFORE clipping to obtain the human PD estimate,
        # rather than treating the sum of human/exo torques as human effort.
        human_torque = self.robot.data.computed_torque - self.robot.data.joint_effort_target
        limit = self.robot.data.joint_effort_limits
        return torch.clamp(human_torque, min=-limit, max=limit)

    def _get_dones(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        died, time_out = HumanoidAmpSkeletonMultiEnv._get_dones(self)
        return (
            {agent: died for agent in self.possible_agents},
            {agent: time_out for agent in self.possible_agents},
        )

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        self.robot.reset(env_ids)
        super()._reset_idx(env_ids)
        if self.cfg.reset_strategy == "default":
            root_state, joint_pos, joint_vel = self._reset_strategy_default(env_ids)
        elif self.cfg.reset_strategy.startswith("random"):
            root_state, joint_pos, joint_vel = self._reset_strategy_random(
                env_ids, self.cfg.reset_strategy.endswith("start")
            )
        else:
            raise ValueError(f"Unknown reset strategy: {self.cfg.reset_strategy}")
        self.robot.write_root_link_pose_to_sim(root_state[:, :7], env_ids)
        self.robot.write_root_com_velocity_to_sim(root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
        self._amp_reset_mask[env_ids] = True
        self._sample_reset_goals(env_ids, root_state)
        self.previous_reference_pos_w[env_ids] = self.robot.data.body_pos_w[env_ids, self.ref_body_index]
        self.exo_effort[env_ids] = 0.0
        self.exo_actions[env_ids] = 0.0
        self.previous_exo_actions[env_ids] = 0.0
        self.actions[env_ids] = 0.0
        self.human_residual_actions[env_ids] = 0.0
        self.previous_actions[env_ids] = 0.0

    def close(self):
        if getattr(self, "torque_log_file", None) is not None:
            self.torque_writer = None
            self.torque_log_file.close()
            self.torque_log_file = None
        super().close()


@torch.jit.script
def compute_exo_obs(human_obs: torch.Tensor, lower_dof_indices: list[int]) -> torch.Tensor:
    """43 exo features selected from the already heading-local human observation."""
    joint_pos = human_obs[:, :17]
    joint_vel = human_obs[:, 17:34]
    return torch.cat(
        (
            joint_pos[:, lower_dof_indices],  # 14: lower-limb joint positions
            joint_vel[:, lower_dof_indices],  # 14: lower-limb joint velocities
            human_obs[:, 47:53],  # 6: right/left foot positions relative to pelvis
            human_obs[:, 35:41],  # 6: pelvis tangent and normal
            human_obs[:, 44:47],  # 3: pelvis angular velocity
        ),
        dim=-1,
    )
