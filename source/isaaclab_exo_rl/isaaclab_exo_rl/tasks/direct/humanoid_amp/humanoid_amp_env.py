# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import csv
import datetime
import os
import time

import gymnasium as gym
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import quat_apply

from .humanoid_amp_env_cfg import HumanoidAmpEnvCfg
from .motions.motion_loader_factory import load_motion


class HumanoidAmpEnv(DirectRLEnv):
    cfg: HumanoidAmpEnvCfg

    def __init__(self, cfg: HumanoidAmpEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # 修改驱动刚度阻尼kp, kd
        current_stiffness = self.robot.data.joint_stiffness.clone()  # (num_envs, num_joints)
        current_damping = self.robot.data.joint_damping.clone()
        print(f"初始刚度: {current_stiffness[0]}")
        print(f"初始阻尼: {current_damping[0]}")
        stiffness_scale = 0.5
        damping_scale = 0.5
        new_stiffness = current_stiffness * stiffness_scale
        new_damping = current_damping * damping_scale
        self.robot.write_joint_stiffness_to_sim(new_stiffness)
        self.robot.write_joint_damping_to_sim(new_damping)
        print(f"最终刚度: {self.robot.data.joint_stiffness[0]}")
        print(f"最终阻尼: {self.robot.data.joint_damping[0]}")

        actuator = self.robot.actuators["body"]
        initial_kp = actuator.stiffness.clone()
        initial_kd = actuator.damping.clone()
        print(f"初始kp:{initial_kp[0]}")
        print(f"初始kd:{initial_kd[0]}")
        kp_scale = 0.5
        kd_scale = 0.5  # 0.05
        new_stiffness = initial_kp * kp_scale
        new_damping = initial_kd * kd_scale
        actuator.stiffness[:] = new_stiffness
        actuator.damping[:] = new_damping
        print(f"最终kp:{actuator.stiffness[0]}")
        print(f"最终kd:{actuator.damping[0]}")

        print("Joint names:", self.robot.data.joint_names)
        print("Body names:", self.robot.data.body_names)
        print("Num DOFs:", len(self.robot.data.joint_names))
        print("Num DOFs:", len(self.robot.data.body_names))
        # action offset and scale
        dof_lower_limits = self.robot.data.soft_joint_pos_limits[0, :, 0]
        dof_upper_limits = self.robot.data.soft_joint_pos_limits[0, :, 1]
        self.dof_lower_limits = dof_lower_limits
        self.dof_upper_limits = dof_upper_limits
        self.action_offset = 0.5 * (dof_upper_limits + dof_lower_limits)
        self.action_scale = 0.5 * (dof_upper_limits - dof_lower_limits)
        print(f"动作下限: {dof_lower_limits}")
        print(f"动作上限: {dof_upper_limits}")

        # load motion
        self._motion_loader = load_motion(
            motion_file=self.cfg.motion_file,
            device=self.device,
            reference_npz=self.cfg.motion_reference_npz,
            fixed_neck=self.cfg.motion_fixed_neck,
            fps=self.cfg.motion_fps,
            body_com_offsets=dict(zip(self.robot.data.body_names, self.robot.data.body_com_pos_b[0])),
        )

        self.HUMAN_LOWER_JOINTS = ['right_hip_x', 'right_hip_y', 'right_hip_z', 'left_hip_x', 'left_hip_y', 'left_hip_z', 
                                   'right_knee', 'left_knee', 'right_ankle_x', 'right_ankle_y', 'right_ankle_z', 'left_ankle_x', 'left_ankle_y', 'left_ankle_z']
        self.human_lower_dof_indices = [self.robot.data.joint_names.index(name) for name in self.HUMAN_LOWER_JOINTS]
        self.HUMAN_UPPER_JOINTS = ['abdomen_x', 'abdomen_y', 'abdomen_z', 'neck_x', 'neck_y', 'neck_z', 'right_shoulder_x', 'right_shoulder_y', 'right_shoulder_z', 
                                'left_shoulder_x', 'left_shoulder_y', 'left_shoulder_z', 'right_elbow', 'left_elbow']
        self.human_upper_dof_indices = [self.robot.data.joint_names.index(name) for name in self.HUMAN_UPPER_JOINTS]
        print("Body masses:", self.robot.data.default_mass[0])

        # DOF and key body indexes
        key_body_names = ["right_hand", "left_hand", "right_foot", "left_foot"]
        self.ref_body_index = self.robot.data.body_names.index(self.cfg.reference_body)
        self.key_body_indexes = [self.robot.data.body_names.index(name) for name in key_body_names]
        self.pelvis_body_index = self.robot.data.body_names.index("pelvis")
        self.foot_body_indexes = [self.robot.data.body_names.index(name) for name in ("right_foot", "left_foot")]
        self.motion_dof_indexes = self._motion_loader.get_dof_index(self.robot.data.joint_names)
        self.motion_ref_body_index = self._motion_loader.get_body_index([self.cfg.reference_body])[0]
        self.motion_key_body_indexes = self._motion_loader.get_body_index(key_body_names)
        self.motion_pelvis_body_index = self._motion_loader.get_body_index(["pelvis"])[0]  # 不是root(torso)
        self.motion_foot_body_indexes = self._motion_loader.get_body_index(["right_foot", "left_foot"])
        print("在motion中关节索引:", self.motion_dof_indexes)

        # Reward terms use the same named human upper/lower DOF groups as Exo
        # AMP. The lower-body coefficients follow HUMAN_LOWER_JOINTS order.
        self.power_lower_scale = torch.tensor(
            [0.8, 1.2, 0.7, 0.8, 1.2, 0.7, 1.6, 1.6, 0.8, 1.2, 0.7, 0.8, 1.2, 0.7],
            dtype=torch.float32,
            device=self.device,
        )

        # Action-rate cost is computed on bounded normalized policy actions.
        self.prev_actions = torch.zeros((self.num_envs, self.cfg.action_space), device=self.device)
        self.prev_actions_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.action_rate_cost = torch.zeros(self.num_envs, device=self.device)
        self.reward_components: dict[str, torch.Tensor] = {}
        self.human_target = self.action_offset.unsqueeze(0).repeat(self.num_envs, 1)

        # reconfigure AMP observation space according to the number of observations and create the buffer
        self.amp_observation_size = self.cfg.num_amp_observations * self.cfg.amp_observation_space
        self.amp_observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.amp_observation_size,))
        self.amp_observation_buffer = torch.zeros(
            (self.num_envs, self.cfg.num_amp_observations, self.cfg.amp_observation_space), device=self.device
        )

        self._setup_torque_logging(render_mode)

        # 添加 TensorBoard writer
        log_dir = os.path.join("runs/human_amp", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        self.writer1 = SummaryWriter(log_dir=log_dir)
        self.max_episodes = 1000
        self.envs_episode_count = np.zeros(self.num_envs, dtype=np.int32)  # 每个环境各自的回合
        self.episode_count = 0  # 同步完成回合数
        self.episode_rewards = np.zeros(self.num_envs, dtype=np.float32)  # 回合总奖励(清零版)
        self.envs_episode_rewards = np.zeros((self.num_envs, int(self.max_episodes)), dtype=np.float32)  # 存储每个环境的奖励
        self.global_frame = 0  # 全局帧计数器

    def _setup_torque_logging(self, render_mode: str | None) -> None:
        """Initialize the optional single-environment torque/action CSV log."""
        self.log_torque = True
        self.torque_log_dir = os.path.join(
            self.cfg.log_dir or "./source/isaaclab_exo_rl/isaaclab_exo_rl/tasks/direct/humanoid_amp",
            "torque_logs",
        )
        self.torque_log_file = None
        self.torque_writer = None
        self.timestep = 0

        # Keep the previous behavior: training environments still bind the
        # callback, but without opening a file the callback returns immediately.
        is_simulation = self.num_envs == 1 or render_mode is not None
        if self.log_torque and is_simulation:
            os.makedirs(self.torque_log_dir, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            self.torque_log_path = f"{self.torque_log_dir}/torque_{timestamp}.csv"
            try:
                self.torque_log_file = open(self.torque_log_path, "w", newline="", encoding="utf-8")
                self.torque_writer = csv.writer(self.torque_log_file)
                headers = (
                    ["timestamp", "timestep"]
                    + list(self.robot.data.joint_names)
                    + [f"pos_{name}" for name in self.HUMAN_LOWER_JOINTS]
                    + [f"vel_{name}" for name in self.HUMAN_LOWER_JOINTS]
                    + [f"action_{name}" for name in self.HUMAN_LOWER_JOINTS]
                )
                self.torque_writer.writerow(headers)
                print(f"[INFO] 力矩日志启动成功！保存至：{self.torque_log_path}")
            except Exception as e:
                print(f"[ERROR] 力矩日志创建失败：{e}")
                self.log_torque = False

        if self.log_torque:
            self.sim.add_physics_callback("torque_log_callback", self._record_data)
            print("[INFO] 仿真回调绑定成功，将每帧记录力矩数据")

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)

        # add ground plane
        spawn_ground_plane(
            prim_path="/World/ground",
            cfg=GroundPlaneCfg(
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=1.0,
                    dynamic_friction=1.0,
                    restitution=0.0,
                ),
            ),
        )
        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # we need to explicitly filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=["/World/ground"])

        # add articulation to scene
        self.scene.articulations["robot"] = self.robot
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)


    def _pre_physics_step(self, actions: torch.Tensor):
        # The Gaussian policy supplies an unbounded latent action. Reject
        # invalid values instead of silently turning them into zero, then map
        # the command smoothly to [-1, 1] before joint-target scaling. The
        # torque logger records this bounded command from self.actions.
        if not torch.isfinite(actions).all():
            raise FloatingPointError("Policy produced NaN or Inf actions")
        self.actions = torch.tanh(actions).detach()
        action_delta = self.actions - self.prev_actions
        self.action_rate_cost = torch.mean(torch.square(action_delta), dim=1)
        self.action_rate_cost = torch.where(
            self.prev_actions_valid,
            self.action_rate_cost,
            torch.zeros_like(self.action_rate_cost),
        )
        self.prev_actions.copy_(self.actions)
        self.prev_actions_valid[:] = True

    def _apply_action(self):
        human_target = self.action_offset + self.action_scale * self.actions
        human_target = torch.clamp(human_target, min=self.dof_lower_limits, max=self.dof_upper_limits)
        human_target[:, self.human_upper_dof_indices] *= 0.0  # 上肢关节不动
        self.human_target = human_target  # 存储用于计算力矩估计

        self.robot.set_joint_position_target(human_target)

    def _get_observations(self) -> dict:
        # build task observation
        obs = compute_obs(
            self.robot.data.joint_pos,
            self.robot.data.joint_vel,
            self.robot.data.body_pos_w[:, self.ref_body_index],
            self.robot.data.body_quat_w[:, self.ref_body_index],
            self.robot.data.body_lin_vel_w[:, self.ref_body_index],
            self.robot.data.body_ang_vel_w[:, self.ref_body_index],
            self.robot.data.body_pos_w[:, self.key_body_indexes],
        )
        amp_obs = compute_amp_obs(
            self.robot.data.joint_pos,
            self.robot.data.joint_vel,
            self.robot.data.body_pos_w[:, self.ref_body_index],
            self.robot.data.body_quat_w[:, self.ref_body_index],
            self.robot.data.body_lin_vel_w[:, self.ref_body_index],
            self.robot.data.body_ang_vel_w[:, self.ref_body_index],
            # self.robot.data.body_pos_w[:, self.key_body_indexes], # 手足
            self.robot.data.body_pos_w[:, self.foot_body_indexes], # 仅足部
            self.robot.data.body_pos_w[:, self.pelvis_body_index],
            self.human_lower_dof_indices,
        )

        # update AMP observation history
        for i in reversed(range(self.cfg.num_amp_observations - 1)):
            self.amp_observation_buffer[:, i + 1] = self.amp_observation_buffer[:, i]
        # build AMP observation
        # self.amp_observation_buffer[:, 0] = obs.clone()
        self.amp_observation_buffer[:, 0] = amp_obs.clone()  # 删减后的amp_obs
        self.extras = {"amp_obs": self.amp_observation_buffer.view(-1, self.amp_observation_size)}

        # # 增加历史力矩维度
        # policy_obs = torch.cat((obs, self.prev_actions), dim=-1)
        # return {"policy": policy_obs}
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        joint_pos = self.robot.data.joint_pos
        joint_vel = self.robot.data.joint_vel
        kp = self.robot.data.joint_stiffness
        kd = self.robot.data.joint_damping
        human_pd_torque = kp * (self.human_target - joint_pos) - kd * joint_vel

        reward, reward_components = compute_reward(
            human_pd_torque,
            joint_vel,
            self.action_rate_cost,
            self.human_upper_dof_indices,
            self.human_lower_dof_indices,
            self.power_lower_scale,
            self.cfg.action_rate_weight,
            self.cfg.power_reward_scale,
        )
        self.reward_components = {name: value.detach() for name, value in reward_components.items()}
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        if self.cfg.early_termination:
            died = self.robot.data.body_pos_w[:, self.ref_body_index, 2] < self.cfg.termination_height
        else:
            died = torch.zeros_like(time_out)
        return died, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        self.robot.reset(env_ids)
        super()._reset_idx(env_ids)

        if self.cfg.reset_strategy == "default":
            root_state, joint_pos, joint_vel = self._reset_strategy_default(env_ids)
        elif self.cfg.reset_strategy.startswith("random"):
            start = "start" in self.cfg.reset_strategy
            root_state, joint_pos, joint_vel = self._reset_strategy_random(env_ids, start)
        else:
            raise ValueError(f"Unknown reset strategy: {self.cfg.reset_strategy}")
        
        self.robot.write_root_link_pose_to_sim(root_state[:, :7], env_ids)
        self.robot.write_root_com_velocity_to_sim(root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
        # 动作变化率重置
        self.prev_actions[env_ids] = 0.0
        self.prev_actions_valid[env_ids] = False
        self.action_rate_cost[env_ids] = 0.0

    # reset strategies

    def _reset_strategy_default(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += self.scene.env_origins[env_ids]
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_vel = self.robot.data.default_joint_vel[env_ids].clone()
        return root_state, joint_pos, joint_vel

    def _reset_strategy_random(
        self, env_ids: torch.Tensor, start: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # sample random motion times (or zeros if start is True)
        num_samples = env_ids.shape[0]
        times = np.zeros(num_samples) if start else self._motion_loader.sample_times(num_samples)
        # sample random motions
        (
            dof_positions,
            dof_velocities,
            body_positions,
            body_rotations,
            body_linear_velocities,
            body_angular_velocities,
        ) = self._motion_loader.sample(num_samples=num_samples, times=times)

        # get root transforms (the humanoid torso)
        motion_torso_index = self._motion_loader.get_body_index(["torso"])[0]
        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, 0:3] = body_positions[:, motion_torso_index] + self.scene.env_origins[env_ids]
        root_state[:, 2] += 0.15  # lift the humanoid slightly to avoid collisions with the ground
        root_state[:, 3:7] = body_rotations[:, motion_torso_index]
        root_state[:, 7:10] = body_linear_velocities[:, motion_torso_index]
        root_state[:, 10:13] = body_angular_velocities[:, motion_torso_index]
        # get DOFs state
        dof_pos = dof_positions[:, self.motion_dof_indexes]
        dof_vel = dof_velocities[:, self.motion_dof_indexes]

        # update AMP observation
        amp_observations = self.collect_reference_motions(num_samples, times)
        self.amp_observation_buffer[env_ids] = amp_observations.view(num_samples, self.cfg.num_amp_observations, -1)

        return root_state, dof_pos, dof_vel

    # env methods

    def collect_reference_motions(self, num_samples: int, current_times: np.ndarray | None = None) -> torch.Tensor:
        # sample random motion times (or use the one specified)
        if current_times is None:
            current_times = self._motion_loader.sample_times(num_samples)
        # times = (
        #     np.expand_dims(current_times, axis=-1)
        #     - self._motion_loader.dt * np.arange(0, self.cfg.num_amp_observations)
        # ).flatten()
        times = (
            np.expand_dims(current_times, axis=-1) 
            - self.step_dt * np.arange(0, self.cfg.num_amp_observations)
        ).flatten()
        # get motions
        (
            dof_positions,
            dof_velocities,
            body_positions,
            body_rotations,
            body_linear_velocities,
            body_angular_velocities,
        ) = self._motion_loader.sample(num_samples=num_samples, times=times)
        # compute AMP observation
        amp_observation = compute_amp_obs(
            dof_positions[:, self.motion_dof_indexes],
            dof_velocities[:, self.motion_dof_indexes],
            body_positions[:, self.motion_ref_body_index],  # root/torso原点,motion中刚体计算得到
            body_rotations[:, self.motion_ref_body_index],
            body_linear_velocities[:, self.motion_ref_body_index],
            body_angular_velocities[:, self.motion_ref_body_index],
            # body_positions[:, self.motion_key_body_indexes],  # 手足(motion中的索引)
            body_positions[:, self.motion_foot_body_indexes],  # 足
            body_positions[:, self.motion_pelvis_body_index],
            self.human_lower_dof_indices,
        )
        return amp_observation.view(-1, self.amp_observation_size)
    
    def _record_data(self, dt: float):
        """由仿真回调调用，每帧记录力矩数据"""
        if not self.log_torque or self.torque_writer is None:
            return
        try:
            if not hasattr(self.robot.data, "applied_torque") or self.robot.data.applied_torque is None:
                if self.timestep % 100 == 0:
                    print("[WARNING] applied_torque未初始化,暂不记录")
                self.timestep += 1
                return
            # 取第一个环境的力矩数据
            torque_data = self.robot.data.applied_torque[0].cpu().numpy()
            joint_pos = self.robot.data.joint_pos[0].cpu()
            human_lower_pos = joint_pos[self.human_lower_dof_indices].cpu().numpy()
            joint_vels = self.robot.data.joint_vel[0].cpu()
            human_lower_vels = joint_vels[self.human_lower_dof_indices].cpu().numpy()
            timestamp = self.sim.current_time
            actions_lower = self.actions[0, self.human_lower_dof_indices].cpu().numpy()

            log_row = (
                [timestamp, self.timestep]
                + torque_data.tolist()
                + human_lower_pos.tolist()
                + human_lower_vels.tolist()
                + actions_lower.tolist()
            )
            self.torque_writer.writerow(log_row)

            # 每100帧打印进度
            if self.timestep % 100 == 0:
                print(f"[INFO] 已记录{self.timestep}步力矩数据，当前时间：{timestamp:.2f}s")
            self.timestep += 1
        except Exception as e:
            print(f"[ERROR] 力矩记录失败：{e}")


    def step(self, action: torch.Tensor):
        observations, rewards, terminated, truncated, extras = super().step(action)

        rew_buf = rewards.detach().cpu().numpy() if rewards.requires_grad else rewards.cpu().numpy()

        reset_buf = terminated | truncated
        done_env_ids = reset_buf.nonzero(as_tuple=False).flatten()   # <-- 完全等价于你原来的 self.reset_buf
        self.tensorboard_rew(rew_buf, done_env_ids)

        if "amp_obs" in extras:
            amp_std = extras["amp_obs"].std().item()
            self.writer1.add_scalar("AMP/obs_std", amp_std, self.global_frame)

        return observations, rewards, terminated, truncated, extras
    

    def tensorboard_rew(self, rew_buf, done_env_ids):
        rewards_np = rew_buf.detach().cpu().numpy() if hasattr(rew_buf, "detach") else rew_buf
        self.episode_rewards += rewards_np

        mean_cumulative_reward = self.episode_rewards.mean()  # 所有环境当前帧平均回合奖励
        self.writer1.add_scalar("reward/frame", mean_cumulative_reward, self.global_frame)
        self.global_frame += 1

        mean_step_reward = np.mean(rewards_np)
        self.writer1.add_scalar(f"reward/step", mean_step_reward, self.global_frame)

        for name, component in self.reward_components.items():
            self.writer1.add_scalar(
                f"reward-{name}/step", component.detach().mean().item(), self.global_frame
            )

        for env_id in done_env_ids:
            ep_reward = self.episode_rewards[env_id]  # 完成回合的环境当前回合总奖励
            episode_index = int(self.envs_episode_count[env_id])
            if episode_index >= self.envs_episode_rewards.shape[1]:
                new_capacity = max(self.envs_episode_rewards.shape[1] * 2, episode_index + 1)
                expanded_rewards = np.zeros((self.num_envs, new_capacity), dtype=np.float32)
                expanded_rewards[:, : self.envs_episode_rewards.shape[1]] = self.envs_episode_rewards
                self.envs_episode_rewards = expanded_rewards
                self.max_episodes = new_capacity
            self.envs_episode_rewards[env_id, episode_index] = ep_reward

            if env_id < 10:
                self.writer1.add_scalar(f"reward/episode_env{env_id}", ep_reward, self.envs_episode_count[env_id])

            self.episode_rewards[env_id] = 0.0
            self.envs_episode_count[env_id] += 1

        # 完成某回合所有环境平均奖励
        min_episodes = self.envs_episode_count.min()
        while self.episode_count < min_episodes:
            mean_reward = self.envs_episode_rewards[:self.num_envs, self.episode_count].mean()
            self.writer1.add_scalar("reward/episode_mean", mean_reward, self.episode_count)
            self.episode_count += 1

    def close(self):
        # 关闭 TensorBoard writer
        if hasattr(self, 'writer'):
            self.writer1.close()
            print("[INFO] TensorBoard writer 已关闭")

        # 关闭日志文件（确保数据写入）
        if self.torque_log_file is not None:
            self.torque_writer = None
            self.torque_log_file.close()
            print(f"[INFO] 力矩日志已关闭，保存至：{self.torque_log_path}，共记录{self.timestep}步")
        # 调用父类关闭方法
        super().close()


@torch.jit.script
def quaternion_to_tangent_and_normal(q: torch.Tensor) -> torch.Tensor:
    ref_tangent = torch.zeros_like(q[..., :3])
    ref_normal = torch.zeros_like(q[..., :3])
    ref_tangent[..., 0] = 1
    ref_normal[..., -1] = 1
    tangent = quat_apply(q, ref_tangent)
    normal = quat_apply(q, ref_normal)
    return torch.cat([tangent, normal], dim=len(tangent.shape) - 1)


def compute_obs(
    dof_positions: torch.Tensor,
    dof_velocities: torch.Tensor,
    root_positions: torch.Tensor,
    root_rotations: torch.Tensor,
    root_linear_velocities: torch.Tensor,
    root_angular_velocities: torch.Tensor,
    key_body_positions: torch.Tensor,
) -> torch.Tensor:
    obs = torch.cat(
        (
            dof_positions, # 28
            dof_velocities, # 28
            root_positions[:, 2:3],  # 1 # root body height
            quaternion_to_tangent_and_normal(root_rotations), # 6
            root_linear_velocities, # 3
            root_angular_velocities, # 3
            (key_body_positions - root_positions.unsqueeze(-2)).view(key_body_positions.shape[0], -1), # 12
        ),
        dim=-1,
    )
    return obs

def compute_amp_obs(
    dof_positions: torch.Tensor,
    dof_velocities: torch.Tensor,
    root_positions: torch.Tensor,
    root_rotations: torch.Tensor,
    root_linear_velocities: torch.Tensor,
    root_angular_velocities: torch.Tensor,
    key_body_positions: torch.Tensor,

    pelvis_positions: torch.Tensor,
    lower_dof_indices: list[int],
) -> torch.Tensor:
    """44 AMP features: lower q/dq, torso height/orientation/angular velocity, feet relative to pelvis."""
    obs = torch.cat(
        (   
            # dof_positions, # 28
            # dof_velocities, # 28
            dof_positions[:, lower_dof_indices],
            dof_velocities[:, lower_dof_indices],
            root_positions[:, 2:3],  # root body height
            quaternion_to_tangent_and_normal(root_rotations),
            root_linear_velocities,
            root_angular_velocities,
            # pkl-motion手足位置相对pelvis位置而非root/torso
            # (key_body_positions - root_positions.unsqueeze(-2)).view(key_body_positions.shape[0], -1),
            (key_body_positions - pelvis_positions.unsqueeze(-2)).view(key_body_positions.shape[0], -1),
        ),
        dim=-1,
    )
    return obs


@torch.jit.script
def compute_reward(
    human_pd_torques: torch.Tensor,
    joint_vels: torch.Tensor,
    action_rate_cost: torch.Tensor,
    human_upper_dof_indices: list[int],
    human_lower_dof_indices: list[int],
    power_lower_scale: torch.Tensor,
    action_rate_weight: float,
    power_reward_scale: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return the human PD power reward minus normalized action-rate cost."""
    torque_upper = human_pd_torques[:, human_upper_dof_indices]
    vel_upper = joint_vels[:, human_upper_dof_indices]
    torque_lower = human_pd_torques[:, human_lower_dof_indices]
    vel_lower = joint_vels[:, human_lower_dof_indices]

    power_upper = torch.sum(torch.abs(torque_upper * vel_upper), dim=1)
    power_dof_lower = torch.abs(torque_lower * vel_lower)
    power_lower = torch.sum(power_lower_scale.unsqueeze(0) * power_dof_lower, dim=1)
    total_power = 0.3 * power_upper + 0.7 * power_lower

    reward_power = 1.0 / (total_power / power_reward_scale + 1.0)
    reward_action_rate = action_rate_weight * action_rate_cost
    reward = reward_power - reward_action_rate

    return reward, {"power": reward_power, "action_rate": reward_action_rate}
