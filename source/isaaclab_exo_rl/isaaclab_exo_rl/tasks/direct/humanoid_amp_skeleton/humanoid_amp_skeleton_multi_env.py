# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import csv
import os
import time

import gymnasium as gym
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import quat_apply

from .humanoid_amp_skeleton_multi_env_cfg import HumanoidAmpSkeletonMultiEnvCfg
from .utils.heading_marker import HeadingMarker
from .motions import MotionLibSkeleton
import omni.usd
from pxr import Usd, UsdGeom


class HumanoidAmpSkeletonMultiEnv(DirectRLEnv):
    cfg: HumanoidAmpSkeletonMultiEnvCfg

    def __init__(self, cfg: HumanoidAmpSkeletonMultiEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        print(f"最终刚度: {self.robot.data.joint_stiffness[0]}")
        print(f"最终阻尼: {self.robot.data.joint_damping[0]}")
        actuator = self.robot.actuators["body"]
        print(f"最终kp:{actuator.stiffness[0]}")
        print(f"最终kd:{actuator.damping[0]}")
        print("Joint names:", self.robot.data.joint_names)
        print("Body names:", self.robot.data.body_names)
        print("Num DOFs:", len(self.robot.data.joint_names))
        print("Num bodies:", len(self.robot.data.body_names))
        # action offset and scale
        dof_lower_limits = self.robot.data.soft_joint_pos_limits[0, :, 0]
        dof_upper_limits = self.robot.data.soft_joint_pos_limits[0, :, 1]
        self.dof_lower_limits = dof_lower_limits
        self.dof_upper_limits = dof_upper_limits
        self.action_offset = 0.5 * (dof_upper_limits + dof_lower_limits)
        self.action_scale = 0.5 * (dof_upper_limits - dof_lower_limits)
        print(f"动作下限: {dof_lower_limits}")
        print(f"动作上限: {dof_upper_limits}")

        # Load weighted clips without changing the single-motion loader API.
        self._motion_lib = MotionLibSkeleton(
            motion_files=self.cfg.motion_files,
            motion_weights=self.cfg.motion_weights,
            device=self.device,
            mjcf_file=self.cfg.motion_mjcf_file,
            body_com_offsets=dict(zip(self.robot.data.body_names, self.robot.data.body_com_pos_b[0])),
        )
        if self.cfg.target_max_distance <= self.cfg.goal_tolerance:
            raise ValueError("Target maximum distance must exceed the arrival tolerance.")
        if not (0.0 <= self.cfg.target_min_distance < self.cfg.target_max_distance):
            raise ValueError("Target distances must satisfy 0 <= min < max.")
        if not (0.0 <= self.cfg.target_reset_half_angle <= 180.0):
            raise ValueError("Reset target half-angle must be between 0 and 180 degrees.")
        if not (0.0 < self.cfg.target_change_interval[0] <= self.cfg.target_change_interval[1]):
            raise ValueError("Target update intervals must satisfy 0 < min <= max.")
        if self.cfg.goal_tolerance <= 0.0:
            raise ValueError("Goal tolerance must be positive.")
        if self.cfg.target_reached_delay <= 0.0:
            raise ValueError("Target arrival delay must be positive.")
        if (
            self.cfg.target_speed <= 0.0
            or self.cfg.target_slowdown_distance <= 0.0
            or self.cfg.position_error_scale <= 0.0
            or self.cfg.velocity_error_scale <= 0.0
        ):
            raise ValueError("Target speed, slowdown distance and reward scales must be positive.")
        reward_weights = (
            self.cfg.position_reward_weight,
            self.cfg.velocity_reward_weight,
            self.cfg.facing_reward_weight,
        )
        if any(weight < 0.0 for weight in reward_weights) or sum(reward_weights) <= 0.0:
            raise ValueError("Task reward weights must be non-negative and have a positive sum.")


        self.HUMAN_LOWER_JOINTS = [
            name for name in self.robot.data.joint_names if name.startswith(("hip_", "knee_", "ankle_"))
        ]
        self.human_lower_dof_indices = [self.robot.data.joint_names.index(name) for name in self.HUMAN_LOWER_JOINTS]
        print("Body masses:", self.robot.data.default_mass[0])

        # DOF and key body indexes
        # key_body_names = ["hand_r", "hand_l", "talus_r", "talus_l"]
        # Observation reference and articulation root are pelvis by default.
        self.ref_body_index = self.robot.data.body_names.index(self.cfg.reference_body)
        # self.key_body_indexes = [self.robot.data.body_names.index(name) for name in key_body_names]
        self.foot_body_indexes = [self.robot.data.body_names.index(name) for name in ("talus_r", "talus_l")]  # 足部body
        self.motion_dof_indexes = self._motion_lib.get_dof_index(self.robot.data.joint_names)
        self.motion_ref_body_index = self._motion_lib.get_body_index([self.cfg.reference_body])[0]
        # self.motion_key_body_indexes = self._motion_loader.get_body_index(key_body_names)
        self.motion_pelvis_body_index = self._motion_lib.get_body_index(["pelvis"])[0]
        self.motion_foot_body_indexes = self._motion_lib.get_body_index(["talus_r", "talus_l"])
        print("在motion中关节索引:", self.motion_dof_indexes)

        self.reward_components: dict[str, torch.Tensor] = {}
        self.human_target = self.action_offset.unsqueeze(0).repeat(self.num_envs, 1)

        # reconfigure AMP observation space according to the number of observations and create the buffer
        self.amp_observation_size = self.cfg.num_amp_observations * self.cfg.amp_observation_space
        self.amp_observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.amp_observation_size,))
        # Store raw world features; localize the full window on output.
        self.amp_observation_buffer = torch.zeros(
            (self.num_envs, self.cfg.num_amp_observations, self.cfg.amp_observation_space), device=self.device
        )
        # The reset mask is used to indicate which environments need to be reset at the next step.
        self._amp_reset_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # Rod base in world coordinates, shared with the replay recorder.
        # Keep this on-device so the replay recorder can select one environment before copying.
        self.goal_positions_w = self.scene.env_origins.clone()
        self.goal_positions_w[:, 2] = 0.0  # The shared ground plane is at world Z = 0.
        self.previous_reference_pos_w = torch.zeros((self.num_envs, 3), device=self.device)
        self.goal_time_left = torch.zeros(self.num_envs, device=self.device)

        self._setup_torque_logging(render_mode)

    def _setup_torque_logging(self, render_mode: str | None) -> None:
        """Initialize the optional single-environment torque/action CSV log."""
        self.log_torque = True
        self.torque_log_dir = os.path.join(
            self.cfg.log_dir or os.path.dirname(__file__),
            "torque_logs",
        )
        self.torque_log_file = None
        self.torque_writer = None
        self.timestep = 0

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

        if self.torque_writer is not None:
            self.sim.add_physics_callback("torque_log_callback", self._record_data)
            print("[INFO] 仿真回调绑定成功，将每帧记录力矩数据")

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)

        # 修复克隆环境中骨架 visual 不更新的问题
        stage = omni.usd.get_context().get_stage()
        robot_prim = stage.GetPrimAtPath("/World/envs/env_0/Robot")
        for prim in list(Usd.PrimRange(robot_prim)):
            if prim.GetName() == "visuals" and prim.IsInstance():
                # 解决克隆环境骨架 visual 不更新
                prim.SetInstanceable(False)
            elif prim.GetName() == "collisions":
                # 隐藏碰撞几何的外观
                UsdGeom.Imageable(prim).MakeInvisible()
        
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

        if self.cfg.show_heading_marker and self.sim.has_gui():
            self._heading_marker = HeadingMarker(self)

        # 目标点显示
        self._goal_marker = None
        if self.cfg.show_goal_marker and self.sim.has_gui():
            self._goal_marker = VisualizationMarkers(
                VisualizationMarkersCfg(
                    prim_path="/Visuals/Goals",
                    markers={
                        "goal": sim_utils.CylinderCfg(
                            radius=0.025,
                            height=1.0,
                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.3, 1.0)),
                        ),
                    },
                )
            )
            self._goal_marker.set_visibility(False)


    def _pre_physics_step(self, actions: torch.Tensor):
        # The Gaussian policy supplies an unbounded latent action. Reject
        # invalid values instead of silently turning them into zero, then map
        # the command smoothly to [-1, 1] before joint-target scaling. The
        # torque logger records this bounded command from self.actions.
        self.actions = torch.tanh(actions).detach()

    def _apply_action(self):
        human_target = self.action_offset + self.action_scale * self.actions
        human_target = torch.clamp(human_target, min=self.dof_lower_limits, max=self.dof_upper_limits)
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
            self.robot.data.body_pos_w[:, self.foot_body_indexes], # 仅足部，上肢锁定
        )
        amp_obs = compute_amp_obs(
            self.robot.data.joint_pos,
            self.robot.data.joint_vel,
            self.robot.data.body_pos_w[:, self.ref_body_index],
            self.robot.data.body_quat_w[:, self.ref_body_index],
            self.robot.data.body_lin_vel_w[:, self.ref_body_index],
            self.robot.data.body_ang_vel_w[:, self.ref_body_index],
            self.robot.data.body_pos_w[:, self.foot_body_indexes],  # 仅足部
        )

        # # A default pose has no sampled past; repeat its current frame after reset.
        if self.cfg.reset_strategy == "default":
            self.amp_observation_buffer[self._amp_reset_mask] = amp_obs[self._amp_reset_mask, None, :]
        # Preserve sampled past frames immediately after reset; shift only live environments.
        live_mask = ~self._amp_reset_mask
        for i in reversed(range(self.cfg.num_amp_observations - 1)):
            self.amp_observation_buffer[live_mask, i + 1] = self.amp_observation_buffer[live_mask, i]
        self.amp_observation_buffer[:, 0] = amp_obs
        amp_observations = localize_amp_observations(self.amp_observation_buffer)  # 实际amp观测也是局部化的
        self.extras["amp_obs"] = amp_observations.view(-1, self.amp_observation_size)
        self._amp_reset_mask[:] = False

        # 计算新观测：消除朝向；目标点相对坐标
        obs = localize_amp_observations(obs.unsqueeze(1))[:, 0]
        goal_offset = compute_location_observations(
            self.robot.data.body_pos_w[:, self.ref_body_index],
            self.robot.data.body_quat_w[:, self.ref_body_index],
            self.goal_positions_w,
        )
        return {"policy": torch.cat((obs, goal_offset), dim=-1)}

    def _get_rewards(self) -> torch.Tensor:
        reference_pos_w = self.robot.data.body_pos_w[:, self.ref_body_index] # 当前骨盆位置
        reward, reward_components = compute_location_reward(
            reference_pos_w,
            self.previous_reference_pos_w,
            self.robot.data.body_quat_w[:, self.ref_body_index],
            self.goal_positions_w,
            self.step_dt,
            self.cfg.target_speed,
            self.cfg.target_slowdown_distance,
            self.cfg.position_error_scale,
            self.cfg.velocity_error_scale,
            self.cfg.position_reward_weight,
            self.cfg.velocity_reward_weight,
            self.cfg.facing_reward_weight,
        )
        self.previous_reference_pos_w.copy_(reference_pos_w)

        # First arrival shortens the existing timer; leaving the region cannot restart it.
        self.goal_time_left.copy_(torch.where(
            reward_components["goal_distance"] < self.cfg.goal_tolerance,
            torch.clamp_max(self.goal_time_left, self.cfg.target_reached_delay),
            self.goal_time_left,
        ))
        self.goal_time_left -= self.step_dt
        expired_ids = torch.nonzero(self.goal_time_left <= 0.0, as_tuple=False).squeeze(-1)
        if expired_ids.numel() > 0:
            self._sample_goals(expired_ids, reference_pos_w[expired_ids, :2])

        # 奖励分量和诊断指标统一交给训练器记录，回合回报由 skrl 自身统计。
        self.reward_components = {name: value.detach() for name, value in reward_components.items()}
        task_metrics = {"goal_distance", "goal_speed", "toward_goal_speed"}
        self.extras["log"] = {
            (f"task/{name}/step" if name in task_metrics else f"reward-{name}/step"): component.mean()
            for name, component in self.reward_components.items()
        }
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
        
        self._amp_reset_mask[env_ids] = True
        # self._sample_goals(env_ids, root_state[:, :2])
        self._sample_reset_goals(env_ids, root_state)
        self.previous_reference_pos_w[env_ids] = self.robot.data.body_pos_w[env_ids, self.ref_body_index]
        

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
        # Keep clip identity and time paired for the physical reset and AMP history.
        num_samples = env_ids.shape[0]
        # motion_ids = self._motion_lib.sample_motions(num_samples)
        motion_ids = self._motion_lib.sample_reset_motion(
            num_samples, weights=getattr(self.cfg, "motion_reset_weight", None)
        )
        times = np.zeros(num_samples) if start else self._motion_lib.sample_times(motion_ids)
        (
            dof_positions,
            dof_velocities,
            body_positions,
            body_rotations,
            body_linear_velocities,
            body_angular_velocities,
        ) = self._motion_lib.sample(motion_ids, times)

        # 目前骨骼模型的root是pelvis
        motion_root_index = self.motion_pelvis_body_index
        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, 0:3] = body_positions[:, motion_root_index] + self.scene.env_origins[env_ids]
        root_state[:, 2] += 0.01  # lift the humanoid slightly to avoid collisions with the ground
        root_state[:, 3:7] = body_rotations[:, motion_root_index]
        root_state[:, 7:10] = body_linear_velocities[:, motion_root_index]
        root_state[:, 10:13] = body_angular_velocities[:, motion_root_index]
        # get DOFs state
        dof_pos = dof_positions[:, self.motion_dof_indexes]
        dof_vel = dof_velocities[:, self.motion_dof_indexes]

        # update AMP observation，初始化中使用当前motion坐标
        amp_observations = self.collect_reference_motions(num_samples, times, motion_ids, localize=False)
        self.amp_observation_buffer[env_ids] = amp_observations.view(
            num_samples, self.cfg.num_amp_observations, -1
        )

        return root_state, dof_pos, dof_vel


    # 正样本采样：完成1个rollout执行1次，批量采样num_samples(512)个num_amp_observations(随机motion的随机10帧)
    #           初始化时一次就会多次批量采样，直到充满环形缓存motion_dataset；后续每次一次批量采样，覆盖旧样本
    # 负样本采样：每轮优化后存储num_amp_observations(10帧)采样实际仿真amp_obs
    #           第一次rollout时缓存为空，用当前amp_obs代替，每次rollout后补充
    #           样本1 历史负样本  样本2 当前窗口样本
    # 训练判别器：负样本2输入旧判别器输出概率，计算当前风格奖励
    #           准备4组minibatch(每组有放回抽样4096个正样本、负样本1、2)，每组分别计算判别器输出概率，计算每个样本的交叉熵
    #           L0=-logp0 L1=-log(1-p1) L2=-log(1-p2)  L负=0.5L1+0.5L2 L总=0.5L0+0.5L负
    # minibatch大小限制：一组minibatch打乱拆分后只取前discriminator_batch_size个窗口
    def collect_reference_motions(
        self,
        num_samples: int,
        current_times: np.ndarray | None = None,
        motion_ids: np.ndarray | None = None,
        *,
        localize: bool = True,
    ) -> torch.Tensor:
        """Sample a clip-local window and express all frames in its newest heading.

        Physical resets request world features to seed the raw history buffer.
        The default returned to the discriminator is heading-local.
        """
        if motion_ids is None:
            motion_ids = self._motion_lib.sample_motions(num_samples)
        if current_times is None:
            current_times = self._motion_lib.sample_times(motion_ids)
        current_times = np.asarray(current_times, dtype=np.float64)
        motion_ids = np.asarray(motion_ids, dtype=np.int64)
        if current_times.shape != (num_samples,) or motion_ids.shape != (num_samples,):
            raise ValueError("motion_ids and current_times must both have shape (num_samples,).")
        times = (
            np.expand_dims(current_times, axis=-1)
            - self.step_dt * np.arange(0, self.cfg.num_amp_observations)
        ).flatten()
        history_motion_ids = np.repeat(motion_ids, self.cfg.num_amp_observations)
        # get motions
        (
            dof_positions,
            dof_velocities,
            body_positions,
            body_rotations,
            body_linear_velocities,
            body_angular_velocities,
        ) = self._motion_lib.sample(history_motion_ids, times)
        # compute AMP observation of motion
        amp_observation = compute_amp_obs(
            dof_positions[:, self.motion_dof_indexes],
            dof_velocities[:, self.motion_dof_indexes],
            body_positions[:, self.motion_ref_body_index], # Reference body's world position
            body_rotations[:, self.motion_ref_body_index],
            body_linear_velocities[:, self.motion_ref_body_index],
            body_angular_velocities[:, self.motion_ref_body_index],
            body_positions[:, self.motion_foot_body_indexes],
        )
        amp_observations = amp_observation.view(num_samples, self.cfg.num_amp_observations, -1)
        # 如果处于非初始化状态，消除连续帧的世界朝向，转换为最后帧的局部坐标系
        if localize:
            amp_observations = localize_amp_observations(amp_observations)
        return amp_observations.reshape(num_samples, self.amp_observation_size)

    # 目标点采样
    def _sample_goals(self, env_ids: torch.Tensor, current_xy: torch.Tensor) -> None:
        min_distance = max(self.cfg.goal_tolerance, getattr(self.cfg, "target_min_distance", 0.0))
        radius = min_distance + (self.cfg.target_max_distance - min_distance) * torch.rand_like(
            current_xy[:, 0]
        )
        forward_local = current_xy.new_zeros((len(env_ids), 3))
        forward_local[:, 0] = 1.0
        forward_w = quat_apply(
            self.robot.data.body_quat_w[env_ids, self.ref_body_index], forward_local
        )
        heading = torch.atan2(forward_w[:, 1], forward_w[:, 0])
        angle = heading + (2.0 * torch.rand_like(radius) - 1.0) * (0.5 * torch.pi)
        offset = radius[:, None] * torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1)
        self.goal_positions_w[env_ids, :2] = current_xy + offset
        interval_min, interval_max = self.cfg.target_change_interval
        self.goal_time_left[env_ids] = interval_min + torch.rand_like(radius) * (interval_max - interval_min)
        if self._goal_marker is not None:
            positions = self.goal_positions_w.clone()
            positions[:, 2] += 0.5  # Cylinder centers; recorded positions remain on the ground.
            self._goal_marker.set_visibility(True)
            self._goal_marker.visualize(translations=positions)

    def _sample_reset_goals(self, env_ids: torch.Tensor, root_state: torch.Tensor) -> None:
        """Sample the first target in a sector around the newly reset pelvis heading."""
        forward = torch.zeros_like(root_state[:, :3])
        forward[:, 0] = 1.0
        forward_w = quat_apply(root_state[:, 3:7], forward)
        heading = torch.atan2(forward_w[:, 1], forward_w[:, 0])
        half_angle = self.cfg.target_reset_half_angle * torch.pi / 180.0
        angle = heading + (2.0 * torch.rand_like(heading) - 1.0) * half_angle
        min_distance = max(self.cfg.goal_tolerance, getattr(self.cfg, "target_min_distance", 0.0))
        radius = min_distance + (self.cfg.target_max_distance - min_distance) * torch.rand_like(
            heading
        )
        offset = radius[:, None] * torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1)
        self.goal_positions_w[env_ids, :2] = root_state[:, :2] + offset
        interval_min, interval_max = self.cfg.target_change_interval
        self.goal_time_left[env_ids] = interval_min + torch.rand_like(radius) * (interval_max - interval_min)
        if self._goal_marker is not None:
            positions = self.goal_positions_w.clone()
            positions[:, 2] += 0.5
            self._goal_marker.set_visibility(True)
            self._goal_marker.visualize(translations=positions)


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


    def close(self):
        # 关闭日志文件（确保数据写入）
        if getattr(self, "torque_log_file", None) is not None:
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

@torch.jit.script
def rotate_to_heading_frame(vectors: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
    """Rotate world vectors about Z by minus heading; heading must broadcast over vectors."""
    cosine, sine = torch.cos(heading), torch.sin(heading)
    x, y, z = vectors.unbind(dim=-1)
    return torch.stack((cosine * x + sine * y, -sine * x + cosine * y, z), dim=-1)

# AMP观测的局部化(实际amp观测和motion采样(除初始化))，等同于连续帧同步相对最后帧姿态，而非绝对世界坐标系
@torch.jit.script
def localize_amp_observations(world_observations: torch.Tensor) -> torch.Tensor:
    """Use the newest frame's heading for every frame, preserving relative turning.

    Input is (batch, history, features), newest first. The prefix contains joint
    positions, joint velocities and height. The final six 3D vectors are
    tangent, normal, linear velocity, angular velocity and two relative feet.
    """
    vector_size = 3
    num_vectors = 6  # tangent, normal, linear/angular velocity, right/left foot
    vector_start = world_observations.shape[-1] - num_vectors * vector_size
    vectors = world_observations[..., vector_start:].reshape(
        world_observations.shape[0], world_observations.shape[1], num_vectors, vector_size
    )
    newest_tangent = vectors[:, 0, 0]
    heading = torch.atan2(newest_tangent[:, 1], newest_tangent[:, 0])
    local_vectors = rotate_to_heading_frame(vectors, heading[:, None, None])
    return torch.cat((world_observations[..., :vector_start], local_vectors.flatten(start_dim=-2)), dim=-1)


@torch.jit.script
def compute_location_observations(
    reference_pos_w: torch.Tensor,
    reference_quat_w: torch.Tensor,
    goal_positions_w: torch.Tensor,
) -> torch.Tensor:
    """MimicKit target XY offset in the character's horizontal heading frame."""
    forward = torch.zeros_like(reference_pos_w)
    forward[:, 0] = 1.0
    facing = quat_apply(reference_quat_w, forward)
    heading = torch.atan2(facing[:, 1], facing[:, 0])
    return rotate_to_heading_frame(goal_positions_w - reference_pos_w, heading)[:, :2]

@torch.jit.script
def compute_obs(
    dof_positions: torch.Tensor,
    dof_velocities: torch.Tensor,
    root_body_positions_w: torch.Tensor,
    root_body_rotations_w: torch.Tensor,
    root_body_linear_velocities_w: torch.Tensor,
    root_body_angular_velocities_w: torch.Tensor,
    foot_body_positions_w: torch.Tensor,
) -> torch.Tensor:
    """53 raw policy features; the caller converts them to the horizontal heading frame."""
    obs = torch.cat(
        (
            dof_positions, # 17
            dof_velocities, # 17
            root_body_positions_w[:, 2:3],  # 1: root body height
            quaternion_to_tangent_and_normal(root_body_rotations_w), # 6
            root_body_linear_velocities_w, # 3
            root_body_angular_velocities_w, # 3
            (foot_body_positions_w - root_body_positions_w.unsqueeze(-2)).view(foot_body_positions_w.shape[0], -1), # 6
        ),
        dim=-1,
    )
    return obs

@torch.jit.script
def compute_amp_obs(
    dof_positions: torch.Tensor,
    dof_velocities: torch.Tensor,
    root_body_positions_w: torch.Tensor,
    root_body_rotations_w: torch.Tensor,
    root_body_linear_velocities_w: torch.Tensor,
    root_body_angular_velocities_w: torch.Tensor,
    foot_body_positions_w: torch.Tensor,
) -> torch.Tensor:
    """53 raw world features; localize after assembling a complete AMP history window."""
    amp_obs = torch.cat(
        (
            dof_positions, # 17
            dof_velocities, # 17
            root_body_positions_w[:, 2:3],  # 1: root body height
            quaternion_to_tangent_and_normal(root_body_rotations_w), # 6
            root_body_linear_velocities_w, # 3
            root_body_angular_velocities_w, # 3
            (foot_body_positions_w - root_body_positions_w.unsqueeze(-2)).view(foot_body_positions_w.shape[0], -1), # 6
        ),
        dim=-1,
    )
    return amp_obs


@torch.jit.script
def compute_location_reward(
    reference_pos_w: torch.Tensor,
    previous_reference_pos_w: torch.Tensor,
    reference_quat_w: torch.Tensor,
    goal_positions_w: torch.Tensor,
    dt: float,
    target_speed: float,
    target_slowdown_distance: float,
    position_error_scale: float,
    velocity_error_scale: float,
    position_reward_weight: float,
    velocity_reward_weight: float,
    facing_reward_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Continuous position, distance-dependent XY velocity and near-target relaxed facing rewards."""
    goal_offset = goal_positions_w[:, :2] - reference_pos_w[:, :2]
    distance_squared = torch.sum(torch.square(goal_offset), dim=-1)
    goal_direction = torch.nn.functional.normalize(goal_offset, dim=-1)
    # Measure displacement of the same link origin, rather than mixing its position
    # with COM velocity. This also matches MimicKit's control-step velocity estimate.
    planar_velocity = (reference_pos_w[:, :2] - previous_reference_pos_w[:, :2]) / dt
    speed_squared = torch.sum(torch.square(planar_velocity), dim=-1)
    toward_goal_speed = torch.sum(goal_direction * planar_velocity, dim=-1)
    distance_scale_squared = target_slowdown_distance * target_slowdown_distance
    reference_velocity = target_speed * goal_offset / torch.sqrt(distance_squared + distance_scale_squared).unsqueeze(-1)
    velocity_error_squared = torch.sum(torch.square(planar_velocity - reference_velocity), dim=-1)
    velocity_reward = torch.exp(-velocity_error_scale * velocity_error_squared)

    position_reward = torch.exp(-position_error_scale * distance_squared)

    forward = torch.zeros_like(reference_pos_w)
    forward[:, 0] = 1.0
    facing_xy = torch.nn.functional.normalize(quat_apply(reference_quat_w, forward)[:, :2], dim=-1)
    facing_cosine = torch.clamp(torch.sum(facing_xy * goal_direction, dim=-1), min=-1.0, max=1.0)
    facing_weight = distance_squared / (distance_squared + distance_scale_squared)
    facing_reward = 1.0 - facing_weight + facing_weight * (1.0 + facing_cosine) * 0.5

    weighted_position = position_reward_weight * position_reward
    weighted_velocity = velocity_reward_weight * velocity_reward
    weighted_facing = facing_reward_weight * facing_reward
    reward = weighted_position + weighted_velocity + weighted_facing
    return reward, {
        "position": weighted_position,
        "velocity": weighted_velocity,
        "facing": weighted_facing,
        "goal_distance": torch.sqrt(distance_squared),
        "goal_speed": torch.sqrt(speed_squared),
        "toward_goal_speed": toward_goal_speed,
    }
