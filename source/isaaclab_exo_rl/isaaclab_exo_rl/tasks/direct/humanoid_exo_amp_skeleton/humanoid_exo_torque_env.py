# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import csv
import os
import time

import torch

import omni.usd
from pxr import UsdPhysics

from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_mul

from ..humanoid_amp_skeleton.humanoid_amp_skeleton_env import HumanoidAmpSkeletonEnv
from .humanoid_exo_torque_env_cfg import HumanoidExoTorqueBaseCfg


class HumanoidExoTorqueEnv(HumanoidAmpSkeletonEnv):
    """Human walking with two policy-controlled knee assistance torques."""

    cfg: HumanoidExoTorqueBaseCfg

    def _setup_torque_logging(self, render_mode: str | None) -> None:
        self.log_torque = True
        self.torque_log_dir = os.path.join(
            self.cfg.log_dir or os.path.dirname(__file__),
            "torque_logs",
        )
        self.torque_log_file = None
        self.torque_writer = None
        self.timestep = 0
        if self.num_envs != 1 and render_mode is None:
            return

        os.makedirs(self.torque_log_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.torque_log_path = os.path.join(self.torque_log_dir, f"torque_{timestamp}.csv")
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
        self.sim.add_physics_callback("torque_log_callback", self._record_data)
        print(f"[INFO] Torque log: {self.torque_log_path}")

    def _setup_scene(self):
        super()._setup_scene()
        self.exo_robots: dict[str, Articulation] = {}
        if not self.cfg.explicit_exoskeleton:
            return

        exo_cfgs = {
            "r": self.cfg.robot.exoskeleton_right,
            "l": self.cfg.robot.exoskeleton_left,
        }
        for side, exo_cfg in exo_cfgs.items():
            exo = Articulation(exo_cfg)
            self.scene.articulations[f"exo_{side}"] = exo
            self.exo_robots[side] = exo

    def __init__(self, cfg: HumanoidExoTorqueBaseCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        all_joint_names = self.robot.data.joint_names
        if len(all_joint_names) != 17:
            raise RuntimeError(f"Expected a 17-DOF human articulation, got joints {all_joint_names}")
        self.human_joint_indices = torch.arange(17, dtype=torch.long, device=self.device)
        self.knee_joint_indices = torch.tensor(
            [all_joint_names.index(name) for name in ("knee_y_r", "knee_y_l")],
            dtype=torch.long,
            device=self.device,
        )
        # These actuator and action-mapping values are fixed for each run. Cache
        # them once instead of slicing/reading articulation data every step.
        self.human_action_offset = self.action_offset[self.human_joint_indices].clone()
        self.human_action_scale = self.action_scale[self.human_joint_indices].clone()
        self.human_target_lower = self.dof_lower_limits[self.human_joint_indices].clone()
        self.human_target_upper = self.dof_upper_limits[self.human_joint_indices].clone()
        self.human_kp = self.robot.data.joint_stiffness[0, self.human_joint_indices].clone()
        self.human_kd = self.robot.data.joint_damping[0, self.human_joint_indices].clone()
        self.human_torque_limits = self.robot.data.joint_effort_limits[0, self.human_joint_indices].clone()
        joint_weights = []
        for name in all_joint_names:
            joint_key = name.rsplit("_", 1)[0] if name.endswith(("_r", "_l")) else name
            if joint_key not in self.cfg.power_joint_weights:
                raise ValueError(f"Missing power reward weight for joint {name!r} ({joint_key!r})")
            joint_weights.append(self.cfg.power_joint_weights[joint_key])
        if (
            self.cfg.power_reward_scale <= 0.0
            or self.cfg.power_reward_weight < 0.0
            or any(weight < 0.0 for weight in joint_weights)
        ):
            raise ValueError("Power reward scale must be positive; reward and joint weights must be non-negative")
        self.power_joint_scale = torch.tensor(joint_weights, dtype=torch.float32, device=self.device)

        # The inherited environment writes a second, unrelated TensorBoard
        # stream and synchronizes the GPU on every step. This task logs through
        # skrl's run writer, so close that unused writer and bypass that wrapper.
        if getattr(self, "writer1", None) is not None:
            self.writer1.close()
            self.writer1 = None

        if self.cfg.explicit_exoskeleton:
            self.exo_attachment_frames = {}
            stage = omni.usd.get_context().get_stage()
            for side, exo in self.exo_robots.items():
                if len(exo.data.joint_names) != 1:
                    raise RuntimeError(
                        f"Expected one driven exoskeleton knee DOF for side {side}, got {exo.data.joint_names}"
                    )
                exo_joint_name = f"exo_knee_y_{side}"
                if exo.joint_names[0] != exo_joint_name:
                    raise RuntimeError(
                        f"Expected exoskeleton joint {exo_joint_name} for side {side}, got {exo.joint_names}"
                    )
                print(f"Exoskeleton {side} joint names: {exo.data.joint_names}")
                joint = UsdPhysics.Joint(
                    stage.GetPrimAtPath(f"/World/envs/env_0/Robot/Exoskeleton/{side}/thigh_attachment_1")
                )
                local_pos = [
                    torch.tensor(list(getattr(joint, f"GetLocalPos{i}Attr")().Get()), device=self.device).unsqueeze(0)
                    for i in (0, 1)
                ]
                local_quat = []
                for i in (0, 1):
                    value = getattr(joint, f"GetLocalRot{i}Attr")().Get()
                    local_quat.append(
                        torch.tensor([value.GetReal(), *value.GetImaginary()], device=self.device).unsqueeze(0)
                    )
                relative_quat = quat_mul(local_quat[0], quat_conjugate(local_quat[1]))
                relative_pos = local_pos[0] - quat_apply(relative_quat, local_pos[1])
                self.exo_attachment_frames[side] = (
                    self.robot.body_names.index(f"femur_{side}"),
                    relative_pos,
                    relative_quat,
                )
        self.assistance_torque = torch.zeros((self.num_envs, 2), device=self.device)
        self.actions = torch.zeros((self.num_envs, 19), device=self.device)

    def _pre_physics_step(self, actions: torch.Tensor):
        if actions.shape[-1] != 19:
            raise ValueError(f"Expected 19 actions (17 human targets + 2 knee torques), got {actions.shape}")
        if not torch.isfinite(actions).all():
            raise FloatingPointError("Policy produced NaN or Inf actions")
        self.actions = torch.tanh(actions).detach()
        self.assistance_torque = self.cfg.assistance_torque_scale * self.actions[:, 17:19]

    def _apply_action(self):
        human_actions = self.actions[:, :17]
        human_target = self.human_action_offset + self.human_action_scale * human_actions
        self.human_target = torch.maximum(torch.minimum(human_target, self.human_target_upper), self.human_target_lower)

        self.robot.set_joint_position_target(self.human_target)
        if self.cfg.explicit_exoskeleton:
            for index, side in enumerate(("r", "l")):
                self.exo_robots[side].set_joint_effort_target(self.assistance_torque[:, index : index + 1])
        else:
            self.robot.set_joint_effort_target(self.assistance_torque, joint_ids=self.knee_joint_indices)

    def _get_rewards(self) -> torch.Tensor:
        reward_power, human_power = compute_reward(
            self.human_target,
            self.robot.data.joint_pos[:, self.human_joint_indices],
            self.robot.data.joint_vel[:, self.human_joint_indices],
            self.human_kp,
            self.human_kd,
            self.human_torque_limits,
            self.power_joint_scale,
            self.cfg.power_reward_scale,
            self.cfg.power_reward_weight,
        )
        self.reward_components = {
            "human_power": human_power.detach(),
            "reward_power": reward_power.detach(),
        }
        return reward_power

    def _get_observations(self) -> dict:
        observations = super()._get_observations()
        # _get_observations in the AMP parent rebuilds extras to include amp_obs,
        # so attach the power metrics here, after its reset of the dictionary.
        components = getattr(self, "reward_components", {})
        if components:
            self.extras["log"] = {
                "task/human_power/step": components["human_power"].detach(),
                "reward-power/step": components["reward_power"].detach(),
            }
        return observations

    def step(self, action: torch.Tensor):
        # Use the native DirectRLEnv step path and skip the inherited per-step
        # NumPy/TensorBoard diagnostics, which are not used for this task.
        return DirectRLEnv.step(self, action)

    def close(self):
        """Close optional task logs and release simulation resources."""
        try:
            writer = getattr(self, "writer1", None)
            self.writer1 = None
            if writer is not None:
                writer.close()
        finally:
            try:
                self.torque_writer = None
                torque_log_file = getattr(self, "torque_log_file", None)
                self.torque_log_file = None
                if torque_log_file is not None:
                    torque_log_file.close()
            finally:
                # The AMP parent assumes writer1 is active. This task disables
                # it and uses the skrl writer, so call native cleanup directly.
                DirectRLEnv.close(self)

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        self.actions[env_ids] = 0.0
        self.assistance_torque[env_ids] = 0.0
        self.human_target[env_ids] = self.robot.data.joint_pos[env_ids]
        self.robot.set_joint_position_target(self.human_target[env_ids], env_ids=env_ids)
        self.robot.set_joint_effort_target(torch.zeros_like(self.human_target[env_ids]), env_ids=env_ids)
        if not self.cfg.explicit_exoskeleton:
            return

        # Human joints were teleported by the reference reset. Refresh link
        # kinematics before aligning each independent exoskeleton articulation.
        self.sim.physics_sim_view.update_articulations_kinematic()
        for index, (side, exo) in enumerate(self.exo_robots.items()):
            exo.reset(env_ids)
            femur_index, relative_pos, relative_quat = self.exo_attachment_frames[side]
            human_pos = self.robot.data.body_pos_w[env_ids, femur_index]
            human_quat = self.robot.data.body_quat_w[env_ids, femur_index]
            root_pos = human_pos + quat_apply(human_quat, relative_pos.expand(len(env_ids), -1))
            root_quat = quat_mul(human_quat, relative_quat.expand(len(env_ids), -1))
            root_com_pos = root_pos + quat_apply(root_quat, exo.data.body_com_pos_b[env_ids, 0])
            human_com_pos = self.robot.data.body_com_pos_w[env_ids, femur_index]
            human_velocity = self.robot.data.body_com_vel_w[env_ids, femur_index]
            angular_velocity = human_velocity[:, 3:]
            linear_velocity = human_velocity[:, :3] + torch.linalg.cross(
                angular_velocity, root_com_pos - human_com_pos, dim=-1
            )
            exo.write_root_link_pose_to_sim(torch.cat((root_pos, root_quat), dim=-1), env_ids=env_ids)
            exo.write_root_com_velocity_to_sim(
                torch.cat((linear_velocity, angular_velocity), dim=-1), env_ids=env_ids
            )
            knee_index = self.knee_joint_indices[index : index + 1]
            exo.write_joint_state_to_sim(
                self.robot.data.joint_pos[env_ids[:, None], knee_index],
                self.robot.data.joint_vel[env_ids[:, None], knee_index],
                env_ids=env_ids,
            )
            exo.set_joint_effort_target(torch.zeros((len(env_ids), 1), device=self.device), env_ids=env_ids)


@torch.jit.script
def compute_reward(
    human_target: torch.Tensor,
    joint_positions: torch.Tensor,
    joint_velocities: torch.Tensor,
    human_kp: torch.Tensor,
    human_kd: torch.Tensor,
    human_torque_limits: torch.Tensor,
    power_joint_scale: torch.Tensor,
    power_reward_scale: float,
    power_reward_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute multi-power-style human power reward from estimated human PD torque."""
    human_pd_torque = human_kp * (human_target - joint_positions) - human_kd * joint_velocities
    human_pd_torque = torch.maximum(torch.minimum(human_pd_torque, human_torque_limits), -human_torque_limits)
    joint_power = human_pd_torque * joint_velocities
    power_cost = 1.2 * torch.clamp_min(joint_power, 0.0) + 0.25 * torch.clamp_min(-joint_power, 0.0)
    human_power = torch.sum(power_joint_scale.unsqueeze(0) * power_cost, dim=-1)
    reward_power = power_reward_weight / (human_power / power_reward_scale + 1.0)
    return reward_power, human_power
