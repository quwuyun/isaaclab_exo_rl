# Copyright (c) 2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch

from isaaclab.utils import DelayBuffer

from .exo_skeleton_mappo_diffstate_env import ExoSkeletonMappoDiffstateEnv
from .exo_skeleton_mappo_diffstate_dr_env_cfg import ExoSkeletonMappoDiffstateDREnvCfg


class ExoSkeletonMappoDiffstateDREnv(ExoSkeletonMappoDiffstateEnv):
    """Diffstate task with per-episode actuator and per-environment contact randomization."""

    cfg: ExoSkeletonMappoDiffstateDREnvCfg

    def __init__(self, cfg: ExoSkeletonMappoDiffstateDREnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        _, delay_max = cfg.exo_delay_steps
        self._exo_delay_buffer = DelayBuffer(delay_max, self.num_envs, self.device)
        self._exo_assistance_gain = torch.ones((self.num_envs, 1), device=self.device)
        self._randomize_contact_materials() 

    # 材质、动静摩擦：每个并行环境只初始随机化一次
    def _randomize_contact_materials(self) -> None:
        """Sample contact friction and restitution once per environment at startup.

        The task uses one shared ground plane, so vary the robot-side contact material
        per environment rather than spawning per-environment floor geometry.
        """
        materials = self.robot.root_physx_view.get_material_properties()
        env_ids = torch.arange(self.num_envs, dtype=torch.long, device="cpu")
        static_min, static_max = self.cfg.ground_static_friction_range
        dynamic_min, dynamic_max = self.cfg.ground_dynamic_friction_range
        elasticity_min, elasticity_max = self.cfg.ground_elasticity_range
        static_friction = torch.empty((self.num_envs, 1), device="cpu").uniform_(static_min, static_max)
        dynamic_friction = torch.empty((self.num_envs, 1), device="cpu").uniform_(dynamic_min, dynamic_max)
        dynamic_friction = torch.minimum(dynamic_friction, static_friction)
        elasticity = torch.empty((self.num_envs, 1), device="cpu").uniform_(elasticity_min, elasticity_max)
        materials[..., 0] = static_friction
        materials[..., 1] = dynamic_friction
        materials[..., 2] = elasticity
        self.robot.root_physx_view.set_material_properties(materials, env_ids)

    def _pre_physics_step(self, actions: dict[str, torch.Tensor]):
        super()._pre_physics_step(actions)
        # 每个step:恒定助力损耗、控制延迟、助力噪声
        self.exo_effort.mul_(self._exo_assistance_gain)
        self.exo_effort = self._exo_delay_buffer.compute(self.exo_effort)
        self.exo_effort = self.exo_effort + self.cfg.exo_torque_noise_std * torch.randn_like(self.exo_effort)
        self.exo_effort.clamp_(-self.cfg.exo_effort_scale, self.cfg.exo_effort_scale)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        observations = super()._get_observations()
        observations["exo"] = add_exo_observation_noise(
            observations["exo"],
            self.cfg.exo_joint_pos_noise_std,
            self.cfg.exo_joint_vel_noise_std,
            self.cfg.exo_foot_pos_noise_std,
            self.cfg.exo_pelvis_orientation_noise_std,
            self.cfg.exo_pelvis_ang_vel_noise_std,
        )
        return observations

    # 每个episode重置一次整体力矩损耗、延迟
    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        gain_min, gain_max = self.cfg.exo_assistance_gain_range
        self._exo_assistance_gain[env_ids] = gain_min + (gain_max - gain_min) * torch.rand(
            (len(env_ids), 1), device=self.device
        )

        delay_min, delay_max = self.cfg.exo_delay_steps
        self._exo_delay_buffer.reset(env_ids)
        delays = torch.randint(
            delay_min, delay_max + 1, (len(env_ids),), dtype=torch.int32, device=self.device
        )
        self._exo_delay_buffer.set_time_lag(delays, batch_ids=env_ids)


@torch.jit.script
def add_exo_observation_noise(
    obs: torch.Tensor,
    joint_pos_std: float,
    joint_vel_std: float,
    foot_pos_std: float,
    pelvis_orientation_std: float,
    pelvis_ang_vel_std: float,
) -> torch.Tensor:
    """Add independent Gaussian noise in the five groups' original units."""
    noise = torch.randn_like(obs)
    noise[:, :14].mul_(joint_pos_std)
    noise[:, 14:28].mul_(joint_vel_std)
    noise[:, 28:34].mul_(foot_pos_std)
    noise[:, 34:40].mul_(pelvis_orientation_std)
    noise[:, 40:43].mul_(pelvis_ang_vel_std)
    return obs + noise
