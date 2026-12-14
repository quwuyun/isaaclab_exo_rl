# Copyright (c) 2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch

from .humanoid_amp_skeleton_multi_env import HumanoidAmpSkeletonMultiEnv
from .humanoid_amp_skeleton_multi_power_env_cfg import HumanoidAmpSkeletonMultiPowerEnvCfg


class HumanoidAmpSkeletonMultiPowerEnv(HumanoidAmpSkeletonMultiEnv):
    """Add human power efficiency and a penalty for large action changes."""

    cfg: HumanoidAmpSkeletonMultiPowerEnvCfg

    def __init__(self, cfg: HumanoidAmpSkeletonMultiPowerEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._setup_power_reward()
        if not (0.0 <= self.cfg.action_rate_threshold <= 2.0):
            raise ValueError("Action change threshold must be between 0 and 2.")
        if self.cfg.action_rate_weight < 0.0:
            raise ValueError("Action change penalty weight must be non-negative.")
        self.previous_actions = torch.zeros_like(self.robot.data.joint_pos)

    def _setup_power_reward(self) -> None:
        """Align power weights with the articulation's actual 17-DOF order."""
        if self.cfg.power_reward_weight < 0.0:
            raise ValueError("Power reward weight must be non-negative.")
        if self.cfg.power_reward_scale <= 0.0:
            raise ValueError("Power reward scale must be positive.")
        weights = [
            self.cfg.power_joint_weights[name[:-2] if name.endswith(("_r", "_l")) else name]
            for name in self.robot.data.joint_names
        ]
        if any(weight < 0.0 for weight in weights):
            raise ValueError("Joint power weights must be non-negative.")
        self.power_joint_scale = torch.tensor(weights, dtype=torch.float32, device=self.device)

    def _get_human_torques(self) -> torch.Tensor:
        return self.robot.data.applied_torque

    def _get_rewards(self) -> torch.Tensor:
        tracking_reward = super()._get_rewards()
        power_reward, power_components = compute_power_reward(
            self._get_human_torques(),
            self.robot.data.joint_vel,
            self.power_joint_scale,
            self.cfg.power_reward_scale,
            self.cfg.power_reward_weight,
        )
        action_rate_reward = compute_action_rate_reward(
            self.actions,
            self.previous_actions,
            self.cfg.action_rate_threshold,
            self.cfg.action_rate_weight,
        )
        # The first step after reset has no previous action in the same episode.
        action_rate_reward = torch.where(self.episode_length_buf > 1, action_rate_reward, 0.0)
        self.previous_actions.copy_(self.actions)
        self.reward_components["reward_power"] = power_reward.detach()
        self.reward_components["human_power"] = power_components["human_power"].detach()
        self.reward_components["reward_action_rate"] = action_rate_reward.detach()
        self.extras["log"].update({
            "reward-power/step": self.reward_components["reward_power"].mean(),
            "task/human_power/step": self.reward_components["human_power"].mean(),
            "reward-action_rate/step": self.reward_components["reward_action_rate"].mean(),
        })
        reward = tracking_reward + power_reward + action_rate_reward
        return reward


@torch.jit.script
def compute_power_reward(
    human_pd_torques: torch.Tensor,
    joint_vels: torch.Tensor,
    power_joint_scale: torch.Tensor,
    power_reward_scale: float,
    power_reward_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Weight positive/negative mechanical power by 1.2/0.25, then all 17 DOFs.

    Joint power is torque (Nm) times angular velocity (rad/s). Human torques
    must exclude external assistance when this helper is reused by exo.
    """
    joint_power = human_pd_torques * joint_vels
    power_cost = 1.2 * torch.clamp_min(joint_power, 0.0) + 0.25 * torch.clamp_min(-joint_power, 0.0)
    total_power = torch.sum(power_joint_scale.unsqueeze(0) * power_cost, dim=-1)
    reward_power = power_reward_weight * 1.0 / (total_power / power_reward_scale + 1.0)
    return reward_power, {"human_power": total_power}


@torch.jit.script
def compute_action_rate_reward(
    actions: torch.Tensor,
    previous_actions: torch.Tensor,
    action_rate_threshold: float,
    action_rate_weight: float,
) -> torch.Tensor:
    """Penalize only excessive per-step changes of the applied, tanh-bounded actions."""
    excess = torch.clamp_min(torch.abs(actions - previous_actions) - action_rate_threshold, 0.0)
    return -action_rate_weight * torch.mean(torch.square(excess), dim=-1)
