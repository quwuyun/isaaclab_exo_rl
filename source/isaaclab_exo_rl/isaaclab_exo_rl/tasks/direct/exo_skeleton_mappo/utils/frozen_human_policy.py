# Copyright (c) 2026
# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path

import torch
from torch import nn


class FrozenHumanPolicy(nn.Module):
    """Deterministic mean of a skeleton task's skrl ReLU policy.

    Preserve RunningStandardScaler's checkpoint statistics and default inference
    transform. Output is the original Gaussian mean, before the environment tanh.
    """

    def __init__(
        self, checkpoint: str, device: str | torch.device,
        observation_size: int = 55, action_size: int = 17, agent: str | None = None,
    ):
        super().__init__()
        checkpoint_path = Path(checkpoint).expanduser().resolve()
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if agent is not None:
            state = state[agent]
        policy_state = state["policy"]
        weights = [policy_state[f"net_container.{index}.weight"] for index in (0, 2, 4)]
        self.net = nn.Sequential(
            nn.Linear(observation_size, weights[0].shape[0]), nn.ReLU(),
            nn.Linear(weights[1].shape[1], weights[1].shape[0]), nn.ReLU(),
            nn.Linear(weights[2].shape[1], action_size),
        ).to(device)
        self.net.load_state_dict(
            {name.removeprefix("net_container."): value for name, value in policy_state.items()
             if name != "log_std_parameter"},
            strict=True,
        )
        scaler = state["state_preprocessor"]
        self.register_buffer("running_mean", scaler["running_mean"].float())
        self.register_buffer("running_variance", scaler["running_variance"].float())
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs = torch.clamp(
            (obs - self.running_mean) / (torch.sqrt(self.running_variance) + 1e-8), min=-5.0, max=5.0
        )
        return self.net(obs)
