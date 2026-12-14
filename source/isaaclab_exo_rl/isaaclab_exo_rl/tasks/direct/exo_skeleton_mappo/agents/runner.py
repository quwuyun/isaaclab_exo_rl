# Copyright (c) 2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import copy

import torch
from torch import nn

from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.utils.runner.torch import Runner

from .mappo_amp import MAPPOAMP


class ExoAMPRunner(Runner):
    """Task-local Runner adapter. Stock skrl Runner remains unchanged."""

    def _generate_agent(self, env, cfg, models):
        if cfg.get("agent", {}).get("class", "").lower() != "mappo":
            raise ValueError("The local config must retain agent.class='MAPPO' for centralized critic model sizing.")

        device = env.device
        possible_agents = env.possible_agents
        task_env = env.unwrapped

        # Give both Gaussian actors a zero-mean start; only the frozen base policy
        # supplies the initial human command.
        for uid in possible_agents:
            policy = models[uid]["policy"]
            linear_layers = [layer for layer in policy.modules() if isinstance(layer, nn.Linear)]
            nn.init.zeros_(linear_layers[-1].weight)
            nn.init.zeros_(linear_layers[-1].bias)

        agent_cfg = self._component("mappo_default_config").copy()
        agent_cfg.update(self._process_cfg(copy.deepcopy(cfg["agent"])))
        agent_cfg["state_preprocessor_kwargs"].update(
            {uid: {"size": env.observation_spaces[uid], "device": device} for uid in possible_agents}
        )
        agent_cfg["shared_state_preprocessor_kwargs"].update(
            {uid: {"size": env.state_spaces[uid], "device": device} for uid in possible_agents}
        )
        agent_cfg["value_preprocessor_kwargs"].update({"size": 1, "device": device})

        memory_cfg = self._process_cfg(copy.deepcopy(cfg["memory"]))
        memory_class = self._component(memory_cfg.pop("class"))
        if memory_cfg["memory_size"] < 0:
            memory_cfg["memory_size"] = agent_cfg["rollouts"]
        memories = {
            uid: memory_class(num_envs=env.num_envs, device=device, **memory_cfg) for uid in possible_agents
        }

        def create_amp_memory(section: str):
            memory_cfg = self._process_cfg(copy.deepcopy(cfg[section]))
            memory_class = self._component(memory_cfg.pop("class"))
            return memory_class(num_envs=1, device=device, **memory_cfg)

        amp_cfg = self._process_cfg(copy.deepcopy(cfg["amp"]))
        amp_preprocessor_name = amp_cfg.pop("state_preprocessor", "RunningStandardScaler")
        if amp_preprocessor_name not in ("RunningStandardScaler", RunningStandardScaler):
            raise ValueError(f"Unsupported AMP preprocessor: {amp_preprocessor_name}.")

        return MAPPOAMP(
            possible_agents=possible_agents,
            models=models,
            memories=memories,
            observation_spaces=env.observation_spaces,
            action_spaces=env.action_spaces,
            shared_observation_spaces=env.state_spaces,
            device=device,
            cfg=agent_cfg,
            amp_observation_space=task_env.amp_observation_space,
            motion_dataset=create_amp_memory("motion_dataset"),
            reply_buffer=create_amp_memory("reply_buffer"),
            collect_reference_motions=task_env.collect_reference_motions,
            amp_cfg=amp_cfg,
        )

