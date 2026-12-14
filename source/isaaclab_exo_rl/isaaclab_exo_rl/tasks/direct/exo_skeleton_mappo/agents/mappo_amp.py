# Copyright (c) 2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import gymnasium
import torch
import torch.nn as nn
import torch.nn.functional as F

from skrl.memories.torch import Memory
from skrl.multi_agents.torch import MultiAgent
from skrl.multi_agents.torch.mappo import MAPPO
from skrl.resources.preprocessors.torch import RunningStandardScaler


class MAPPOAMP(MAPPO):
    """MAPPO with two decentralized actors and one shared AMP discriminator."""

    def __init__(
        self,
        *,
        amp_observation_space: Union[int, Sequence[int], gymnasium.Space],
        motion_dataset: Memory,
        reply_buffer: Memory,
        collect_reference_motions: Callable[[int], torch.Tensor],
        amp_cfg: Mapping[str, Any],
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.amp_observation_size = int(
            amp_observation_space.shape[0]
            if isinstance(amp_observation_space, gymnasium.Space)
            else math.prod(amp_observation_space)
            if isinstance(amp_observation_space, Sequence)
            else amp_observation_space
        )
        self.motion_dataset = motion_dataset
        self.reply_buffer = reply_buffer
        self.collect_reference_motions = collect_reference_motions

        amp_cfg = dict(amp_cfg)
        hidden_sizes = tuple(amp_cfg.get("hidden_sizes", (1024, 512)))
        layers: list[nn.Module] = []
        input_size = self.amp_observation_size
        for hidden_size in hidden_sizes:
            layers.extend((nn.Linear(input_size, hidden_size), nn.ReLU()))
            input_size = hidden_size
        layers.append(nn.Linear(input_size, 1))
        self.discriminator = nn.Sequential(*layers).to(self.device)
        preprocessor_kwargs = dict(amp_cfg.get("state_preprocessor_kwargs", {}))
        preprocessor_kwargs.pop("size", None)
        preprocessor_kwargs.pop("device", None)
        self.amp_state_preprocessor = RunningStandardScaler(
            size=self.amp_observation_size,
            device=self.device,
            **preprocessor_kwargs,
        )
        self.amp_optimizer = torch.optim.Adam(
            self.discriminator.parameters(), lr=float(amp_cfg.get("learning_rate", 1e-5))
        )

        # Task and smoothness terms are assembled by the environment per role.
        # AMP is human-only; the exoskeleton remains plain PPO.
        self._human_task_reward_weight = float(amp_cfg.get("human_task_reward_weight", 0.5))
        self._human_style_reward_weight = float(amp_cfg.get("human_style_reward_weight", 0.5))
        self._discriminator_reward_scale = float(amp_cfg.get("reward_scale", 2.0))
        self._discriminator_loss_scale = float(amp_cfg.get("loss_scale", 5.0))
        self._discriminator_logit_regularization_scale = float(amp_cfg.get("logit_regularization_scale", 0.05))
        self._discriminator_gradient_penalty_scale = float(amp_cfg.get("gradient_penalty_scale", 5.0))
        self._discriminator_weight_decay_scale = float(amp_cfg.get("weight_decay_scale", 1e-4))
        self._discriminator_batch_size = int(amp_cfg.get("batch_size", 4096))
        self._discriminator_grad_norm_clip = float(amp_cfg.get("grad_norm_clip", 1.0))
        self._reference_refresh_size = int(amp_cfg.get("reference_refresh_size", 512))

        self.motion_dataset.create_tensor("states", size=self.amp_observation_size, dtype=torch.float32)
        self.reply_buffer.create_tensor("states", size=self.amp_observation_size, dtype=torch.float32)
        self._initialize_reference_dataset(self.motion_dataset.memory_size)

        # Store the shared discriminator once in the human agent's checkpoint.
        self.checkpoint_modules["human"]["discriminator"] = self.discriminator
        self.checkpoint_modules["human"]["amp_state_preprocessor"] = self.amp_state_preprocessor
        self.checkpoint_modules["human"]["amp_optimizer"] = self.amp_optimizer

    def initialize_from_human_checkpoint(self, checkpoint: str) -> None:
        """Continue the learned style model while starting two new actor/critics.

        Only the AMP network/scaler and residual actor's observation scaler are
        transferred. The old optimizer and 55-input value network do not fit
        the new two-agent optimization and centralized state.
        """
        state = torch.load(checkpoint, map_location=self.device, weights_only=True)
        discriminator = {
            name.removeprefix("net_container."): value
            for name, value in state["discriminator"].items()
        }
        self.discriminator.load_state_dict(discriminator, strict=True)
        self.amp_state_preprocessor.load_state_dict(state["amp_state_preprocessor"], strict=True)
        self._state_preprocessor["human"].load_state_dict(state["state_preprocessor"], strict=True)

    def load(self, path: str) -> None:
        # Stock MultiAgent.load only warns and continues when agent roles are
        # missing. A human AMP checkpoint must never silently become a fresh
        # two-agent run when it was intended as a resume checkpoint.
        state = torch.load(path, map_location="cpu", weights_only=True)
        for uid in self.possible_agents:
            if not isinstance(state, dict) or not isinstance(state.get(uid), dict):
                raise ValueError(
                    "--checkpoint must be a two-agent MAPPO+AMP checkpoint with human/exo roles. "
                    "Use --human_checkpoint for the frozen human AMP baseline."
                )
            missing = self.checkpoint_modules[uid].keys() - state[uid].keys()
            if missing:
                raise ValueError(f"Incomplete MAPPO+AMP checkpoint for {uid}: missing {sorted(missing)}.")
        del state
        super().load(path)

    def _initialize_reference_dataset(self, dataset_size: int) -> None:
        batch_size = min(4096, dataset_size)
        remaining = dataset_size
        while remaining:
            count = min(batch_size, remaining)
            samples = self.collect_reference_motions(count).to(device=self.device, dtype=torch.float32)
            self.motion_dataset.add_samples(states=samples)
            remaining -= count

    def init(self, trainer_cfg: Optional[Mapping[str, Any]] = None) -> None:
        super().init(trainer_cfg=trainer_cfg)
        for uid in self.possible_agents:
            self.memories[uid].create_tensor(name="next_values", size=1, dtype=torch.float32)
        self.memories["human"].create_tensor(
            name="amp_states", size=self.amp_observation_size, dtype=torch.float32
        )

    def set_mode(self, mode: str) -> None:
        super().set_mode(mode)
        self.discriminator.train(mode == "train")

    def record_transition(
        self,
        states: Mapping[str, torch.Tensor],
        actions: Mapping[str, torch.Tensor],
        rewards: Mapping[str, torch.Tensor],
        next_states: Mapping[str, torch.Tensor],
        terminated: Mapping[str, torch.Tensor],
        truncated: Mapping[str, torch.Tensor],
        infos: Mapping[str, Any],
        timestep: int,
        timesteps: int,
    ) -> None:
        shared_states = infos["shared_states"]
        shared_next_states = infos["shared_next_states"]
        amp_states = infos["amp_obs"]

        # Keep episode logging on the per-agent mean rather than double-counting team reward.
        logging_rewards = {uid: rewards[uid] / self.num_agents for uid in self.possible_agents}
        MultiAgent.record_transition(
            self,
            states,
            actions,
            logging_rewards,
            next_states,
            terminated,
            truncated,
            infos,
            timestep,
            timesteps,
        )

        for uid in self.possible_agents:
            reward = rewards[uid]
            if self._rewards_shaper is not None:
                reward = self._rewards_shaper(reward, timestep, timesteps)

            with torch.no_grad():
                shared_state = self._shared_state_preprocessor[uid](shared_states)
                next_shared_state = self._shared_state_preprocessor[uid](shared_next_states)
                values, _, _ = self.values[uid].act({"states": shared_state}, role="value")
                next_values, _, _ = self.values[uid].act({"states": next_shared_state}, role="value")
                values = self._value_preprocessor[uid](values, inverse=True)
                next_values = self._value_preprocessor[uid](next_values, inverse=True)

            samples = {
                "states": states[uid],
                "actions": actions[uid],
                "rewards": reward,
                "terminated": terminated[uid],
                "truncated": truncated[uid],
                "log_prob": self._current_log_prob[uid],
                "values": values,
                "next_values": next_values,
                "shared_states": shared_states,
            }
            if uid == "human":
                samples["amp_states"] = amp_states
            self.memories[uid].add_samples(**samples)

    @staticmethod
    def _compute_gae(
        rewards: torch.Tensor,
        values: torch.Tensor,
        next_values: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        discount_factor: float,
        lambda_coefficient: float,
        time_limit_bootstrap: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dones = terminated | truncated
        advantages = torch.zeros_like(rewards)
        gae = torch.zeros_like(rewards[0])
        for index in reversed(range(rewards.shape[0])):
            bootstrap_mask = (~terminated[index]) if time_limit_bootstrap else (~dones[index])
            continuation_mask = ~dones[index]
            delta = rewards[index] + discount_factor * bootstrap_mask * next_values[index] - values[index]
            gae = delta + discount_factor * lambda_coefficient * continuation_mask * gae
            advantages[index] = gae
        returns = advantages + values
        flat_advantages = advantages.reshape(-1, 1)
        flat_advantages = (flat_advantages - flat_advantages.mean()) / (flat_advantages.std() + 1e-8)
        return returns, flat_advantages.view_as(advantages)

    def _style_rewards(self) -> tuple[torch.Tensor, torch.Tensor]:
        amp_states = self.memories["human"].get_tensor_by_name("amp_states")
        with torch.no_grad():
            normalized = self.amp_state_preprocessor(amp_states)
            logits = self.discriminator(normalized)
            probabilities = torch.sigmoid(logits)
            rewards = -torch.log(torch.clamp(1.0 - probabilities, min=1e-4))
            rewards *= self._discriminator_reward_scale
        return rewards, amp_states.reshape(-1, self.amp_observation_size)

    @staticmethod
    def _append_memory(memory: Memory, samples: torch.Tensor) -> None:
        # Keep each skrl write within the current contiguous segment. Its memory
        # implementation handles a single wrap, but does not update indices
        # correctly when an unfilled buffer overflows in one add_samples call.
        start = 0
        while start < samples.shape[0]:
            remaining = memory.memory_size - memory.memory_index
            count = min(remaining, samples.shape[0] - start)
            memory.add_samples(states=samples[start : start + count])
            start += count

    def _update_discriminator(self, current_amp_states: torch.Tensor) -> float:
        refresh = self.collect_reference_motions(self._reference_refresh_size).to(self.device, dtype=torch.float32)
        self._append_memory(self.motion_dataset, refresh)

        count = current_amp_states.shape[0]
        mini_batches = min(self._mini_batches["human"], count)
        indices = torch.randperm(count, device=self.device).tensor_split(mini_batches)
        current_batches = [current_amp_states[index][:self._discriminator_batch_size] for index in indices]
        reference_batches = self.motion_dataset.sample(names=("states",), batch_size=count, mini_batches=mini_batches)
        replay_batches = (
            self.reply_buffer.sample(names=("states",), batch_size=count, mini_batches=mini_batches)
            if len(self.reply_buffer) else [[current] for current in current_batches]
        )
        losses = []
        for _ in range(self._learning_epochs["human"]):
            for current, (reference,), (replay,) in zip(current_batches, reference_batches, replay_batches):
                current = self.amp_state_preprocessor(current, train=True)
                replay = self.amp_state_preprocessor(replay[:self._discriminator_batch_size], train=True)
                reference = self.amp_state_preprocessor(reference[:self._discriminator_batch_size], train=True)
                reference.requires_grad_(True)

                current_logits = self.discriminator(current)
                replay_logits = self.discriminator(replay)
                reference_logits = self.discriminator(reference)
                fake_logits = torch.cat((current_logits, replay_logits), dim=0)
                discriminator_loss = 0.5 * (
                    F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))
                    + F.binary_cross_entropy_with_logits(reference_logits, torch.ones_like(reference_logits))
                )

                final_linear = next(layer for layer in reversed(self.discriminator) if isinstance(layer, nn.Linear))
                if self._discriminator_logit_regularization_scale:
                    discriminator_loss += (
                        self._discriminator_logit_regularization_scale * final_linear.weight.square().sum()
                    )
                if self._discriminator_gradient_penalty_scale:
                    reference_gradient = torch.autograd.grad(
                        outputs=reference_logits,
                        inputs=reference,
                        grad_outputs=torch.ones_like(reference_logits),
                        create_graph=True,
                        retain_graph=True,
                        only_inputs=True,
                    )[0]
                    discriminator_loss += (
                        self._discriminator_gradient_penalty_scale
                        * reference_gradient.square().sum(-1).mean()
                    )
                if self._discriminator_weight_decay_scale:
                    weights = torch.cat(
                        [layer.weight.flatten() for layer in self.discriminator if isinstance(layer, nn.Linear)]
                    )
                    discriminator_loss += self._discriminator_weight_decay_scale * weights.square().sum()
                discriminator_loss *= self._discriminator_loss_scale

                self.amp_optimizer.zero_grad(set_to_none=True)
                discriminator_loss.backward()
                if self._discriminator_grad_norm_clip:
                    nn.utils.clip_grad_norm_(self.discriminator.parameters(), self._discriminator_grad_norm_clip)
                self.amp_optimizer.step()
                losses.append(discriminator_loss.detach())

        self._append_memory(self.reply_buffer, current_amp_states.detach())
        return torch.stack(losses).mean().item()

    def _update(self, timestep: int, timesteps: int) -> None:
        with torch.no_grad():
            style_rewards, flat_amp_states = self._style_rewards()

        human_uid = "human"
        for uid in self.possible_agents:
            memory = self.memories[uid]
            environment_rewards = memory.get_tensor_by_name("rewards")
            if uid == human_uid:
                # The environment supplies the human task reward. Add AMP only
                # for this role.
                rewards = (
                    self._human_task_reward_weight * environment_rewards
                    + self._human_style_reward_weight * style_rewards
                )
            else:
                # The environment already provides the exoskeleton's role
                # reward (human power, small task shaping and action changes).
                rewards = environment_rewards
            values = memory.get_tensor_by_name("values")
            returns, advantages = self._compute_gae(
                rewards=rewards,
                values=values,
                next_values=memory.get_tensor_by_name("next_values"),
                terminated=memory.get_tensor_by_name("terminated"),
                truncated=memory.get_tensor_by_name("truncated"),
                discount_factor=self._discount_factor[uid],
                lambda_coefficient=self._lambda[uid],
                time_limit_bootstrap=self._time_limit_bootstrap[uid],
            )
            memory.set_tensor_by_name("values", self._value_preprocessor[uid](values, train=True))
            memory.set_tensor_by_name("returns", self._value_preprocessor[uid](returns, train=True))
            memory.set_tensor_by_name("advantages", advantages)

            batches = memory.sample_all(
                names=("states", "shared_states", "actions", "log_prob", "values", "returns", "advantages"),
                mini_batches=self._mini_batches[uid],
            )
            policy_loss_total = 0.0
            value_loss_total = 0.0
            entropy_loss_total = 0.0
            update_count = 0
            policy = self.policies[uid]
            value = self.values[uid]

            for epoch in range(self._learning_epochs[uid]):
                for (
                    sampled_states,
                    sampled_shared,
                    sampled_actions,
                    sampled_log_prob,
                    sampled_values,
                    sampled_returns,
                    sampled_advantages,
                ) in batches:
                    sampled_states = self._state_preprocessor[uid](sampled_states, train=epoch == 0)
                    sampled_shared = self._shared_state_preprocessor[uid](sampled_shared, train=epoch == 0)
                    _, new_log_prob, _ = policy.act(
                        {"states": sampled_states, "taken_actions": sampled_actions}, role="policy"
                    )
                    ratio = torch.exp(new_log_prob - sampled_log_prob)
                    surrogate = sampled_advantages * ratio
                    clipped_surrogate = sampled_advantages * torch.clamp(
                        ratio, 1.0 - self._ratio_clip[uid], 1.0 + self._ratio_clip[uid]
                    )
                    policy_loss = -torch.minimum(surrogate, clipped_surrogate).mean()
                    entropy_loss = (
                        -self._entropy_loss_scale[uid] * policy.get_entropy(role="policy").mean()
                        if self._entropy_loss_scale[uid]
                        else torch.zeros((), device=self.device)
                    )
                    predicted_values, _, _ = value.act({"states": sampled_shared}, role="value")
                    if self._clip_predicted_values[uid]:
                        predicted_values = sampled_values + torch.clamp(
                            predicted_values - sampled_values,
                            -self._value_clip[uid],
                            self._value_clip[uid],
                        )
                    value_loss = self._value_loss_scale[uid] * F.mse_loss(sampled_returns, predicted_values)

                    self.optimizers[uid].zero_grad(set_to_none=True)
                    self.scaler.scale(policy_loss + entropy_loss + value_loss).backward()
                    if self._grad_norm_clip[uid] > 0:
                        self.scaler.unscale_(self.optimizers[uid])
                        nn.utils.clip_grad_norm_(
                            list(policy.parameters()) + list(value.parameters()), self._grad_norm_clip[uid]
                        )
                    self.scaler.step(self.optimizers[uid])
                    self.scaler.update()
                    policy_loss_total += policy_loss.detach().item()
                    value_loss_total += value_loss.detach().item()
                    entropy_loss_total += entropy_loss.detach().item()
                    update_count += 1

            denominator = max(1, update_count)
            self.track_data(f"Loss / Policy loss ({uid})", policy_loss_total / denominator)
            self.track_data(f"Loss / Value loss ({uid})", value_loss_total / denominator)
            if self._entropy_loss_scale[uid]:
                self.track_data(f"Loss / Entropy loss ({uid})", entropy_loss_total / denominator)
            self.track_data(
                f"Policy / Standard deviation ({uid})", policy.distribution(role="policy").stddev.mean().item()
            )

        discriminator_loss = self._update_discriminator(flat_amp_states)
        self.track_data("AMP / Discriminator loss", discriminator_loss)
        self.track_data("AMP / Style reward", style_rewards.mean().item())
        human_environment_rewards = self.memories[human_uid].get_tensor_by_name("rewards")
        exo_environment_rewards = self.memories["exo"].get_tensor_by_name("rewards")
        self.track_data("PPO / Human environment reward", human_environment_rewards.mean().item())
        self.track_data("PPO / Exo environment reward", exo_environment_rewards.mean().item())

