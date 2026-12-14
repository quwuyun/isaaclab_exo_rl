# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Checkpoint initialization helpers for the expanded human-assistance policy."""

from __future__ import annotations

import torch


def initialize_from_human_checkpoint(agent, checkpoint_path: str, action_dim: int = 19) -> None:
    """Load an AMP checkpoint, extending its 17-output policy to ``action_dim``."""
    checkpoint = torch.load(checkpoint_path, map_location=agent.device, weights_only=False)
    modules = getattr(agent, "checkpoint_modules", None)
    if not isinstance(checkpoint, dict) or not isinstance(modules, dict):
        raise TypeError("Expected a skrl checkpoint and an initialized skrl agent")
    if "policy" not in checkpoint or "policy" not in modules:
        raise KeyError("The human checkpoint and current agent must both contain a policy")

    policy_module = modules["policy"]
    old_policy = checkpoint["policy"]
    new_policy = policy_module.state_dict()
    output_weight_keys = [
        key
        for key, old_value in old_policy.items()
        if key in new_policy
        and old_value.ndim == 2
        and old_value.shape[0] == 17
        and new_policy[key].ndim == 2
        and new_policy[key].shape == (action_dim, old_value.shape[1])
    ]
    if len(output_weight_keys) != 1:
        raise ValueError(f"Could not identify a unique 17-to-{action_dim} policy output layer: {output_weight_keys}")
    weight_key = output_weight_keys[0]
    bias_key = weight_key.removesuffix("weight") + "bias"
    if bias_key not in old_policy or bias_key not in new_policy:
        raise KeyError(f"Policy output layer is missing its bias tensor: {bias_key}")
    if old_policy[bias_key].shape != (17,) or new_policy[bias_key].shape != (action_dim,):
        raise ValueError(
            f"Unexpected policy output bias shapes: {old_policy[bias_key].shape}, {new_policy[bias_key].shape}"
        )

    for key, old_value in old_policy.items():
        if key not in new_policy:
            continue
        if key in (weight_key, bias_key):
            continue
        if old_value.shape == new_policy[key].shape:
            new_policy[key].copy_(old_value)
        elif key == "log_std_parameter" and old_value.shape == (17,) and new_policy[key].shape == (action_dim,):
            new_policy[key][:17].copy_(old_value)

    new_policy[weight_key].zero_()
    new_policy[weight_key][:17].copy_(old_policy[weight_key])
    new_policy[bias_key].zero_()
    new_policy[bias_key][:17].copy_(old_policy[bias_key])
    policy_module.load_state_dict(new_policy)

    for name, state in checkpoint.items():
        if name in ("policy", "optimizer") or name not in modules:
            continue
        module = modules[name]
        if hasattr(module, "load_state_dict"):
            module.load_state_dict(state)

    print(
        f"[INFO] Initialized {action_dim}-action assistance policy from {checkpoint_path}; "
        "copied 17 human actions and zero-initialized the added assistance outputs."
    )
