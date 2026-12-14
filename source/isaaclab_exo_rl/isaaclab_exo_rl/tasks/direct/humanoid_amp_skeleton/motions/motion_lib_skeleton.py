# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os

import numpy as np
import torch

from .motion_loader_skeleton import MotionLoaderSkeleton


class MotionLibSkeleton:
    """Weighted multi-clip sampler for skeleton17 GMR motions."""

    def __init__(
        self,
        motion_files: list[str],
        motion_weights: list[float],
        device: torch.device | str,
        *,
        mjcf_file: str,
        body_com_offsets: dict[str, torch.Tensor] | None = None,
    ) -> None:
        if not motion_files:
            raise ValueError("At least one motion file is required.")
        if len(motion_files) != len(motion_weights):
            raise ValueError("motion_files and motion_weights must have the same length.")
        if any(not os.path.isfile(path) for path in motion_files):
            missing = [path for path in motion_files if not os.path.isfile(path)]
            raise FileNotFoundError(f"Motion files do not exist: {missing}")

        weights = np.asarray(motion_weights, dtype=np.float64)
        if not np.isfinite(weights).all() or np.any(weights < 0.0) or weights.sum() <= 0.0:
            raise ValueError("Motion weights must be finite, non-negative, and have a positive sum.")
        self.motion_weights = weights / weights.sum()
        self.motion_files = list(motion_files)
        self.device = torch.device(device)
        self.loaders = [
            MotionLoaderSkeleton(
                motion_file=path,
                device=self.device,
                mjcf_file=mjcf_file,
                body_com_offsets=body_com_offsets,
            )
            for path in self.motion_files
        ]

        reference = self.loaders[0]
        for motion_id, loader in enumerate(self.loaders[1:], start=1):
            if loader.dof_names != reference.dof_names:
                raise ValueError(
                    f"Motion {motion_id} has a different DOF order: {loader.dof_names} != {reference.dof_names}"
                )
            if loader.body_names != reference.body_names:
                raise ValueError(
                    f"Motion {motion_id} has a different body order: {loader.body_names} != {reference.body_names}"
                )

        self.dof_names = reference.dof_names
        self.body_names = reference.body_names
        self.motion_lengths = np.asarray([loader.duration for loader in self.loaders], dtype=np.float64)

    @property
    def num_motions(self) -> int:
        return len(self.loaders)

    def sample_motions(self, num_samples: int) -> np.ndarray:
        """Sample clip IDs with replacement according to the configured weights."""
        if num_samples < 0:
            raise ValueError("num_samples must be non-negative.")
        return np.random.choice(self.num_motions, size=num_samples, p=self.motion_weights).astype(np.int64)

    def sample_reset_motion(self, num_samples: int, weights: list[float] | None = None) -> np.ndarray:
        """Sample reset clip IDs using separate weights; None uses the original distribution."""
        if weights is None:
            return self.sample_motions(num_samples)
        if num_samples < 0:
            raise ValueError("num_samples must be non-negative.")
        probabilities = np.asarray(weights, dtype=np.float64)
        if (
            probabilities.shape != (self.num_motions,)
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0.0)
            or probabilities.sum() <= 0.0
        ):
            raise ValueError(
                "Reset weights must match the motion count, be finite and non-negative, and have a positive sum."
            )
        probabilities = probabilities / probabilities.sum()
        return np.random.choice(self.num_motions, size=num_samples, p=probabilities).astype(np.int64)

    def sample_times(self, motion_ids: np.ndarray | torch.Tensor, truncate_time: float = 0.0) -> np.ndarray:
        """Sample a time for each clip ID, optionally avoiding its final seconds."""
        ids = self._as_numpy_ids(motion_ids)
        if np.any(ids >= self.num_motions):
            raise ValueError("motion_ids contain an unknown motion index.")
        if not np.isfinite(truncate_time) or truncate_time < 0.0:
            raise ValueError("truncate_time must be finite and non-negative.")
        lengths = self.motion_lengths[ids] - truncate_time
        if np.any(lengths < 0.0):
            raise ValueError("truncate_time is longer than at least one selected motion.")
        return np.random.uniform(0.0, 1.0, size=len(ids)) * lengths

    def sample(
        self,
        motion_ids: np.ndarray | torch.Tensor,
        times: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample each (clip ID, time) pair and preserve the input batch order."""
        ids = self._as_numpy_ids(motion_ids)
        if np.any(ids >= self.num_motions):
            raise ValueError("motion_ids contain an unknown motion index.")
        times = np.asarray(times, dtype=np.float64)
        if times.shape != ids.shape or not np.isfinite(times).all():
            raise ValueError(f"times must be finite with shape {ids.shape}; got {times.shape}.")
        if ids.size == 0:
            raise ValueError("Cannot sample an empty batch.")

        outputs: list[torch.Tensor] | None = None
        for motion_id in np.unique(ids):
            indexes = np.flatnonzero(ids == motion_id)
            sampled = self.loaders[int(motion_id)].sample(num_samples=len(indexes), times=times[indexes])
            if outputs is None:
                outputs = [
                    torch.empty(
                        (len(ids), *value.shape[1:]),
                        dtype=value.dtype,
                        device=value.device,
                    )
                    for value in sampled
                ]
            index_tensor = torch.as_tensor(indexes, dtype=torch.long, device=self.device)
            for output, value in zip(outputs, sampled):
                output.index_copy_(0, index_tensor, value)
        assert outputs is not None
        return tuple(outputs)  # type: ignore[return-value]

    def get_dof_index(self, dof_names: list[str]) -> list[int]:
        return self.loaders[0].get_dof_index(dof_names)

    def get_body_index(self, body_names: list[str]) -> list[int]:
        return self.loaders[0].get_body_index(body_names)

    @staticmethod
    def _as_numpy_ids(motion_ids: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(motion_ids, torch.Tensor):
            motion_ids = motion_ids.detach().cpu().numpy()
        ids = np.asarray(motion_ids, dtype=np.int64)
        if ids.ndim != 1:
            raise ValueError(f"motion_ids must be one-dimensional; got shape {ids.shape}.")
        if np.any(ids < 0):
            raise ValueError("motion_ids cannot be negative.")
        return ids
