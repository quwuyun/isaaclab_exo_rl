# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Standalone MimicKit Humanoid28 loader with the six-tensor AMP interface.

This loader accepts ``frames/fps/loop_mode`` PKLs, not arbitrary robot/GMR
pickles. It converts to target AMP arrays once in memory, without writing an
NPZ or launching Isaac Sim. Poses and velocities share one target-skeleton FK,
including at fractional sample times. The original NPZ loader is untouched.
"""

from __future__ import annotations

import importlib.util
import operator
import pickle
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

def _converter():
    """Import the shared standalone converter without importing Isaac task packages."""
    name = "_humanoid_amp_mimickit_converter"
    if name not in sys.modules:
        path = Path(__file__).with_name("convert_mimickit_pkl.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


def _quat_conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def _quat_multiply(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw), dim=-1)


def _quat_apply(q, v):
    twice_cross = 2.0 * torch.linalg.cross(q[..., 1:], v, dim=-1)
    return v + q[..., :1] * twice_cross + torch.linalg.cross(q[..., 1:], twice_cross, dim=-1)


def _expmap_to_quat(vector):
    angle = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    # sinc(x) = sin(pi*x)/(pi*x), including its limit at zero.
    scale = 0.5 * torch.sinc(angle / (2.0 * torch.pi))
    return torch.nn.functional.normalize(torch.cat((torch.cos(0.5 * angle), vector * scale), dim=-1), dim=-1)


def _quat_to_expmap(q):
    q = torch.nn.functional.normalize(q, dim=-1)
    q = torch.where(q[..., :1] < 0, -q, q)
    norm = torch.linalg.vector_norm(q[..., 1:], dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(norm, q[..., :1].clamp_min(0.0))
    scale = torch.where(norm > 1e-7, angle / norm.clamp_min(1e-12), torch.full_like(norm, 2.0))
    return q[..., 1:] * scale


class MotionLoaderPKL:
    """Load one supported MimicKit clip as target Humanoid28 AMP observations.

    ``reference_npz`` is a known-good target skeleton reference, not the motion
    being played. ``fixed_neck=True`` explicitly fixes all three neck channels
    to zero throughout the clip. ``fps=None`` keeps the source rate; other
    rates must divide it by a positive integer. ``loop_mode=1`` wraps time and
    accumulates the clip's horizontal root displacement, including for negative
    history times, as MimicKit does. The reference
    NPZ supplies geometry only; its MotionLoader implementation is not imported.
    Spherical joints use shortest-arc SLERP, hinges and pelvis translation use
    linear interpolation. Velocities use the containing forward interval, as
    MimicKit does, with the last interval reused at the final frame.

    ``body_com_offsets`` maps target body names to local link-to-COM positions.
    When supplied from the articulation, returned linear velocities describe
    COMs, matching the existing environment's observation and reset interfaces.
    Positions and rotations always describe link frames. Without offsets,
    linear velocities describe link origins (standalone kinematic inspection).
    """

    def __init__(
        self,
        motion_file: str,
        device: torch.device | str = "cpu",
        *,
        reference_npz: str | Path | None = None,
        fixed_neck: bool = False,
        fps: float | None = None,
        body_com_offsets: Mapping | None = None,
    ) -> None:
        path = Path(motion_file).expanduser().resolve()
        with path.open("rb") as stream:
            source = pickle.load(stream)
        if not isinstance(source, Mapping) or not {"frames", "fps", "loop_mode"} <= source.keys():
            raise ValueError(
                "Unsupported PKL schema: expected MimicKit Humanoid28 frames/fps/loop_mode "
                "with frames shaped (N, 34). GMR root_pos/root_rot/dof_pos files need a "
                "model-specific adapter; changing the suffix does not convert their data."
            )
        reference = (
            Path(reference_npz).expanduser().resolve()
            if reference_npz is not None else Path(__file__).with_name("humanoid_walk.npz")
        )
        converter = _converter()
        arrays = converter.convert_data(
            source, reference, float(source["fps"]) if fps is None else fps, fixed_neck=fixed_neck
        )
        self.device = torch.device(device)
        self.motion_file = str(path)
        self.reference_npz = str(reference)
        self.loop_mode = int(source["loop_mode"])
        self.fixed_neck = fixed_neck
        self.body_velocity_frame = "link" if body_com_offsets is None else "com"
        self.fps = float(arrays["fps"])
        self._dof_names = arrays["dof_names"].tolist()
        self._body_names = arrays["body_names"].tolist()
        self._body_com_offsets = None
        if body_com_offsets is not None:
            if not isinstance(body_com_offsets, Mapping):
                raise ValueError("Target body COM offsets must be a mapping from body names to local 3-vectors")
            missing = [name for name in self._body_names if name not in body_com_offsets]
            if missing:
                raise ValueError(f"Missing target body COM offsets: {missing}")
            unknown = set(body_com_offsets) - set(self._body_names)
            if unknown:
                raise ValueError(f"Unknown target bodies in COM offsets: {sorted(unknown)}")
            offsets = []
            for name in self._body_names:
                offset = torch.as_tensor(body_com_offsets[name], dtype=torch.float32, device=self.device)
                if offset.shape != (3,) or not torch.isfinite(offset).all():
                    raise ValueError(f"Target body COM offset for {name} must be a finite local 3-vector")
                offsets.append(offset)
            self._body_com_offsets = torch.stack(offsets).clone()
        for name in (
            "dof_positions", "dof_velocities", "body_positions", "body_rotations",
            "body_linear_velocities", "body_angular_velocities",
        ):
            setattr(self, name, torch.tensor(arrays[name], dtype=torch.float32, device=device))
        self.dt = 1.0 / self.fps
        self.num_frames = len(arrays["dof_positions"])
        self.duration = self.dt * (self.num_frames - 1)
        self._parents = converter.PARENTS
        self._source_body_names = converter.MIMIC_BODY_NAMES
        self._body_order = torch.tensor(
            [self._source_body_names.index(name) for name in self._body_names], device=self.device
        )
        self._offsets = torch.tensor(
            converter.load_target_local_translations(reference, self._body_names),
            dtype=torch.float32, device=self.device,
        )
        self._joints = []
        for body, spec in enumerate(converter.BODY_JOINTS):
            if spec is None:
                continue
            name, kind = spec
            indices = self.get_dof_index([f"{name}_{axis}" for axis in "xyz"] if kind == "spherical" else [name])
            self._joints.append((body, kind, indices))
            if kind != "spherical":
                # Limited hinges follow their scalar path, not a wrapped angle.
                column = indices[0]
                self.dof_velocities[:-1, column] = torch.diff(self.dof_positions[:, column]) / self.dt
                self.dof_velocities[-1, column] = self.dof_velocities[-2, column]
        pelvis = self.get_body_index(["pelvis"])[0]
        self._root_positions = self.body_positions[:, pelvis].clone()
        self._root_rotations = self.body_rotations[:, pelvis].clone()
        self._wrap_delta = self._root_positions[-1] - self._root_positions[0]
        self._wrap_delta[2] = 0.0
        self._joint_rotations = self._rotations_from_dofs(self.dof_positions)
        self._joint_angular_velocities = self._angular_velocities_from_dofs(self.dof_velocities)
        root_linear = torch.diff(self._root_positions, dim=0) / self.dt
        root_angular = _quat_to_expmap(_quat_multiply(
            self._root_rotations[1:], _quat_conjugate(self._root_rotations[:-1])
        )) / self.dt
        self._root_linear_velocities = torch.cat((root_linear, root_linear[-1:]), dim=0)
        self._root_angular_velocities = torch.cat((root_angular, root_angular[-1:]), dim=0)
        # Raw poses keep the validated converter values. Link velocities are
        # computed on the same skeleton, rather than differencing each link.
        _, _, self.body_linear_velocities, self.body_angular_velocities = self._forward_kinematics(
            self._root_positions, self._root_rotations, self._joint_rotations,
            self._root_linear_velocities, self._root_angular_velocities, self._joint_angular_velocities,
        )
        self.body_linear_velocities = self._output_linear_velocities(
            self.body_rotations, self.body_linear_velocities, self.body_angular_velocities
        )
        print(
            f"PKL motion loaded ({path}): {self.num_frames} frames, {self.fps:g} Hz, "
            f"{self.duration:g} sec; target reference={reference}"
        )
        print(f"MimicKit -> Humanoid28 in memory; loop_mode={self.loop_mode} (0=clamp, 1=wrap).")
        print(f"Sampling local joint rotations -> target FK; world linear velocities refer to {self.body_velocity_frame}.")
        if fixed_neck:
            print("Neck x/y/z fixed to zero for the entire clip (--fixed-neck / motion_fixed_neck).")

    @property
    def dof_names(self) -> list[str]:
        return self._dof_names

    @property
    def body_names(self) -> list[str]:
        return self._body_names

    @property
    def num_dofs(self) -> int:
        return len(self._dof_names)

    @property
    def num_bodies(self) -> int:
        return len(self._body_names)

    def get_dof_index(self, names: list[str]) -> list[int]:
        return self._name_indices(names, self._dof_names, "DOF")

    def get_body_index(self, names: list[str]) -> list[int]:
        return self._name_indices(names, self._body_names, "body")

    @staticmethod
    def _name_indices(requested, available, label):
        missing = [name for name in requested if name not in available]
        if missing:
            raise ValueError(f"Unknown {label} names {missing}; available={available}")
        return [available.index(name) for name in requested]

    def _rotations_from_dofs(self, positions):
        rotations = positions.new_zeros((len(positions), self.num_bodies, 4))
        rotations[..., 0] = 1.0
        for body, kind, indices in self._joints:
            if kind == "spherical":
                vector = positions[:, indices]
            else:
                vector = positions.new_zeros((len(positions), 3))
                vector[:, 1] = positions[:, indices[0]]  # Target elbows/knees rotate about local Y.
            rotations[:, body] = _expmap_to_quat(vector)
        return rotations

    def _angular_velocities_from_dofs(self, velocities):
        angular = velocities.new_zeros((len(velocities), self.num_bodies, 3))
        for body, kind, indices in self._joints:
            if kind == "spherical":
                angular[:, body] = velocities[:, indices]
            else:
                angular[:, body, 1] = velocities[:, indices[0]]
        return angular

    def _forward_kinematics(self, root_pos, root_rot, joint_rot, root_linear, root_angular, joint_angular):
        """Propagate world link poses/velocities from the pelvis through target joints.

        Relative angular velocity is expressed in each child joint frame. The
        current Humanoid28 joint-frame orientations are identity. Re-rooting
        the simulator at torso does not reverse the authored abdomen rotation.
        """
        positions, rotations = [root_pos], [root_rot]
        linear, angular = [root_linear], [root_angular]
        for body in range(1, self.num_bodies):
            parent = self._parents[body]
            offset = _quat_apply(rotations[parent], self._offsets[body].expand_as(root_pos))
            rotation = torch.nn.functional.normalize(_quat_multiply(rotations[parent], joint_rot[:, body]), dim=-1)
            positions.append(positions[parent] + offset)
            rotations.append(rotation)
            linear.append(linear[parent] + torch.linalg.cross(angular[parent], offset, dim=-1))
            angular.append(angular[parent] + _quat_apply(rotation, joint_angular[:, body]))
        return tuple(torch.stack(values, dim=1)[:, self._body_order] for values in (positions, rotations, linear, angular))

    def _resolve_times(self, times):
        """Resolve source loop semantics without changing the caller's timestamps."""
        times = np.atleast_1d(np.asarray(times, dtype=np.float64))
        if times.ndim != 1 or not np.isfinite(times).all():
            raise ValueError("Sample times must be a finite scalar or one-dimensional array")
        if self.loop_mode == 1:
            phase = times / self.duration
            nearest = np.rint(phase)
            phase = np.where(np.abs(phase - nearest) <= 1e-12, nearest, phase)
            cycles = np.floor(phase)
            local_times = (phase - cycles) * self.duration
        else:
            local_times = np.clip(times, 0.0, self.duration)
            cycles = np.zeros_like(times)
        return times, local_times, cycles

    def _compute_frame_blend(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _, local_times, _ = self._resolve_times(times)
        frame = np.clip(local_times / self.dt, 0.0, self.num_frames - 1)
        nearest = np.rint(frame)
        frame = np.where(np.abs(frame - nearest) <= 1e-10, nearest, frame)
        index_0 = np.floor(frame).astype(np.int64)
        index_1 = np.minimum(index_0 + 1, self.num_frames - 1)
        return index_0, index_1, frame - index_0

    def _output_linear_velocities(self, rotations, link_linear, angular):
        if self._body_com_offsets is None:
            return link_linear
        world_offset = _quat_apply(rotations, self._body_com_offsets.expand_as(link_linear))
        return link_linear + torch.linalg.cross(angular, world_offset, dim=-1)

    def _slerp(self, q0, *, q1=None, blend=None, start=None, end=None):
        """Normalized shortest-arc SLERP, including identical/antipodal endpoints."""
        if start is not None and end is not None:
            q0, q1 = q0[start], q0[end]
        q0 = torch.nn.functional.normalize(q0, dim=-1)
        q1 = torch.nn.functional.normalize(q1, dim=-1)
        dot = torch.sum(q0 * q1, dim=-1, keepdim=True)
        q1 = torch.where(dot < 0, -q1, q1)
        dot = torch.abs(dot).clamp(0.0, 1.0)
        weight = blend.reshape((-1,) + (1,) * (q0.ndim - 1))
        theta = torch.acos(dot)
        # sinc retains true SLERP and its zero-angle limit in one expression.
        denominator = torch.sinc(theta / torch.pi)
        spherical = (
            (1.0 - weight) * torch.sinc((1.0 - weight) * theta / torch.pi) * q0
            + weight * torch.sinc(weight * theta / torch.pi) * q1
        ) / denominator
        return torch.nn.functional.normalize(spherical, dim=-1)

    def sample_times(self, num_samples: int, duration: float | None = None) -> np.ndarray:
        count = operator.index(num_samples)
        limit = self.duration if duration is None else float(duration)
        if count < 0 or not np.isfinite(limit) or not 0.0 <= limit <= self.duration:
            raise ValueError("Sample count must be nonnegative and duration within [0, motion duration]")
        return np.random.uniform(0.0, limit, size=count)

    def sample(self, num_samples: int, times=None, duration: float | None = None):
        """Return the same six float32 tensors, in the same order, as the NPZ loader.

        Interpolate local rotations once, then derive all body poses/velocities
        with target FK. This is analytic tensor FK, not IK or USD simulation.
        Looping clips wrap, including negative history times, and accumulate
        horizontal root translation. Clamped clips hold endpoint poses with
        zero velocity outside the clip. Optional COM offsets affect only the
        returned linear velocities, preserving the environment's existing API.
        """
        if times is None:
            times = self.sample_times(num_samples, duration)
        requested, _, cycles = self._resolve_times(times)
        start, end, blend = self._compute_frame_blend(times)
        blend = torch.as_tensor(blend, dtype=torch.float32, device=self.device)
        start = torch.as_tensor(start, dtype=torch.long, device=self.device)
        end = torch.as_tensor(end, dtype=torch.long, device=self.device)
        weight = blend[:, None]
        root_pos = (1.0 - weight) * self._root_positions[start] + weight * self._root_positions[end]
        root_pos = root_pos + torch.as_tensor(cycles, dtype=root_pos.dtype, device=self.device)[:, None] * self._wrap_delta
        root_rot = self._slerp(self._root_rotations, blend=blend, start=start, end=end)
        joint_rot = self._slerp(self._joint_rotations, blend=blend, start=start, end=end)
        dof_pos = (1.0 - weight) * self.dof_positions[start] + weight * self.dof_positions[end]
        for body, kind, indices in self._joints:
            if kind == "spherical":
                dof_pos[:, indices] = _quat_to_expmap(joint_rot[:, body])
            else:
                # Hinges keep their scalar path, including nonprincipal angles.
                vector = dof_pos.new_zeros((len(start), 3))
                vector[:, 1] = dof_pos[:, indices[0]]
                joint_rot[:, body] = _expmap_to_quat(vector)
        interval = start.clamp(max=self.num_frames - 2)
        moving = torch.as_tensor(
            np.ones_like(requested, dtype=bool) if self.loop_mode == 1
            else (requested >= 0.0) & (requested <= self.duration), device=self.device
        )
        dof_vel = self.dof_velocities[interval] * moving[:, None]
        poses = self._forward_kinematics(
            root_pos, root_rot, joint_rot,
            self._root_linear_velocities[interval] * moving[:, None],
            self._root_angular_velocities[interval] * moving[:, None],
            self._joint_angular_velocities[interval] * moving[:, None, None],
        )
        body_pos, body_rot, body_linear, body_angular = poses
        body_linear = self._output_linear_velocities(body_rot, body_linear, body_angular)
        return dof_pos, dof_vel, body_pos, body_rot, body_linear, body_angular


# Allows swapping only the module in callers that import a class named MotionLoader.
MotionLoader = MotionLoaderPKL


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True)
    parser.add_argument("--reference-npz")
    parser.add_argument("--fixed-neck", action="store_true")
    parser.add_argument("--fps", type=float)
    args = parser.parse_args()
    motion = MotionLoaderPKL(
        args.file, reference_npz=args.reference_npz, fixed_neck=args.fixed_neck, fps=args.fps
    )
    print(f"DOFs={motion.num_dofs}, bodies={motion.num_bodies}; sample shapes:")
    print([tuple(value.shape) for value in motion.sample(1, times=[0.0])])
