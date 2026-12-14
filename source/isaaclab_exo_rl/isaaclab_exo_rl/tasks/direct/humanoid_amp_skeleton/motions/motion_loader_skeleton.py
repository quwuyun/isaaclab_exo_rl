# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import os
import xml.etree.ElementTree as ET
from typing import Optional

import numpy as np
import torch


def _quat_mul(q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    """Hamilton product for wxyz quaternions, with broadcasting."""
    q0, q1 = torch.broadcast_tensors(q0, q1)
    w0, v0 = q0[..., :1], q0[..., 1:]
    w1, v1 = q1[..., :1], q1[..., 1:]
    return torch.cat(
        (
            w0 * w1 - (v0 * v1).sum(-1, keepdim=True),
            w0 * v1 + w1 * v0 + torch.linalg.cross(v0, v1, dim=-1),
        ),
        dim=-1,
    )


def _quat_apply(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate vectors using unit wxyz quaternions, with broadcasting."""
    uv = torch.linalg.cross(quat[..., 1:], vector, dim=-1)
    return vector + 2.0 * (quat[..., :1] * uv + torch.linalg.cross(quat[..., 1:], uv, dim=-1))


def _quat_to_rotvec(quat: torch.Tensor) -> torch.Tensor:
    """Shortest rotation vector of unit wxyz quaternions."""
    quat = torch.nn.functional.normalize(quat, dim=-1)
    quat = torch.where(quat[..., :1] < 0.0, -quat, quat)
    sine = torch.linalg.vector_norm(quat[..., 1:], dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(sine, quat[..., :1])
    scale = torch.where(sine > 1e-8, angle / sine.clamp_min(1e-8), 2.0)
    return quat[..., 1:] * scale


class MotionLoaderSkeleton:
    """
    Helper class to load and sample motion data from NumPy-file format.
    """

    def __init__(
        self,
        motion_file: str,
        device: torch.device,
        *,
        mjcf_file: str,
        body_com_offsets: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """Load a skeleton17 GMR NPZ while keeping the official loader's sampling API.

        GMR stores root world positions (m), root quaternions (xyzw), unnamed
        MuJoCo hinge coordinates (rad), and root-relative link-origin positions.
        The matching MJCF supplies joint order, equality locks and body rotations.
        Three-axis source hinges use intrinsic XYZ Euler coordinates; their output
        positions are PhysX spherical-joint rotation vectors, and output velocities
        are relative angular velocities in the child joint frame (not rotvec rates).
        Returned body rotations are wxyz and body velocities are in the world frame.
        Root and relative joint velocities use forward frame differences; the last
        interval is repeated. Body velocities propagate along the kinematic tree.
        Positions always describe link origins. If ``body_com_offsets`` is supplied,
        linear velocities describe COMs, matching Isaac Lab's ``body_lin_vel_w``.
        Otherwise they describe link origins. Offsets are in each link's frame.
        """
        assert os.path.isfile(motion_file), f"Invalid file path: {motion_file}"
        assert os.path.isfile(mjcf_file), f"Invalid MJCF path: {mjcf_file}"
        with np.load(motion_file, allow_pickle=False) as data:
            required = {"fps", "root_pos", "root_rot", "dof_pos", "local_body_pos", "link_body_list"}
            if missing := required.difference(data.files):
                raise ValueError(f"Missing GMR motion fields: {sorted(missing)}")
            fps = float(data["fps"].item())
            root_pos = np.asarray(data["root_pos"], dtype=np.float32)
            root_rot = np.asarray(data["root_rot"], dtype=np.float32)
            dof_pos = np.asarray(data["dof_pos"], dtype=np.float32)
            local_body_pos = np.asarray(data["local_body_pos"], dtype=np.float32)
            self._body_names = data["link_body_list"].tolist()
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Motion fps must be finite and positive.")
        self.device = device
        self.dt = 1.0 / fps
        self.num_frames = root_pos.shape[0]
        self.duration = self.dt * (self.num_frames - 1)
        if self.num_frames < 2:
            raise ValueError("Motion must contain at least two frames to compute velocities.")
        bodies, parents, joints, active = self._load_skeleton(mjcf_file)
        expected_shapes = {
            "root_pos": (root_pos, (self.num_frames, 3)),
            "root_rot": (root_rot, (self.num_frames, 4)),
            "dof_pos": (dof_pos, (self.num_frames, len(joints))),
            "local_body_pos": (local_body_pos, (self.num_frames, self.num_bodies, 3)),
        }
        for name, (values, shape) in expected_shapes.items():
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"{name} must be finite with shape {shape}; got {values.shape}.")
        norms = np.linalg.norm(root_rot, axis=-1)
        if not np.allclose(norms, 1.0, atol=1e-4, rtol=0.0):
            raise ValueError("root_rot must contain unit quaternions in xyzw order.")
        if not np.allclose(local_body_pos[:, self._body_names.index(bodies[0].get("name"))], 0.0, atol=1e-5):
            raise ValueError("local_body_pos must use a zero-position, identity-rotation floating root.")
        locked = [i for i in range(len(joints)) if i not in active]
        if not np.allclose(dof_pos[:, locked], 0.0, atol=1e-6):
            raise ValueError("The four locked knee X/Z coordinates must be zero.")

        dof_pos = torch.tensor(dof_pos, dtype=torch.float32, device=device)
        root_pos = torch.tensor(root_pos, dtype=torch.float32, device=device)
        root_rot = torch.tensor(root_rot[:, [3, 0, 1, 2]], dtype=torch.float32, device=device)
        root_rot = torch.nn.functional.normalize(root_rot, dim=-1)
        local_body_pos = torch.tensor(local_body_pos, dtype=torch.float32, device=device)
        self.dof_positions, self.dof_velocities = self._convert_dof_coordinates(bodies, joints, active, dof_pos)
        self.body_positions = root_pos[:, None] + _quat_apply(root_rot[:, None], local_body_pos)
        self.body_rotations = self._compute_body_rotations(bodies, parents, joints, dof_pos, root_rot)
        self.body_linear_velocities, self.body_angular_velocities = self._compute_body_velocities(bodies, parents)
        if body_com_offsets is not None:
            missing = set(self.body_names).difference(body_com_offsets)
            if missing:
                raise ValueError(f"Missing body COM offsets: {sorted(missing)}")
            offsets = torch.stack(
                [
                    torch.as_tensor(body_com_offsets[name], dtype=torch.float32, device=device)
                    for name in self.body_names
                ]
            )
            if offsets.shape != (self.num_bodies, 3) or not torch.isfinite(offsets).all():
                raise ValueError("Each body COM offset must be a finite 3-vector in the link frame.")
            offsets_w = _quat_apply(self.body_rotations, offsets[None])
            self.body_linear_velocities += torch.linalg.cross(self.body_angular_velocities, offsets_w, dim=-1)
        print(f"Motion loaded ({motion_file}): duration: {self.duration} sec, frames: {self.num_frames}")

    def _load_skeleton(self, mjcf_file: str) -> tuple[list, list[int], list, list[int]]:
        """Read this split skeleton's MJCF; NPZ columns follow MuJoCo hinge order."""
        model = ET.parse(mjcf_file).getroot()
        compiler = model.find("compiler")
        if compiler is None or compiler.get("angle", "degree") != "radian":
            raise ValueError("The skeleton MJCF must declare compiler angle='radian'.")
        worldbody = model.find("worldbody")
        roots = [] if worldbody is None else worldbody.findall("body")
        if len(roots) != 1 or roots[0].find("freejoint") is None:
            raise ValueError("Expected one floating-root skeleton in the MJCF.")
        bodies = list(roots[0].iter("body"))
        names = [body.get("name") for body in bodies]
        if len(set(self.body_names)) != self.num_bodies or set(names) != set(self.body_names):
            raise ValueError("NPZ link_body_list must contain each matching MJCF body exactly once.")
        parent_by_body = {child: parent for parent in bodies for child in parent.findall("body")}
        parents = [-1 if body is roots[0] else bodies.index(parent_by_body[body]) for body in bodies]
        joints = [joint for body in bodies for joint in body.findall("joint")]
        if len(joints) != 21 or any(joint.get("type", "hinge") != "hinge" for joint in joints):
            raise ValueError("Expected the skeleton17 source's 21 hinge columns in MuJoCo order.")
        if any(not np.allclose(np.fromstring(joint.get("pos", "0 0 0"), sep=" "), 0.0) for joint in joints):
            raise ValueError("Skeleton hinges must be located at their child body origins.")
        locks = set()
        equality = model.find("equality")
        if equality is not None:
            for joint in equality.findall("joint"):
                coefficients = np.fromstring(joint.get("polycoef", "0 1 0 0 0"), sep=" ")
                if (
                    joint.get("active", "true") == "true"
                    and joint.get("joint2") is None
                    and coefficients.shape == (5,)
                    and np.allclose(coefficients, 0.0)
                ):
                    locks.add(joint.get("joint1"))
        expected_locks = {"knee_x_r", "knee_z_r", "knee_x_l", "knee_z_l"}
        if locks != expected_locks:
            raise ValueError(f"Expected four zero-valued knee X/Z equality locks; got {sorted(locks)}.")
        active = [i for i, joint in enumerate(joints) if joint.get("name") not in locks]
        self._dof_names = [joints[i].get("name") for i in active]
        if len(set(self._dof_names)) != 17 or None in self._dof_names:
            raise ValueError("Expected 17 uniquely named active hinges.")
        return bodies, parents, joints, active

    def _convert_dof_coordinates(self, bodies, joints, active, dof_pos) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert MJCF serial hinges to this USD's PhysX spherical coordinates.

        PhysX uses Exp([rotX, rotY, rotZ]) for spherical joint positions. Its
        velocities are child-frame relative angular velocities, not derivatives
        of those rotation-vector coordinates. Single-axis knees remain hinges.
        """
        positions = dof_pos[:, active].clone()
        velocities = self._differentiate(positions)
        source_columns = {joint: i for i, joint in enumerate(joints)}
        output_columns = {source: output for output, source in enumerate(active)}
        for body in bodies:
            body_joints = body.findall("joint")
            columns = [source_columns[joint] for joint in body_joints]
            if len(columns) != 3 or not all(column in output_columns for column in columns):
                continue
            # These five joints have aligned XYZ axes in both the source and USD.
            axes = np.array([np.fromstring(joint.get("axis", "0 0 1"), sep=" ") for joint in body_joints])
            if not np.allclose(axes, np.eye(3), atol=1e-6):
                raise ValueError(f"Expected serial XYZ hinge axes for {body.get('name')}.")
            angles = dof_pos[:, columns] - dof_pos.new_tensor(
                [float(joint.get("ref", "0")) for joint in body_joints]
            )
            rotation = dof_pos.new_zeros((self.num_frames, 4))
            rotation[:, 0] = 1.0
            for axis in range(3):
                half_angle = 0.5 * angles[:, axis]
                hinge = torch.zeros_like(rotation)
                hinge[:, 0] = half_angle.cos()
                hinge[:, axis + 1] = half_angle.sin()
                rotation = _quat_mul(rotation, hinge)
            output = [output_columns[column] for column in columns]
            positions[:, output] = _quat_to_rotvec(rotation)
            inverse = rotation[:-1].clone()
            inverse[:, 1:] *= -1
            # Right increments express the relative angular velocity in the child frame.
            angular_velocity = _quat_to_rotvec(_quat_mul(inverse, rotation[1:])) / self.dt
            velocities[:, output] = torch.cat((angular_velocity, angular_velocity[-1:]), dim=0)
        return positions, velocities

    def _compute_body_rotations(self, bodies, parents, joints, dof_pos, root_rot) -> torch.Tensor:
        """Batch frame rotations using MJCF fixed frames and ordered intrinsic hinges."""
        rotations = []
        joint_columns = {joint: i for i, joint in enumerate(joints)}
        for body, parent in zip(bodies, parents):
            if parent == -1:
                rotation = root_rot
            else:
                if any(name in body.attrib for name in ("euler", "axisangle", "xyaxes", "zaxis")):
                    raise ValueError("Use explicit body quaternions in the skeleton MJCF.")
                fixed = torch.tensor(
                    np.fromstring(body.get("quat", "1 0 0 0"), sep=" "), dtype=torch.float32, device=self.device
                )
                if fixed.shape != (4,) or not torch.isfinite(fixed).all() or fixed.norm() < 1e-8:
                    raise ValueError(f"Invalid body quaternion for {body.get('name')}.")
                fixed = torch.nn.functional.normalize(fixed, dim=-1)
                rotation = _quat_mul(rotations[parent], fixed)
                for joint in body.findall("joint"):
                    axis = torch.tensor(
                        np.fromstring(joint.get("axis", "0 0 1"), sep=" "),
                        dtype=torch.float32, device=self.device,
                    )
                    if axis.shape != (3,) or not torch.isfinite(axis).all() or axis.norm() < 1e-8:
                        raise ValueError(f"Invalid hinge axis for {joint.get('name')}.")
                    axis = torch.nn.functional.normalize(axis, dim=-1)
                    half_angle = 0.5 * (dof_pos[:, joint_columns[joint]] - float(joint.get("ref", "0")))
                    hinge = torch.cat((half_angle.cos()[:, None], half_angle.sin()[:, None] * axis), dim=-1)
                    rotation = _quat_mul(rotation, hinge)
            rotations.append(torch.nn.functional.normalize(rotation, dim=-1))
        # NPZ body order is authoritative, even when it differs from XML traversal.
        indexes = [next(i for i, body in enumerate(bodies) if body.get("name") == name) for name in self.body_names]
        return torch.stack(rotations, dim=1)[:, indexes]

    def _compute_body_velocities(self, bodies, parents) -> tuple[torch.Tensor, torch.Tensor]:
        """Propagate velocities consistent with the joint state and link origins."""
        indexes = [self.body_names.index(body.get("name")) for body in bodies]
        root_rot = self.body_rotations[:, indexes[0]]
        inverse = root_rot[:-1].clone()
        inverse[:, 1:] *= -1
        root_angular = _quat_to_rotvec(_quat_mul(root_rot[1:], inverse)) / self.dt
        angular = [torch.cat((root_angular, root_angular[-1:]), dim=0)]
        linear = [self._differentiate(self.body_positions[:, indexes[0]])]
        dof_indexes = {name: i for i, name in enumerate(self.dof_names)}
        for body_index, parent in enumerate(parents[1:], start=1):
            index = indexes[body_index]
            offset = self.body_positions[:, index] - self.body_positions[:, indexes[parent]]
            linear.append(linear[parent] + torch.linalg.cross(angular[parent], offset, dim=-1))
            relative = torch.zeros_like(linear[0])
            for joint in bodies[body_index].findall("joint"):
                if joint.get("name") in dof_indexes:
                    axis = relative.new_tensor(np.fromstring(joint.get("axis", "0 0 1"), sep=" "))
                    relative += self.dof_velocities[:, dof_indexes[joint.get("name")], None] * axis
            angular.append(angular[parent] + _quat_apply(self.body_rotations[:, index], relative))
        order = [indexes.index(i) for i in range(self.num_bodies)]
        return torch.stack(linear, dim=1)[:, order], torch.stack(angular, dim=1)[:, order]

    def _differentiate(self, values: torch.Tensor) -> torch.Tensor:
        """Forward frame differences with the final interval repeated."""
        velocities = (values[1:] - values[:-1]) / self.dt
        return torch.cat((velocities, velocities[-1:]), dim=0)

    @property
    def dof_names(self) -> list[str]:
        """Skeleton DOF names."""
        return self._dof_names

    @property
    def body_names(self) -> list[str]:
        """Skeleton rigid body names."""
        return self._body_names

    @property
    def num_dofs(self) -> int:
        """Number of skeleton's DOFs."""
        return len(self._dof_names)

    @property
    def num_bodies(self) -> int:
        """Number of skeleton's rigid bodies."""
        return len(self._body_names)

    def _interpolate(
        self,
        a: torch.Tensor,
        *,
        b: Optional[torch.Tensor] = None,
        blend: Optional[torch.Tensor] = None,
        start: Optional[np.ndarray] = None,
        end: Optional[np.ndarray] = None,
    ) -> torch.Tensor:
        """Linear interpolation between consecutive values.

        Args:
            a: The first value. Shape is (N, X) or (N, M, X).
            b: The second value. Shape is (N, X) or (N, M, X).
            blend: Interpolation coefficient between 0 (a) and 1 (b).
            start: Indexes to fetch the first value. If both, ``start`` and ``end` are specified,
                the first and second values will be fetches from the argument ``a`` (dimension 0).
            end: Indexes to fetch the second value. If both, ``start`` and ``end` are specified,
                the first and second values will be fetches from the argument ``a`` (dimension 0).

        Returns:
            Interpolated values. Shape is (N, X) or (N, M, X).
        """
        if start is not None and end is not None:
            return self._interpolate(a=a[start], b=a[end], blend=blend)
        if a.ndim >= 2:
            blend = blend.unsqueeze(-1)
        if a.ndim >= 3:
            blend = blend.unsqueeze(-1)
        return (1.0 - blend) * a + blend * b

    def _slerp(
        self,
        q0: torch.Tensor,
        *,
        q1: Optional[torch.Tensor] = None,
        blend: Optional[torch.Tensor] = None,
        start: Optional[np.ndarray] = None,
        end: Optional[np.ndarray] = None,
    ) -> torch.Tensor:
        """Interpolation between consecutive rotations (Spherical Linear Interpolation).

        Args:
            q0: The first quaternion (wxyz). Shape is (N, 4) or (N, M, 4).
            q1: The second quaternion (wxyz). Shape is (N, 4) or (N, M, 4).
            blend: Interpolation coefficient between 0 (q0) and 1 (q1).
            start: Indexes to fetch the first quaternion. If both, ``start`` and ``end` are specified,
                the first and second quaternions will be fetches from the argument ``q0`` (dimension 0).
            end: Indexes to fetch the second quaternion. If both, ``start`` and ``end` are specified,
                the first and second quaternions will be fetches from the argument ``q0`` (dimension 0).

        Returns:
            Interpolated quaternions. Shape is (N, 4) or (N, M, 4).
        """
        if start is not None and end is not None:
            return self._slerp(q0=q0[start], q1=q0[end], blend=blend)
        if q0.ndim >= 2:
            blend = blend.unsqueeze(-1)
        if q0.ndim >= 3:
            blend = blend.unsqueeze(-1)

        q0 = torch.nn.functional.normalize(q0, dim=-1)
        q1 = torch.nn.functional.normalize(q1, dim=-1)
        dot = (q0 * q1).sum(dim=-1, keepdim=True)
        q1 = torch.where(dot < 0.0, -q1, q1)
        dot = dot.abs().clamp(0.0, 1.0)
        half_theta = torch.acos(dot)
        sin_half_theta = torch.sin(half_theta).clamp_min(1e-8)
        ratio_a = torch.sin((1.0 - blend) * half_theta) / sin_half_theta
        ratio_b = torch.sin(blend * half_theta) / sin_half_theta
        new_q = ratio_a * q0 + ratio_b * q1
        new_q = torch.where(dot > 0.9995, (1.0 - blend) * q0 + blend * q1, new_q)
        return torch.nn.functional.normalize(new_q, dim=-1)

    def _compute_frame_blend(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute the indexes of the first and second values, as well as the blending time
        to interpolate between them and the given times.

        Args:
            times: Times, between 0 and motion duration, to sample motion values.
                Specified times will be clipped to fall within the range of the motion duration.

        Returns:
            First value indexes, Second value indexes, and blending time between 0 (first value) and 1 (second value).
        """
        times = np.clip(np.asarray(times, dtype=np.float64), 0.0, self.duration)
        frame = times / self.dt
        index_0 = np.floor(frame).astype(int)
        index_0 = np.minimum(index_0, self.num_frames - 1)
        index_1 = np.minimum(index_0 + 1, self.num_frames - 1)
        blend = np.clip(frame - index_0, 0.0, 1.0)
        return index_0, index_1, blend

    def sample_times(self, num_samples: int, duration: float | None = None) -> np.ndarray:
        """Sample random motion times uniformly.

        Args:
            num_samples: Number of time samples to generate.
            duration: Maximum motion duration to sample.
                If not defined samples will be within the range of the motion duration.

        Raises:
            AssertionError: If the specified duration is longer than the motion duration.

        Returns:
            Time samples, between 0 and the specified/motion duration.
        """
        duration = self.duration if duration is None else duration
        assert (
            duration <= self.duration
        ), f"The specified duration ({duration}) is longer than the motion duration ({self.duration})"
        return duration * np.random.uniform(low=0.0, high=1.0, size=num_samples)

    def sample(
        self, num_samples: int, times: Optional[np.ndarray] = None, duration: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample motion data.

        Args:
            num_samples: Number of time samples to generate. If ``times`` is defined, this parameter is ignored.
            times: Motion time used for sampling.
                If not defined, motion data will be random sampled uniformly in time.
            duration: Maximum motion duration to sample.
                If not defined, samples will be within the range of the motion duration.
                If ``times`` is defined, this parameter is ignored.

        Returns:
            Sampled motion DOF positions (with shape (N, num_dofs)), DOF velocities (with shape (N, num_dofs)),
            body positions (with shape (N, num_bodies, 3)), body rotations (with shape (N, num_bodies, 4), as wxyz quaternion),
            body linear velocities (with shape (N, num_bodies, 3)) and body angular velocities (with shape (N, num_bodies, 3)).
        """
        times = self.sample_times(num_samples, duration) if times is None else times
        index_0, index_1, blend = self._compute_frame_blend(times)
        blend = torch.tensor(blend, dtype=torch.float32, device=self.device)

        return (
            self._interpolate(self.dof_positions, blend=blend, start=index_0, end=index_1),
            self._interpolate(self.dof_velocities, blend=blend, start=index_0, end=index_1),
            self._interpolate(self.body_positions, blend=blend, start=index_0, end=index_1),
            self._slerp(self.body_rotations, blend=blend, start=index_0, end=index_1),
            self._interpolate(self.body_linear_velocities, blend=blend, start=index_0, end=index_1),
            self._interpolate(self.body_angular_velocities, blend=blend, start=index_0, end=index_1),
        )

    def get_dof_index(self, dof_names: list[str]) -> list[int]:
        """Get skeleton DOFs indexes by DOFs names.

        Args:
            dof_names: List of DOFs names.

        Raises:
            AssertionError: If the specified DOFs name doesn't exist.

        Returns:
            List of DOFs indexes.
        """
        indexes = []
        for name in dof_names:
            assert name in self._dof_names, f"The specified DOF name ({name}) doesn't exist: {self._dof_names}"
            indexes.append(self._dof_names.index(name))
        return indexes

    def get_body_index(self, body_names: list[str]) -> list[int]:
        """Get skeleton body indexes by body names.

        Args:
            dof_names: List of body names.

        Raises:
            AssertionError: If the specified body name doesn't exist.

        Returns:
            List of body indexes.
        """
        indexes = []
        for name in body_names:
            assert name in self._body_names, f"The specified body name ({name}) doesn't exist: {self._body_names}"
            indexes.append(self._body_names.index(name))
        return indexes


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, required=True, help="Motion file")
    parser.add_argument("--mjcf", type=str, required=True, help="Matching skeleton MJCF file")
    args, _ = parser.parse_known_args()

    motion = MotionLoaderSkeleton(args.file, "cpu", mjcf_file=args.mjcf)

    print("- number of frames:", motion.num_frames)
    print("- number of DOFs:", motion.num_dofs)
    print("- number of bodies:", motion.num_bodies)
