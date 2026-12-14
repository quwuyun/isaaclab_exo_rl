#!/usr/bin/env python3
# Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
"""Record Isaac Lab trajectories and browse them without Isaac Sim.

Training (no cameras, no Viser dependency):
    python scripts/skrl/train_viser.py ... --headless --record_motion

Viewing, in an ordinary Python environment with numpy and viser>=1.0.30:
    python scripts/viser_replay.py --logdir logs/skrl --port 8080

Training options: --record_motion_frames 150 --record_motion_env_id 0
                  --record_motion_asset robot
For Humanoid-Exo-Explicit-AMP-Skeleton-Direct, train_viser also records exo_r
and exo_l when the selected asset is robot, so the complete assembly is shown.
The frame option counts control steps, preserving the recording window's
duration. Poses are saved at up to 30 Hz: 2400 steps at 120 Hz cover 20 seconds
and save 600 frames. The browser can play any subrange of saved frames.
Incomplete clips at shutdown are retained; a final checkpoint with no following
steps has no after-checkpoint clip. These are training rollouts, not evaluations
of a frozen checkpoint. Reference motion loops independently from time zero.
When the environment exposes goal_positions_w, the selected environment's
target is saved alongside each frame and displayed as a blue rod.
The red pelvis heading arrow uses the recorded link poses, with no extra recording data.
The exoskeleton task also records its two commanded knee torques for an optional
green knee-axis ring overlay in Viser.

All functionality lives here; no package registration is needed. Training
imports attach_recorder() by file path. Only geometry export imports USD, and
only the recorder imports torch. The viewer reads cached meshes and poses.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import time
import uuid
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def save_npz(path, **arrays):
    """Publish a complete file atomically, so a running viewer can rescan it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _lathe(profile, segments=24):
    angles = np.arange(segments) * (2.0 * np.pi / segments)
    vertices = np.array([(r * np.cos(a), r * np.sin(a), z) for r, z in profile for a in angles])
    faces = []
    for ring in range(len(profile) - 1):
        for j in range(segments):
            a, b = ring * segments + j, ring * segments + (j + 1) % segments
            faces.extend(((a, b, b + segments), (a, b + segments, a + segments)))
    return vertices, np.asarray(faces, dtype=np.int32)


def _torque_ring_segments(pose, torque, origin_xy, max_torque=5.0):
    """Return a closed XZ-plane ring at a recorded knee link, sized by torque."""
    radius = min(abs(float(torque)) / max_torque, 1.0) * 0.05
    angles = np.arange(32, dtype=np.float32) * (2.0 * np.pi / 32)
    local = np.stack((radius * np.cos(angles), np.zeros_like(angles), radius * np.sin(angles)), axis=-1)
    w, x, y, z = np.asarray(pose[3:], dtype=np.float32)
    q = np.array([x, y, z], dtype=np.float32)
    t = 2.0 * np.cross(q, local)
    points = local + w * t + np.cross(q, t) + pose[:3]
    points[:, :2] -= origin_xy
    return np.stack((points, np.roll(points, -1, axis=0)), axis=1).astype(np.float32)


def _usd_mesh(prim):
    """Tessellate common rigid robot visuals; return body-independent vertices."""
    from pxr import UsdGeom

    kind = prim.GetTypeName()
    if kind == "Mesh":
        mesh = UsdGeom.Mesh(prim)
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
        holes = set(mesh.GetHoleIndicesAttr().Get() or [])
        faces, start = [], 0
        for polygon, count in enumerate(mesh.GetFaceVertexCountsAttr().Get()):
            face = indices[start : start + count]
            if polygon not in holes:
                faces.extend((face[0], face[j], face[j + 1]) for j in range(1, count - 1))
            start += count
        faces = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
        if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
            faces = faces[:, ::-1]
        return vertices, faces
    if kind == "Cube":
        size = float(UsdGeom.Cube(prim).GetSizeAttr().Get())
        vertices = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                             (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]) * size / 2
        faces = np.array([(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
                          (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
                          (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)])
        return vertices, faces
    if kind not in ("Sphere", "Capsule", "Cylinder", "Cone"):
        return None
    schema = getattr(UsdGeom, kind)(prim)
    radius = float(schema.GetRadiusAttr().Get())
    theta = np.linspace(-np.pi / 2, np.pi / 2, 13)
    if kind == "Sphere":
        profile = [(radius * np.cos(a), radius * np.sin(a)) for a in theta]
    else:
        height = float(schema.GetHeightAttr().Get())
        if kind == "Capsule":
            profile = [(radius * np.cos(a), -height / 2 + radius * np.sin(a)) for a in theta[:7]]
            profile += [(radius * np.cos(a), height / 2 + radius * np.sin(a)) for a in theta[6:]]
        else:
            profile = [(0, -height / 2), (radius, -height / 2),
                       (radius if kind == "Cylinder" else 0, height / 2), (0, height / 2)]
    vertices, faces = _lathe(profile)
    if kind != "Sphere":
        axis = schema.GetAxisAttr().Get()
        if axis == "X":
            vertices = vertices[:, [2, 0, 1]]  # proper rotation, Z -> X
        elif axis == "Y":
            vertices = vertices[:, [1, 2, 0]]  # proper rotation, Z -> Y
    return vertices, faces


def export_geometry(stage, body_paths, body_names):
    """Bake current composed USD visuals into link-local meshes, without physics."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache()
    arrays = {"body_names": np.asarray(body_names)}
    roots = set(map(str, body_paths))
    for index, path in enumerate(body_paths):
        body = stage.GetPrimAtPath(path)
        if not body.IsValid():
            raise ValueError(f"Missing USD body {path}")
        vertices, faces, offset = [], [], 0
        for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Gprim):
                continue
            parent = prim if str(prim.GetPath()) in roots else prim.GetParent()
            while parent and str(parent.GetPath()) not in roots:
                parent = parent.GetParent()
            if parent != body:
                continue
            imageable = UsdGeom.Imageable(prim)
            if imageable.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            if imageable.ComputePurpose() == UsdGeom.Tokens.guide:
                continue
            mesh = _usd_mesh(prim)
            if mesh is None:
                warnings.warn(f"Replay skips unsupported visual {prim.GetPath()} ({prim.GetTypeName()})")
                continue
            v, f = mesh
            if not len(v) or not len(f):
                continue
            # Gf matrices multiply row vectors. Include every intermediate
            # transform and scale, including instance-proxy transforms.
            transform = np.asarray(cache.ComputeRelativeTransform(prim, body)[0])
            v = (np.column_stack((v, np.ones(len(v)))) @ transform)[:, :3]
            if np.linalg.det(transform[:3, :3]) < 0:
                f = f[:, ::-1]
            vertices.append(v)
            faces.append(f + offset)
            offset += len(v)
        arrays[f"v{index}"] = np.concatenate(vertices).astype(np.float32) if vertices else np.empty((0, 3), np.float32)
        arrays[f"f{index}"] = np.concatenate(faces).astype(np.int32) if faces else np.empty((0, 3), np.int32)
    if not any(len(arrays[f"v{i}"]) for i in range(len(body_names))):
        raise ValueError("The selected asset has no supported visible rigid geometry")
    return arrays


class TrajectoryRecorder:
    """One selected environment, bounded buffers, no rendering or policy calls."""

    def __init__(self, env, log_dir, task, *, frames=150, env_id=0, asset_name="robot", asset_names=None):
        import torch

        if frames < 1 or not 0 <= env_id < env.num_envs:
            raise ValueError("record_motion_frames must be positive and env_id must be within num_envs")
        assets = env.scene.articulations
        if asset_names is None:
            if asset_name not in assets and asset_name == "robot" and len(assets) == 1:
                asset_name = next(iter(assets))
            asset_names = [asset_name]
        elif isinstance(asset_names, str):
            raise ValueError("asset_names must be a nonempty sequence of articulation names")
        else:
            asset_names = list(asset_names)
        if not asset_names or len(set(asset_names)) != len(asset_names):
            raise ValueError("asset_names must be nonempty and contain no duplicates")
        for name in asset_names:
            if name not in assets:
                raise ValueError(f"Unknown articulation {name!r}; available: {list(assets)}")
        self.env = env
        self.assets = [(name, assets[name]) for name in asset_names]
        asset_name, self.asset = self.assets[0]
        # Subsample only the recording; the environment still steps at its own rate.
        self.control_steps, self.env_id = frames, env_id
        self.sample_stride = max(1, int(np.ceil(1.0 / (30.0 * float(env.step_dt)) - 1e-9)))
        self.frames = (frames + self.sample_stride - 1) // self.sample_stride
        self.body_names, self.joint_names, body_paths = [], [], []
        for i, (name, asset) in enumerate(self.assets):
            # Keep primary names intact for reference/heading/knee mappings.
            # Separate articulations may have identical link and joint names.
            prefix = "" if i == 0 else f"{name}/"
            self.body_names.extend(prefix + body for body in asset.body_names)
            self.joint_names.extend(prefix + joint for joint in asset.joint_names)
            body_paths.extend(asset.root_physx_view.link_paths[env_id])
        self.directory = Path(log_dir).resolve() / "replay"
        self.directory.mkdir(parents=True, exist_ok=True)
        from omni.usd import get_context

        geometry = export_geometry(get_context().get_stage(), body_paths, self.body_names)
        save_npz(self.directory / "geometry.npz", **geometry)
        self.metadata = {
            "schema_version": 1, "task": task, "run": Path(log_dir).name,
            "asset": asset_name, "env_id": env_id, "requested_frames": self.frames,
            "requested_control_steps": frames, "control_dt": float(env.step_dt),
            "sample_stride": self.sample_stride, "dt": self.sample_stride * float(env.step_dt),
            "quaternion_order": "wxyz", "pose_frame": "link",
            "usd_path": str(getattr(self.asset.cfg.spawn, "usd_path", "")),
            "motion_file": str(getattr(env.cfg, "motion_file", "")),
            "window": "training_after_checkpoint", "geometry": "geometry.npz",
        }
        if len(self.assets) > 1:
            self.metadata["assets"] = asset_names
        self.record_goal = hasattr(env, "goal_positions_w")
        # Preserve the original MAPPO torque interface; new single-actor tasks
        # expose the same right/left commanded torques as assistance_torque.
        self.exo_torque_attribute = (
            "exo_effort" if hasattr(env, "exo_effort") else
            "assistance_torque" if hasattr(env, "assistance_torque") else None
        )
        self.exo_knee_body_names = list(getattr(env, "EXO_KNEE_BODY_NAMES", ("tibia_r", "tibia_l")))
        self.record_exo_torques = self.exo_torque_attribute is not None and len(self.exo_knee_body_names) == 2
        if self.record_exo_torques:
            self.metadata["exo_knee_body_names"] = self.exo_knee_body_names
            torque_max = 5.0
            if self.exo_torque_attribute == "assistance_torque":
                torque_max = abs(float(getattr(env.cfg, "assistance_torque_scale", 5.0)))
            self.metadata["exo_torque_max_nm"] = torque_max if np.isfinite(torque_max) and torque_max > 0 else 5.0
        self.reference, self.reference_mask = self._reference()
        # Select an environment before every copy; never copy 4096 envs to CPU.
        width = (
            len(self.body_names) * 7 + len(self.joint_names)
            + (3 if self.record_goal else 0) + (2 if self.record_exo_torques else 0) + 1
        )
        self.buffer = torch.empty((self.frames, width), dtype=torch.float32, device=self.asset.device)
        self.reset_since_sample = torch.zeros(1, dtype=torch.bool, device=self.asset.device)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="motion-replay")
        self.pending = None
        self.count, self.checkpoint, self.step_count = 0, None, 0
        self.active, self.enabled = False, True
        self._restore = None
        print(f"[INFO] Motion replay: assets={','.join(asset_names)}, env={env_id}, {self.frames} frames at "
              f"{1 / self.metadata['dt']:.1f} Hz over {frames} control steps/checkpoint; {self.directory}")

    def _reference(self):
        """Bake a deterministic, independent reference loop once before training."""
        loader = getattr(self.env, "_motion_loader", None)
        if loader is None:
            return None, None
        try:
            duration = float(loader.duration)
            if duration <= 0:
                raise ValueError("Reference motion has no duration")
            times = np.arange(self.frames, dtype=np.float64) * self.metadata["dt"]
            cycles = np.floor(times / duration)
            local_times = np.remainder(times, duration)
            states = loader.sample(num_samples=self.frames, times=local_times)
            position, rotation = (v.detach().cpu().numpy().copy() for v in states[2:4])
            # Accumulate horizontal travel instead of teleporting at each loop.
            # Read stored endpoints: a looping loader may intentionally map
            # duration (and numerically nearby values) back to frame zero.
            delta = (loader.body_positions[-1, 0] - loader.body_positions[0, 0]).detach().cpu().numpy().copy()
            delta[2] = 0
            position += cycles[:, None, None] * delta
            poses = np.zeros((self.frames, len(self.body_names), 7), np.float32)
            poses[..., 3] = 1
            mask = np.array([name in loader.body_names for name in self.body_names])
            for i, name in enumerate(self.body_names):
                if mask[i]:
                    j = loader.body_names.index(name)
                    poses[:, i, :3], poses[:, i, 3:] = position[:, j], rotation[:, j]
            self.metadata["reference"] = "independent_loop_from_time_zero; not phase-paired with policy"
            return poses, mask
        except Exception as exc:
            warnings.warn(f"Replay reference unavailable; robot recording remains enabled: {exc}")
            return None, None

    def begin(self, checkpoint):
        if not self.enabled:
            return
        if self.active:
            self.flush()
        if self.pending is not None and not self.pending.done():
            warnings.warn("Replay writer busy; skipping this checkpoint's clip")
            return
        if self.pending is not None:
            self.pending.result()
        self.checkpoint, self.count = int(checkpoint), 0
        self.start_step = self.step_count + 1
        self.reset_since_sample.zero_()
        self.active = True

    def capture(self, terminated, truncated):
        import torch

        self.step_count += 1
        if not self.active or not self.enabled:
            return
        # Retain resets between saved frames without gathering poses on skipped steps.
        index = self.env_id
        for value in (terminated, truncated):
            for flag in (value.values() if isinstance(value, dict) else [value]):
                selected = flag[index].reshape(-1)
                self.reset_since_sample.logical_or_(selected if selected.numel() == 1 else selected.any())
        control_steps = self.step_count - self.start_step + 1
        if (control_steps - 1) % self.sample_stride == 0:
            positions, rotations, joints = [], [], []
            origin = self.env.scene.env_origins[index]
            for _, asset in self.assets:
                data = asset.data
                positions.append((data.body_pos_w[index] - origin).reshape(-1))
                rotations.append(data.body_quat_w[index].reshape(-1))
                joints.append(data.joint_pos[index])
            values = positions + rotations + joints
            if self.record_goal:
                values.append(self.env.goal_positions_w[index] - self.env.scene.env_origins[index])
            if self.record_exo_torques:
                values.append(getattr(self.env, self.exo_torque_attribute)[index])
            values.append(self.reset_since_sample)
            self.buffer[self.count].copy_(torch.cat(values))
            self.reset_since_sample.zero_()
            self.count += 1
        if control_steps == self.control_steps:
            self.flush()

    def flush(self):
        self.active = False
        if not self.count:
            return
        # Keep a reset in a final partial sampling interval visible in the saved clip.
        self.buffer[self.count - 1, -1].logical_or_(self.reset_since_sample[0])
        # One small device->host transfer per clip. Writing/compression uses CPU
        # arrays only, on a worker; it never touches the simulator or CUDA.
        packed = self.buffer[: self.count].detach().cpu().numpy().copy()
        bodies = len(self.body_names)
        poses = np.concatenate((packed[:, : bodies * 3].reshape(-1, bodies, 3),
                                packed[:, bodies * 3 : bodies * 7].reshape(-1, bodies, 4)), axis=-1)
        metadata = dict(self.metadata, checkpoint=self.checkpoint, frames=self.count,
                        start_step=self.start_step, end_step=self.step_count)
        joint_end = bodies * 7 + len(self.joint_names)
        arrays = {
            "metadata": np.asarray(json.dumps(metadata)), "body_names": np.asarray(self.body_names),
            "joint_names": np.asarray(self.joint_names), "poses": poses,
            "joint_positions": packed[:, bodies * 7 : joint_end], "reset": packed[:, -1].astype(bool),
            "times": np.arange(self.count) * self.metadata["dt"],
        }
        if self.record_goal:
            arrays["goal_positions"] = packed[:, joint_end : joint_end + 3]
        if self.record_exo_torques:
            torque_start = joint_end + (3 if self.record_goal else 0)
            arrays["exo_torques"] = packed[:, torque_start : torque_start + 2]
            arrays["exo_knee_body_names"] = np.asarray(self.exo_knee_body_names)
        if self.reference is not None:
            arrays.update(reference_poses=self.reference[: self.count], reference_mask=self.reference_mask)
        path = self.directory / f"checkpoint_{self.checkpoint:09d}.npz"
        self.pending = self.executor.submit(save_npz, path, **arrays)
        print(f"[INFO] Motion replay queued: checkpoint={self.checkpoint}, frames={self.count}, env={self.env_id}")
        self.count = 0

    def disable(self, exc):
        self.enabled, self.active = False, False
        warnings.warn(f"Motion replay disabled after an error; training continues: {exc}")

    def close(self):
        try:
            self.flush()
            self.executor.shutdown(wait=True)
            if self.pending is not None:
                self.pending.result()
        except Exception as exc:
            self.executor.shutdown(wait=True)
            warnings.warn(f"Could not finish motion replay file: {exc}")
        finally:
            if self._restore is not None:
                self._restore()


def attach_recorder(env, agent, log_dir, task, **kwargs):
    """Attach to existing instance methods; no framework source or env edits."""
    recorder = TrajectoryRecorder(env.unwrapped, log_dir, task, **kwargs)
    original_step, original_checkpoint = env.step, agent.write_checkpoint

    @functools.wraps(original_step)
    def step(*args, **kw):
        result = original_step(*args, **kw)
        try:
            recorder.capture(result[2], result[3])
        except Exception as exc:
            recorder.disable(exc)
        return result

    @functools.wraps(original_checkpoint)
    def checkpoint(timestep, timesteps):
        result = original_checkpoint(timestep, timesteps)
        try:
            recorder.begin(timestep)
        except Exception as exc:
            recorder.disable(exc)
        return result

    def restore():
        env.step, agent.write_checkpoint = original_step, original_checkpoint

    env.step, agent.write_checkpoint = step, checkpoint
    recorder._restore = restore
    return recorder


def scan_recordings(logdir):
    """Read metadata only; meshes and trajectories are loaded on selection."""
    records = []
    for path in sorted(Path(logdir).expanduser().resolve().rglob("checkpoint_*.npz")):
        if path.parent.name != "replay":
            continue
        try:
            with np.load(path, allow_pickle=False) as data:
                metadata = json.loads(str(data["metadata"].item()))
            records.append(dict(metadata, path=path, run_path=str(path.parent.parent)))
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            continue
    return records


def load_clip(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    poses = arrays["poses"]
    if poses.ndim != 3 or poses.shape[2] != 7 or not len(poses) or not np.isfinite(poses).all():
        raise ValueError("Invalid recorded link poses")
    if poses.shape[1] != len(arrays["body_names"]) or np.any(np.linalg.norm(poses[..., 3:], axis=-1) < 1e-6):
        raise ValueError("Invalid recorded body names or quaternions")
    if "goal_positions" in arrays:
        goals = arrays["goal_positions"]
        if goals.shape != (len(poses), 3) or not np.isfinite(goals).all():
            raise ValueError("Invalid recorded goal positions")
    if "exo_torques" in arrays:
        torques = arrays["exo_torques"]
        if torques.shape != (len(poses), 2) or not np.isfinite(torques).all():
            raise ValueError("Invalid recorded exoskeleton knee torques")
        if len(arrays.get("exo_knee_body_names", [])) != 2:
            raise ValueError("Recorded knee torques need two knee-link names")
    return arrays, json.loads(str(arrays["metadata"].item()))


class ReplayViewer:
    """A Viser browser that imports neither Isaac/Omni/USD nor torch."""

    def __init__(self, server, logdir, frames=150):
        self.server, self.logdir = server, Path(logdir)
        self.records, self.loaded, self.nodes, self.handles = [], None, {}, []
        self.clip, self.meta, self.model_path = None, {}, None
        self.last_frame, self.clock, self.cursor = -1, time.monotonic(), 0.0
        self.last_scan, self.refresh_requested = 0.0, True
        server.scene.set_up_direction("+z")
        server.scene.add_grid("/ground", plane="xy", width=40, height=40, cell_size=0.25)
        vertices, faces = _lathe([(0, 0), (0.025, 0), (0.025, 1.0), (0, 1.0)], segments=12)
        self.goal_marker = server.scene.add_mesh_simple(
            "/replay/goal", vertices, faces, color=(30, 90, 255), visible=False)
        vertices, faces = _lathe([(0, 0.18), (0.025, 0.18), (0.025, 0.53), (0.07, 0.53), (0, 0.71)], segments=12)
        self.heading_marker = server.scene.add_mesh_simple(
            "/replay/heading", vertices[:, [2, 0, 1]], faces, color=(255, 15, 15), visible=False)
        self.exo_torque_markers = [
            server.scene.add_line_segments(
                f"/replay/exo_torque/{side}", np.zeros((32, 2, 3), dtype=np.float32),
                colors=(0, 255, 0), thickness=0.004, visible=False,
            )
            for side in ("right", "left")
        ]
        gui = server.gui
        self.task = gui.add_dropdown("任务", options=["暂无记录"], disabled=True)
        self.run = gui.add_dropdown("训练批次", options=["暂无记录"], disabled=True)
        self.checkpoint = gui.add_dropdown("Checkpoint", options=["暂无记录"], disabled=True)
        self.refresh = gui.add_button("刷新记录")
        self.playing = gui.add_checkbox("播放", initial_value=True)
        self.loop = gui.add_checkbox("循环", initial_value=True)
        self.speed = gui.add_slider("播放速度", min=0.1, max=2.0, step=0.1, initial_value=1.0)
        self.start = gui.add_number("起始帧", initial_value=0, min=0, step=1)
        self.length = gui.add_number("播放帧数", initial_value=frames, min=1, step=1)
        self.frame = gui.add_slider("当前帧", min=0, max=1, step=1, initial_value=0)
        self.reference = gui.add_checkbox("显示绿色参考", initial_value=True)
        self.markers = gui.add_checkbox("显示目标与骨盆朝向", initial_value=True)
        self.exo_torque = gui.add_checkbox("显示外骨骼膝力矩", initial_value=True, disabled=True)
        self.offset = gui.add_slider("参考横向偏移", min=0.0, max=3.0, step=0.1, initial_value=1.5)
        self.info = gui.add_markdown("等待训练保存轨迹。")

        @self.refresh.on_click
        def refresh(_):
            self.refresh_requested = True

    @staticmethod
    def _options(handle, options):
        options = tuple(options)
        if tuple(handle.options) != options:
            previous = handle.value
            handle.options = options
            handle.value = previous if previous in options else options[-1]
        handle.disabled = False

    def _select(self):
        if not self.records:
            return
        self._options(self.task, sorted({r["task"] for r in self.records}))
        tasks = [r for r in self.records if r["task"] == self.task.value]
        # Full relative run paths distinguish equal timestamps in different dirs.
        runs = {os.path.relpath(r["run_path"], self.logdir.resolve()): r["run_path"] for r in tasks}
        self._options(self.run, sorted(runs))
        selected = sorted((r for r in tasks if r["run_path"] == runs[self.run.value]), key=lambda r: r["checkpoint"])
        choices = {f"{r['checkpoint']} ({r['frames']} 帧)": r for r in selected}
        self._options(self.checkpoint, list(choices))
        path = choices[self.checkpoint.value]["path"]
        if self.loaded != path:
            self._load(path)

    def _load(self, path):
        clip, meta = load_clip(path)
        model_path = path.parent / "geometry.npz"
        if self.model_path != model_path:
            with np.load(model_path, allow_pickle=False) as model:
                if model["body_names"].tolist() != clip["body_names"].tolist():
                    raise ValueError("Recorded mesh/body order does not match the trajectory")
                for handle in reversed(self.handles):
                    handle.remove()
                self.handles, self.nodes = [], {}
                for role, color in (("robot", (135, 150, 180)), ("reference", (65, 200, 100))):
                    self.nodes[role] = []
                    for i in range(len(model["body_names"])):
                        name = f"/replay/{role}/body_{i}"
                        node = self.server.scene.add_frame(name, show_axes=False)
                        self.handles.append(node)
                        self.nodes[role].append(node)
                        if len(model[f"v{i}"]):
                            self.handles.append(self.server.scene.add_mesh_simple(
                                name + "/visual", model[f"v{i}"], model[f"f{i}"], color=color))
            self.model_path = model_path
        self.clip, self.meta, self.loaded = clip, meta, path
        torque_max = float(meta.get("exo_torque_max_nm", 5.0))
        self.exo_torque_max = torque_max if np.isfinite(torque_max) and torque_max > 0 else 5.0
        names = clip["body_names"].tolist()
        self.heading_body_index = names.index("pelvis") if "pelvis" in names else 0
        self.frame.max = max(1, len(clip["poses"]) - 1)
        self.frame.value, self.start.value = 0, 0
        self.last_frame, self.cursor = -1, 0.0
        self.reference.disabled = "reference_poses" not in clip
        self.exo_torque_body_indices = []
        if "exo_torques" in clip:
            names = clip["body_names"].tolist()
            knee_names = clip["exo_knee_body_names"].tolist()
            if all(name in names for name in knee_names):
                self.exo_torque_body_indices = [names.index(name) for name in knee_names]
        self.exo_torque.disabled = not self.exo_torque_body_indices
        if self.exo_torque.disabled:
            for marker in self.exo_torque_markers:
                marker.visible = False
        self.info.content = (
            f"**{meta['task']}** · checkpoint **{meta['checkpoint']}**\n\n"
            f"环境 {meta['env_id']} · {len(clip['poses'])} 帧 · {1 / meta['dt']:.1f} Hz\n\n"
            f"训练步 {meta['start_step']}–{meta['end_step']}，checkpoint 后的训练片段。"
            "绿色模型独立循环，未与策略逐帧配对。"
        )
        # Camera follows the origin-aligned initial pose, with a fixed ground.
        if hasattr(self.server, "initial_camera"):
            self.server.initial_camera.position = (3.0, -4.0, 2.0)
            self.server.initial_camera.look_at = (0.0, 0.6, 0.8)

    def update(self, now=None):
        now = time.monotonic() if now is None else now
        if self.refresh_requested or now - self.last_scan > 5.0:
            self.records = scan_recordings(self.logdir)
            self.last_scan, self.refresh_requested = now, False
        self._select()
        elapsed, self.clock = max(0, now - self.clock), now
        if self.clip is None:
            return
        count = len(self.clip["poses"])
        start = min(max(0, int(self.start.value)), count - 1)
        length = min(max(1, int(self.length.value)), count - start)
        end = start + length
        selected = int(self.frame.value)
        if selected != self.last_frame:
            self.cursor = float(min(max(selected, start), end - 1))
        if not start <= self.cursor < end:
            self.cursor = float(start)
        if self.playing.value:
            self.cursor += elapsed * float(self.speed.value) / self.meta["dt"]
            if self.cursor >= end:
                if self.loop.value:
                    self.cursor = start + (self.cursor - start) % length
                else:
                    self.cursor = float(end - 1)
                    self.playing.value = False
        frame = int(self.cursor)
        self.frame.value, self.last_frame = frame, frame
        with self.server.atomic():
            for role, key in (("robot", "poses"), ("reference", "reference_poses")):
                visible = key in self.clip and (role == "robot" or self.reference.value)
                for i, node in enumerate(self.nodes[role]):
                    node.visible = bool(visible and (role == "robot" or self.clip["reference_mask"][i]))
                    if not node.visible:
                        continue
                    pose = self.clip[key][frame, i]
                    position = pose[:3].copy()
                    position[:2] -= self.clip[key][0, 0, :2]
                    if role == "reference":
                        position[1] += self.offset.value
                    node.position = tuple(position)
                    node.wxyz = tuple(pose[3:] / np.linalg.norm(pose[3:]))
            self.goal_marker.visible = self.markers.value and "goal_positions" in self.clip
            if self.goal_marker.visible:
                position = self.clip["goal_positions"][frame].copy()
                position[:2] -= self.clip["poses"][0, 0, :2]
                self.goal_marker.position = tuple(position)
            self.heading_marker.visible = self.markers.value
            if self.heading_marker.visible:
                pose = self.clip["poses"][frame, self.heading_body_index]
                position = pose[:3].copy()
                position[:2] -= self.clip["poses"][0, 0, :2]
                w, x, y, z = pose[3:] / np.linalg.norm(pose[3:])
                heading = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                self.heading_marker.position = tuple(position)
                self.heading_marker.wxyz = (np.cos(heading / 2), 0., 0., np.sin(heading / 2))
            torque_enabled = self.exo_torque.value and bool(self.exo_torque_body_indices)
            for side, (marker, body_index) in enumerate(
                zip(self.exo_torque_markers, self.exo_torque_body_indices)
            ):
                torque = float(self.clip["exo_torques"][frame, side])
                marker.visible = torque_enabled and abs(torque) > 1e-4
                if marker.visible:
                    pose = self.clip["poses"][frame, body_index]
                    marker.points = _torque_ring_segments(
                        pose, torque, self.clip["poses"][0, 0, :2], self.exo_torque_max
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logdir", type=Path, default=Path("logs/skrl"))
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--frames", type=int, default=150, help="Initial playback window, capped by recorded length")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    try:
        import viser
    except ImportError:
        parser.exit(1, "Viewing requires numpy and viser: python -m pip install 'viser>=1.0.30,<2'\n")
    server = viser.ViserServer(host=args.host, port=args.port)
    try:
        viewer = ReplayViewer(server, args.logdir, frames=args.frames)
        print(f"Replay: http://{args.host}:{server.get_port()}  logs={args.logdir.resolve()}")
        while True:
            try:
                viewer.update()
            except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
                viewer.info.content = f"无法加载记录：{exc}"
            time.sleep(1.0 / 60)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
