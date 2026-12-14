# Copyright (c) 2026
# SPDX-License-Identifier: BSD-3-Clause

"""Render-only knee torque rings for the exoskeleton task."""

from __future__ import annotations

import weakref

import torch
from pxr import Gf, UsdGeom

from isaaclab.utils.math import quat_apply


class ExoKneeTorqueMarker:
    """Draw one green, knee-axis ring per leg, updated at most 30 Hz."""

    MAX_TORQUE = 5.0
    MAX_RADIUS = 0.10  # 显示半径
    LINE_WIDTH = 0.004
    SEGMENTS = 32

    def __init__(self, env):
        self.env = weakref.proxy(env)
        self.last_time = -float("inf")
        self.visible = False
        angles = torch.arange(self.SEGMENTS, device=env.device, dtype=torch.float32) * (
            2.0 * torch.pi / self.SEGMENTS
        )
        self.unit_ring = torch.stack((torch.cos(angles), torch.zeros_like(angles), torch.sin(angles)), dim=-1)

        stage = env.sim.stage
        # Batch both rings in one prim to avoid the RTX conflict between curves.
        self.curve = UsdGeom.BasisCurves.Define(stage, "/World/Visuals/ExoKneeTorques")
        self.curve.CreateTypeAttr(UsdGeom.Tokens.linear)
        self.curve.CreateWrapAttr(UsdGeom.Tokens.periodic)
        self.curve.CreateCurveVertexCountsAttr([self.SEGMENTS, self.SEGMENTS])
        self.curve.CreatePointsAttr([Gf.Vec3f(0.0)] * (2 * self.SEGMENTS))
        self.curve.CreateWidthsAttr([self.LINE_WIDTH])
        self.curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        self.curve.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(0.0, 1.0, 0.0)])
        self.curve.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)

        env.sim.add_render_callback("exo_knee_torque_marker", self.update)

    def update(self, event):
        env = self.env
        if not env.robot.is_initialized or not env.sim.is_playing() or not hasattr(env, "exo_effort"):
            return
        now = env.sim.current_time
        if 0.0 <= now - self.last_time < 1.0 / 30.0 - 1e-9:
            return
        self.last_time = now

        data = env.robot.data
        env_id = 0
        torques = env.exo_effort[env_id].abs()
        is_visible = bool((torques > 1e-4).any())
        if is_visible:
            points = []
            for index, torque in enumerate(torques):
                radius = (torque / self.MAX_TORQUE).clamp(0.0, 1.0) * self.MAX_RADIUS
                radius = torch.where(torque > 1e-4, radius, 0.0)
                local_points = self.unit_ring * radius
                body_index = env.exo_knee_body_indices[index]
                quaternion = data.body_quat_w[env_id, body_index].expand(self.SEGMENTS, 4)
                world_points = quat_apply(quaternion, local_points)
                world_points += data.body_pos_w[env_id, body_index]
                points.extend(Gf.Vec3f(*point) for point in world_points.cpu().tolist())
            self.curve.GetPointsAttr().Set(points)
        if self.visible != is_visible:
            self.curve.GetVisibilityAttr().Set(
                UsdGeom.Tokens.inherited if is_visible else UsdGeom.Tokens.invisible
            )
            self.visible = is_visible
