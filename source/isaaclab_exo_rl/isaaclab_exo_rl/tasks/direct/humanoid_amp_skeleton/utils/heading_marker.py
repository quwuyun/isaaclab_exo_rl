# Copyright (c) 2026
# SPDX-License-Identifier: BSD-3-Clause

"""A render-only pelvis heading arrow shared by the skeleton tasks."""

import weakref

import torch

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg


class HeadingMarker:
    """Two instanced visual primitives, updated at at most 30 Hz of simulation time."""

    def __init__(self, env):
        self.env = weakref.proxy(env)
        self.last_time = -float("inf")
        material = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.05, 0.05))
        self.marker = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/PelvisHeading",
                markers={
                    "shaft": sim_utils.CylinderCfg(radius=0.025, height=0.35, axis="X", visual_material=material),
                    "tip": sim_utils.ConeCfg(radius=0.07, height=0.18, axis="X", visual_material=material),
                },
            )
        )
        self.marker.set_visibility(False)
        self.indices = [0] * env.num_envs + [1] * env.num_envs
        # SimulationContext clears render subscriptions when the environment closes.
        env.sim.add_render_callback("skeleton_heading_marker", self.update)

    def update(self, event):
        env = self.env
        if not env.robot.is_initialized or not env.sim.is_playing():
            return
        now = env.sim.current_time
        if 0.0 <= now - self.last_time < 1.0 / 30.0 - 1e-9:
            return
        self.last_time = now
        # Root link is pelvis; project its local +X direction onto the ground.
        data = env.robot.data
        w, x, y, z = data.root_link_quat_w.unbind(dim=-1)
        heading = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        direction = torch.stack((torch.cos(heading), torch.sin(heading), torch.zeros_like(heading)), dim=-1)
        positions = torch.cat((data.root_link_pos_w + 0.355 * direction, data.root_link_pos_w + 0.62 * direction))
        orientations = torch.stack(
            (torch.cos(heading / 2.0), torch.zeros_like(heading), torch.zeros_like(heading), torch.sin(heading / 2.0)),
            dim=-1,
        ).repeat(2, 1)
        self.marker.set_visibility(True)
        self.marker.visualize(translations=positions, orientations=orientations, marker_indices=self.indices)
