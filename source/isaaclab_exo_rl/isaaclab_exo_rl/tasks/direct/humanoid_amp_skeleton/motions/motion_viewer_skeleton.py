# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play skeleton17 GMR NPZ motions as body-origin points using Matplotlib."""

from __future__ import annotations

import matplotlib
import matplotlib.animation
import numpy as np
import torch

try:
    from .motion_loader_skeleton import MotionLoaderSkeleton
except ImportError:
    from motion_loader_skeleton import MotionLoaderSkeleton


DEFAULT_MJCF_FILE = "/home/hy/workspace/humanoid-exo_model/mjcf/walk_skeleton_body_usd_collision.xml"


class MotionViewerSkeleton:
    """Visualize GMR skeleton17 motions with the official viewer's drawing structure."""

    def __init__(
        self,
        motion_file: str,
        device: torch.device | str = "cpu",
        render_scene: bool = False,
        *,
        mjcf_file: str = DEFAULT_MJCF_FILE,
    ) -> None:
        """Load a GMR NPZ and the matching MJCF used to generate it.

        ``render_scene`` keeps the whole motion in view; otherwise the view follows
        the current pose. Playback uses the FPS stored in the NPZ.
        """
        self._figure = None
        self._figure_axes = None
        self._render_scene = render_scene
        self._motion_loader = MotionLoaderSkeleton(
            motion_file=motion_file, device=device, mjcf_file=mjcf_file
        )
        self._num_frames = self._motion_loader.num_frames
        self._current_frame = 0
        self._body_positions = self._motion_loader.body_positions.cpu().numpy()

        print(f"FPS: {1.0 / self._motion_loader.dt:g}")
        print(f"DOFs: {self._motion_loader.num_dofs}, bodies: {self._motion_loader.num_bodies}")
        print("\nBody")
        for i, name in enumerate(self._motion_loader.body_names):
            minimum = np.min(self._body_positions[:, i], axis=0).round(decimals=2)
            maximum = np.max(self._body_positions[:, i], axis=0).round(decimals=2)
            print(f"  |-- [{name}] minimum position: {minimum}, maximum position: {maximum}")

    def _drawing_callback(self, frame: int) -> None:
        """Draw the requested frame, including repeated initialization callbacks."""
        self._current_frame = frame
        vertices = self._body_positions[frame]
        self._figure_axes.clear()
        self._figure_axes.scatter(*vertices.T, color="black", depthshade=False)

        if self._render_scene:
            minimum = np.min(self._body_positions.reshape(-1, 3), axis=0)
            maximum = np.max(self._body_positions.reshape(-1, 3), axis=0)
            center = 0.5 * (maximum + minimum)
            diff = np.maximum(0.75 * (maximum - minimum), 1e-3)
        else:
            minimum = np.min(vertices, axis=0)
            maximum = np.max(vertices, axis=0)
            center = 0.5 * (maximum + minimum)
            diff = np.full(3, max(0.75 * np.max(maximum - minimum).item(), 1e-3))

        self._figure_axes.set_xlim((center[0] - diff[0], center[0] + diff[0]))
        self._figure_axes.set_ylim((center[1] - diff[1], center[1] + diff[1]))
        self._figure_axes.set_zlim((center[2] - diff[2], center[2] + diff[2]))
        self._figure_axes.set_box_aspect(aspect=diff / diff[0])
        x, y = np.meshgrid([center[0] - diff[0], center[0] + diff[0]], [center[1] - diff[1], center[1] + diff[1]])
        self._figure_axes.plot_surface(x, y, np.zeros_like(x), color="green", alpha=0.2)
        self._figure_axes.set_xlabel("X")
        self._figure_axes.set_ylabel("Y")
        self._figure_axes.set_zlabel("Z")
        self._figure_axes.set_title(f"frame: {frame}/{self._num_frames - 1}")

    def show(self) -> None:
        """Show the looping animation using the selected Matplotlib backend."""
        # Defer pyplot so the CLI can select its backend before creating figures.
        import matplotlib.pyplot as plt

        self._figure = plt.figure()
        self._figure_axes = self._figure.add_subplot(projection="3d")
        self._animation = matplotlib.animation.FuncAnimation(
            fig=self._figure,
            func=self._drawing_callback,
            frames=self._num_frames,
            interval=1000 * self._motion_loader.dt,
            cache_frame_data=False,
        )
        plt.show()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--file", type=str, required=True, help="GMR skeleton17 NPZ motion file")
    parser.add_argument("--mjcf", type=str, default=DEFAULT_MJCF_FILE, help="Matching MJCF used to generate the motion")
    parser.add_argument("--render-scene", action="store_true", help="Keep the whole motion in view")
    parser.add_argument("--matplotlib-backend", type=str, default="TkAgg", help="Matplotlib interactive backend")
    args = parser.parse_args()

    matplotlib.use(args.matplotlib_backend)
    viewer = MotionViewerSkeleton(args.file, render_scene=args.render_scene, mjcf_file=args.mjcf)
    viewer.show()
