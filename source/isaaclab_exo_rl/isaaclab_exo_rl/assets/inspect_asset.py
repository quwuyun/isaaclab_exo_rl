# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Load an asset on a ground plane and print its initialized properties.

Run with Isaac Lab Python. Select an exported config with
``--asset HUMANOID_SKELETON_17_CFG`` or ``--asset HUMANOID_28_CFG``.
``--headless`` prints the report, steps once, and exits; ``--steps N``
sets a finite simulation length, including with the GUI.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--asset", default="HUMANOID_SKELETON_17_CFG", help="Config name exported by assets.")
parser.add_argument("--steps", type=int, default=None, help="Number of physics steps before exiting.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.steps is not None and args.steps < 0:
    parser.error("--steps must be nonnegative")
app = AppLauncher(args).app

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation

from isaaclab_exo_rl import assets


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device=args.device))
    robot = Articulation(getattr(assets, args.asset).replace(prim_path="/World/Robot"))

    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/Ground", ground)
    light = sim_utils.DomeLightCfg(intensity=2000.0)
    light.func("/World/Light", light)
    sim.set_camera_view((3.0, 3.0, 2.0), (0.0, 0.0, 1.0))
    sim.reset()

    state = robot.data.default_root_state
    robot.write_root_link_pose_to_sim(state[:, :7])
    robot.write_root_com_velocity_to_sim(state[:, 7:])
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    robot.reset()
    robot.set_joint_position_target(robot.data.default_joint_pos)
    robot.set_joint_velocity_target(robot.data.default_joint_vel)
    sim.forward()
    robot.update(sim.get_physics_dt())

    print(f"\nAsset: {args.asset}\nUSD: {robot.cfg.spawn.usd_path}")
    print(f"Joint count (active DOFs): {robot.num_joints}")
    print("kp: N*m/rad, kd: N*m*s/rad, position: rad, effort limit: N*m, velocity limit: rad/s")
    print("target_min/max are soft position limits; policy action bounds are defined by the environment.")
    columns = ("kp", "kd", "q_min", "q_max", "target_min", "target_max", "effort_max", "vel_max")
    print(f"{'idx':>3} {'joint':<20}" + "".join(f" {name:>10}" for name in columns))
    data = robot.data
    for i, name in enumerate(robot.joint_names):
        values = (
            data.joint_stiffness[0, i],
            data.joint_damping[0, i],
            *data.joint_pos_limits[0, i],
            *data.soft_joint_pos_limits[0, i],
            data.joint_effort_limits[0, i],
            data.joint_vel_limits[0, i],
        )
        print(f"{i:3d} {name:<20}" + "".join(f" {float(value):10.4f}" for value in values))

    print(f"\nBody count: {robot.num_bodies}")
    for i, name in enumerate(robot.body_names):
        print(f"{i:3d} {name}")
    print("\nInitial body link heights (world z, m; before physics stepping):")
    for name in ("pelvis", "torso"):
        if name in robot.body_names:
            index = robot.body_names.index(name)
            print(f"{name}: {float(data.body_link_pos_w[0, index, 2]):.6f}")

    max_steps = args.steps if args.steps is not None else (1 if args.headless else None)
    step = 0
    while app.is_running() and (max_steps is None or step < max_steps):
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim.get_physics_dt())
        step += 1


if __name__ == "__main__":
    try:
        main()
    finally:
        sim_utils.SimulationContext.clear_instance()
        app.close()
