# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Human asset for the 19-DOF assembly with explicitly modeled knee exoskeletons.

The USD contains a 17-DOF human and two separate 1-DOF exoskeleton
articulations. The task registers the latter at ``Exoskeleton/{r,l}``.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass


@configclass
class HumanoidSkeletonExo19Cfg(ArticulationCfg):
    """Human articulation and the two separately actuated exoskeleton knees."""

    exoskeleton_right: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot/Exoskeleton/r",
        articulation_root_prim_path="/thigh_rod",
        spawn=None,
        init_state=ArticulationCfg.InitialStateCfg(),
        actuators={
            "knee": ImplicitActuatorCfg(
                joint_names_expr=["exo_knee_y_r"],
                stiffness=0.0,
                damping=0.0,
                effort_limit_sim=60.0,
            ),
        },
    )
    exoskeleton_left: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot/Exoskeleton/l",
        articulation_root_prim_path="/thigh_rod",
        spawn=None,
        init_state=ArticulationCfg.InitialStateCfg(),
        actuators={
            "knee": ImplicitActuatorCfg(
                joint_names_expr=["exo_knee_y_l"],
                stiffness=0.0,
                damping=0.0,
                effort_limit_sim=60.0,
            ),
        },
    )


HUMANOID_SKELETON_EXO_19_CFG = HumanoidSkeletonExo19Cfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        # usd_path=(
        #     "/home/hy/workspace/humanoid-exo_model/usd/"
        #     "walk_exo_skeleton_body_usd_collision/walk_exo_skeleton_body_usd_collision.usd"
        # ),
        usd_path="source/isaaclab_exo_rl/assets/walk_exo_skeleton_body_usd_collision/walk_exo_skeleton_body_usd_collision.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=None,
            max_depenetration_velocity=10.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=2,
            sleep_threshold=0.005,
            stabilization_threshold=0.001,
        ),
        copy_from_source=False,
    ),
    articulation_root_prim_path="/pelvis/pelvis",
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.05),
        rot=(1, 0, 0, 0),
        joint_pos={".*": 0.0},
    ),
    actuators={
        "body": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            stiffness={
                "hip_x_[rl]": 80.0,
                "hip_y_[rl]": 150.0,
                "hip_z_[rl]": 60.0,
                "knee_y_[rl]": 160.0,
                "ankle_x_[rl]": 40.0,
                "ankle_y_[rl]": 100.0,
                "ankle_z_[rl]": 25.0,
                "back_x": 75.0,
                "back_y": 100.0,
                "back_z": 75.0,
            },
            damping={
                "hip_x_[rl]": 8.0,
                "hip_y_[rl]": 15.0,
                "hip_z_[rl]": 6.0,
                "knee_y_[rl]": 12.0,
                "ankle_x_[rl]": 4.0,
                "ankle_y_[rl]": 10.0,
                "ankle_z_[rl]": 3.0,
                "back_x": 6.0,
                "back_y": 10.0,
                "back_z": 6.0,
            },
            velocity_limit_sim={".*": 50.0},
        ),
    },
)
