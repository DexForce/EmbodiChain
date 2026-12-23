# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Mount the two hands and stage the transfer object."""

from __future__ import annotations

import argparse

from embodichain.data import get_data_path
from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.cfg import RigidObjectCfg
from embodichain.lab.sim.shapes import CubeCfg, MeshCfg, MeshCollisionCfg
from embodichain.lab.sim.objects import Robot, RigidObject
from embodichain.extensions.robots._manipulation.contacts import (
    configure_newton_gripper_contacts,
    create_tutorial_rigid_body_physics,
)
from embodichain.extensions.robots._manipulation.dual import (
    create_dual_tutorial_robot_cfg,
)

if __package__:
    from ._lesson import lesson_parser
else:
    try:
        from _lesson import lesson_parser
    except ModuleNotFoundError:
        from scripts.tutorials.atomic_skill._lesson import lesson_parser

VERTICAL_OBJECT_MESH_PATH = "SodaCan/simple_cola_can.obj"
HORIZONTAL_OBJECT_MESH_PATH = "CoordinatedPlacementAndPickment/pencil.glb"
VERTICAL_OBJECT_SCALE = (0.56, 0.56, 0.56)
HORIZONTAL_OBJECT_SCALE = (2.0, 2.0, 2.0)
SUPPORT_SURFACE_Z = 0.50
SUPPORT_SURFACE_SIZE = (0.8, 1.2, 0.02)
SUPPORT_SURFACE_CENTER = (
    0.0,
    0.0,
    SUPPORT_SURFACE_Z - 0.5 * SUPPORT_SURFACE_SIZE[2],
)

# --- Adjustable scene placeholders -----------------------------------------
# The object starts on one side and is delivered to the other. HandOver chooses
# the nearer arm for pickup and computes the middle handover position itself.
OBJECT_INIT_XY = (0.0, 0.02)
OBJECT_ROT_VERTICAL = (90.0, 0.0, 0.0)
# Align the pencil's long axis (local Y) with the two arms. Its +Z face
# rests on the table, 33.75 mm from the mesh origin at this scale.
OBJECT_ROT_HORIZONTAL = (0.0, 180.0, 0.0)
HORIZONTAL_START_HEIGHT = 0.038
HORIZONTAL_RELEASE_CLEARANCE = 0.012
FINAL_OBJECT_XYZ = (0.0, -0.2, 0.6)
# ---------------------------------------------------------------------------

# Calibrated master angle; signed joint commands follow the URDF mimic directions.
HAND_CLOSE_QPOS = 0.5
HANDOVER_GRIPPER_MODEL = {
    "model_id": "robotiq_2f_140",
    "min_opening_width": 0.005,
    "max_opening_width": 0.140,
}
HORIZONTAL_HAND_CLOSE_QPOS = 0.025
HORIZONTAL_GRIPPER_MODEL = {
    "model_id": "dh_pgc_140_50",
    "min_opening_width": 0.002,
    "max_opening_width": 0.050,
}
HANDOVER_RECORD_LOOK_AT = (
    (-1.0, 0.2, 1.8),
    (-0.4, 0.0, 0.7),
    (0.0, 0.0, 1.0),
)


def parse_arguments() -> argparse.Namespace:
    """Choose an object and the corresponding pair of grippers."""
    parser = lesson_parser("Transfer a soda can or a horizontal stick.")
    parser.add_argument("--is_horizontal", action="store_true")
    parser.add_argument("--grasp_approach_samples", type=int, default=4)
    parser.add_argument("--affordance_branches", type=int)
    parser.add_argument("--sampling_seed", type=int, default=0)
    parser.add_argument("--sampling_attempt", type=int, default=0)
    parser.set_defaults(n_sample=256)
    args = parser.parse_args()
    if args.affordance_branches is None:
        args.affordance_branches = args.num_envs
    if args.affordance_branches < 1 or args.num_envs not in (
        1,
        args.affordance_branches,
    ):
        parser.error(
            "Choose a positive branch count matching --num_envs or leave --num_envs at 1."
        )
    if min(args.sampling_seed, args.sampling_attempt) < 0:
        parser.error("Sampling seed and attempt must be nonnegative.")
    args.num_envs = args.affordance_branches
    return args


def create_dual_robot(
    sim: SimulationManager,
    robot_type: str,
    *,
    is_horizontal: bool = False,
) -> Robot:
    """Mount PGC-140-50 for the stick, or Robotiq 2F-140 for the soda can."""
    cfg = create_dual_tutorial_robot_cfg(
        robot_type=robot_type,
        uid=f"Dual{robot_type.title()}HandOver",
        urdf_name=f"dual_{robot_type}_hand_over",
        gripper="pgc_140_50" if is_horizontal else "robotiq_2f_140",
        solver="pytorch" if robot_type == "franka" else "ur",
        ur_ik_nearest_weight=(1.0, 4.0, 1.0, 1.0, 1.0, 1.0),
        hand_stiffness=1e3,
        hand_damping=1e2,
        hand_max_effort=1e4,
    )
    configure_newton_gripper_contacts(sim, cfg)
    if sim.is_newton_backend:
        cfg.root_props.newton_mimic_stabilizer = True
    return sim.add_robot(cfg=cfg)


def create_support_surface(sim: SimulationManager) -> RigidObject:
    """Create the support slab at the calibrated height."""
    return sim.add_rigid_object(
        RigidObjectCfg(
            uid="support_surface",
            shape=CubeCfg(size=list(SUPPORT_SURFACE_SIZE)),
            body_type="static",
            init_pos=list(SUPPORT_SURFACE_CENTER),
            attrs=create_tutorial_rigid_body_physics(
                mass=10.0, dynamic_friction=0.9, static_friction=0.95, restitution=0.01
            ),
        )
    )


def create_handover_object(
    sim: SimulationManager,
    args: argparse.Namespace | None = None,
) -> RigidObject:
    """Create the mode-specific mesh object on the support surface."""
    is_horizontal = bool(getattr(args, "is_horizontal", False))
    mesh_path = (
        HORIZONTAL_OBJECT_MESH_PATH if is_horizontal else VERTICAL_OBJECT_MESH_PATH
    )
    body_scale = HORIZONTAL_OBJECT_SCALE if is_horizontal else VERTICAL_OBJECT_SCALE
    start_height = HORIZONTAL_START_HEIGHT if is_horizontal else 0.12
    return sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid="handover_object",
            shape=MeshCfg(
                fpath=get_data_path(mesh_path),
                compute_uv=False,
                collision=MeshCollisionCfg(
                    approximation="convex_decomposition",
                    max_hulls=16,
                ),
            ),
            attrs=create_tutorial_rigid_body_physics(
                mass=0.01,
                dynamic_friction=0.97,
                static_friction=0.99,
                angular_damping=1.0,
                linear_damping=0.5,
                contact_offset=0.001,
                rest_offset=0.0,
                restitution=0.01,
                min_position_iters=32,
                min_velocity_iters=8,
                max_depenetration_velocity=2.0,
                newton_contact=sim.is_newton_backend,
            ),
            init_pos=[*OBJECT_INIT_XY, SUPPORT_SURFACE_Z + start_height],
            init_rot=(OBJECT_ROT_HORIZONTAL if is_horizontal else OBJECT_ROT_VERTICAL),
            body_scale=body_scale,
        )
    )
