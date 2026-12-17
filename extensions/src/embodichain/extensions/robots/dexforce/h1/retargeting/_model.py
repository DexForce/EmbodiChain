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

"""Fixed coordinate conventions and the matching H1 simulation model."""

from __future__ import annotations

from collections import Counter
from copy import copy
from pathlib import Path
from typing import NamedTuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import mujoco as mj

__all__: list[str] = []

FPS = 50
DT = 1 / FPS
SUBSTEPS = (0.25, 0.5, 0.75)
MAX_JOINT_SPEED = 20.0  # rad/s
MAX_PENETRATION = 1e-4  # m

# Joint slices below exclude the floating base in both qpos and qvel.
ROOT_Q = 7
ROOT_V = 6
DOF = 31
NQ = ROOT_Q + DOF
NV = ROOT_V + DOF
HEAD = slice(0, 2)
WAIST = slice(16, 19)


class Side(NamedTuple):
    """One side of the torso-rooted H1, in the compiled joint order."""

    name: str
    arm: slice
    leg: slice
    sign: int  # positive lateral direction on the left

    @property
    def shoulder_roll(self) -> int:
        return self.arm.start + 1

    @property
    def hip_roll(self) -> int:
        return self.leg.start + 1

    @property
    def hip_yaw(self) -> int:
        return self.leg.start + 2


SIDES = (
    Side("left", slice(2, 9), slice(19, 25), 1),
    Side("right", slice(9, 16), slice(25, 31), -1),
)

# Dimensions in metres for the prepared pair of robots.
ARM_LINK = 0.256
LEG_LINK = 0.32
SCALE = 2 * LEG_LINK / 0.654162  # neutral hip-to-ankle length ratio


def unit(v: np.ndarray) -> np.ndarray:
    """Normalize a batch of vectors or quaternions along the last axis."""
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-8)


def build_model(urdf: Path | None) -> tuple[mj.MjModel, tuple[str, ...]]:
    """Compile the same spherical soles and self-contact filters as training."""
    import mujoco as mj
    from dexsim.engine.newton_physics.backend_registry import get_newton_backend
    from embodichain.extensions.robots.dexforce.h1.motion import h1_motion_robot_cfg
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import RenderCfg, NewtonPhysicsCfg

    robot = h1_motion_robot_cfg(
        foot_collision="spheres",
        fpath=str(urdf.expanduser().resolve()) if urdf else None,
    )
    groups = {"head": HEAD, "waist": WAIST}
    for side in SIDES:
        groups[f"{side.name}_arm"] = side.arm
        groups[f"{side.name}_leg"] = side.leg
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=1,
            enable_ground_plane=True,
            startup_summary="off",
            render_cfg=RenderCfg(renderer="no-render"),
            physics_cfg=NewtonPhysicsCfg(
                physics_dt=DT / (1 + len(SUBSTEPS)),
                num_substeps=1,
                use_cuda_graph=False,
                solver_cfg={"solver_type": "dexuni"},
            ),
        )
    )
    try:
        sim.add_robot(cfg=robot)
        sim.prepare()
        backend = get_newton_backend(sim.get_world())
        model = copy(backend.mujoco_solver.mj_model)
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()
    actual = tuple(
        model.joint(i).name.removeprefix("arena_0_") for i in range(1, model.njnt)
    )
    shapes = Counter(mj.mjtGeom(int(kind)) for kind in model.geom_type)
    expected = {
        mj.mjtGeom.mjGEOM_PLANE: 1,
        mj.mjtGeom.mjGEOM_CAPSULE: 17,
        mj.mjtGeom.mjGEOM_SPHERE: 20,
    }
    if (model.nq, model.nv) != (NQ, NV) or shapes != expected:
        raise ValueError("Expected floating H1 with 17 capsules and 20 foot pads")
    for group, columns in groups.items():
        if actual[columns] != tuple(robot.control_parts[group]):
            raise ValueError(f"Unexpected H1 joint order for {group}")
    return model, actual
