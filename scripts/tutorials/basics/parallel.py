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

"""Measure four drops in parallel, then reset only two arenas."""

from __future__ import annotations

import torch

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.shapes import CubeCfg

TABLE_Z = 0.40
SIDE = 0.05
# Contact time constant (s) and damping ratio on both sides of the contact.
DROP_SOLREF = (0.0021, 2.0)

TABLE_CFG = RigidObjectCfg(
    uid="table",
    body_type="static",
    shape=CubeCfg(size=[1.2, 1.0, 0.04]),
    init_pos=[0.3, 0.0, TABLE_Z - 0.02],
    attrs=RigidBodyPhysicsCfg(
        material_props=NewtonRigidBodyMaterialCfg(
            dynamic_friction=0.1, solref=DROP_SOLREF
        ),
    ),
)
CUBE_CFG = RigidObjectCfg(
    uid="cube",
    body_type="dynamic",
    shape=CubeCfg(size=[SIDE] * 3),
    init_pos=[0.5, 0.1, TABLE_Z + 0.20],
    attrs=RigidBodyPhysicsCfg(
        material_props=NewtonRigidBodyMaterialCfg(solref=DROP_SOLREF),
    ),
)
START_HEIGHTS = [0.50, 0.60, 0.70, 0.80]


def main() -> None:
    """Measure the first arrival in each arena and reset two rows."""
    sim_cfg = SimulationManagerCfg(
        headless=True,
        startup_summary="off",
        enable_ground_plane=False,
        num_envs=4,
        arena_space=2.0,
        physics_cfg=NewtonPhysicsCfg(
            device="cpu", physics_dt=0.01, use_cuda_graph=False
        ),
        render_cfg=RenderCfg(renderer="no-render"),
    )
    with SimulationManager(sim_cfg) as sim:
        sim.add_rigid_object(cfg=TABLE_CFG)
        cube = sim.add_rigid_object(cfg=CUBE_CFG)
        sim.prepare()

        # Each row holds the pose in one arena, with Z in column 2.
        poses = cube.get_local_pose().clone()
        poses[:, 2] = torch.tensor(START_HEIGHTS)
        cube.set_local_pose(poses)
        print("Starting heights (m)", cube.get_local_pose()[:, 2])

        threshold = TABLE_Z + SIDE / 2 + 0.001
        arrival = torch.full((sim.num_envs,), -1)
        for step in range(1, 61):
            sim.update(step=1)
            near_table = cube.get_local_pose()[:, 2] <= threshold
            arrival[near_table & (arrival == -1)] = step
        print("First step near the table", arrival.tolist())
        print("Settled heights (m)", cube.get_local_pose()[:, 2])

        reset_rows = [1, 3]
        sim.reset_objects_state(env_ids=reset_rows)
        print(f"After resetting rows {reset_rows} (m)", cube.get_local_pose()[:, 2])


if __name__ == "__main__":
    main()
