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

"""Seeded parallel rigid drops with per-arena starts and density variants."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from embodichain.lab.sim.cfg import (
    NewtonPhysicsCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    MassPropertiesCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.shapes import CubeCfg
from embodichain.lab.sim.sim_manager import SimulationManager, SimulationManagerCfg


def simulate(out: Path, worlds: int) -> None:
    """Run the 2-second upstream drop protocol and check world-local poses."""
    starts = 0.002 * (np.arange(worlds) % 21 - 10)
    densities = np.random.default_rng(7).uniform(1400.0, 1800.0, worlds)

    def row(i: int) -> RigidObjectCfg:
        return RigidObjectCfg(
            uid="box",
            body_type="dynamic",
            shape=CubeCfg(size=(0.05,) * 3),
            init_pos=(float(starts[i]), 0, 0.3),
            attrs=RigidBodyPhysicsCfg(
                mass_props=MassPropertiesCfg(mass=float(densities[i] * 0.05**3))
            ),
        )

    cfg = row(0)
    cfg.env_variants = {i: row(i) for i in range(worlds)}
    sim = SimulationManager(
        SimulationManagerCfg(
            device="cuda:0",
            num_envs=worlds,
            arena_space=0.0,
            headless=True,
            render_cfg=RenderCfg(renderer="no-render"),
            physics_cfg=NewtonPhysicsCfg(
                device="cuda:0",
                physics_dt=0.01,
                num_substeps=4,
                collision_cfg=None,
                use_cuda_graph=False,
                solver_cfg={"solver_type": "alloy"},
            ),
        )
    )
    try:
        box = sim.add_rigid_object(cfg)
        sim.prepare()
        sim.update(step=1, render_final_step=False)
        poses = [box.get_local_pose().cpu().numpy().copy()]
        for _ in range(40):
            sim.update(step=5, render_final_step=False)
            poses.append(box.get_local_pose().cpu().numpy().copy())
        poses = np.stack(poses)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(
            out / "traj.npz", t=np.arange(41) * 0.05, poses=poses, densities=densities
        )
        if not np.allclose(poses[0, :, 0], starts, atol=0.0001) or not np.allclose(
            poses[-1, :, 2], 0.025, atol=0.005
        ):
            raise RuntimeError(
                "World start offsets or resting heights differ from the drop contract"
            )
        print("worlds", worlds, "rest_z_mean", poses[-1, :, 2].mean())
    finally:
        sim.destroy(exit_process=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worlds", type=int, default=16)
    args = parser.parse_args()
    simulate(args.out, args.worlds)
