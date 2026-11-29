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

"""Reproduce Alloy examples/api/01_drop_box.py through EmbodiChain."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from embodichain.lab.sim.cfg import (
    MassPropertiesCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.shapes import CubeCfg, SphereCfg
from embodichain.lab.sim.sim_manager import SimulationManager, SimulationManagerCfg


def simulate(out: Path, device: str = "cpu", *, bare_table: bool = False) -> None:
    """Drop an 8 cm box and save poses in the upstream trajectory convention."""
    dt = 0.01 if bare_table else 0.005
    steps = 100 if bare_table else 300
    table_size = (0.4, 0.4, 0.3) if bare_table else (0.8, 0.8, 0.7)
    shape = SphereCfg(radius=0.03) if bare_table else CubeCfg(size=(0.08,) * 3)
    uid = "ball" if bare_table else "box"
    start = (0.05, 0, 0.6) if bare_table else (0, 0, 0.9)
    mass = 0.05 if bare_table else 0.5
    expected = 0.33 if bare_table else 0.74
    sim = SimulationManager(
        SimulationManagerCfg(
            device=device,
            headless=True,
            render_cfg=RenderCfg(renderer="no-render"),
            physics_cfg=NewtonPhysicsCfg(
                device=device,
                physics_dt=dt,
                num_substeps=1,
                collision_cfg=None,
                use_cuda_graph=False,
                solver_cfg={"solver_type": "alloy"},
            ),
        )
    )
    try:
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="table",
                body_type="static",
                shape=CubeCfg(size=table_size),
                init_pos=(0, 0, table_size[2] / 2),
            )
        )
        box = sim.add_rigid_object(
            RigidObjectCfg(
                uid=uid,
                body_type="dynamic",
                shape=shape,
                init_pos=start,
                attrs=RigidBodyPhysicsCfg(mass_props=MassPropertiesCfg(mass=mass)),
            )
        )
        sim.prepare()
        poses = [box.get_local_pose()[0].cpu().numpy().copy()]
        for _ in range(steps):
            sim.update(step=1, render_final_step=False)
            poses.append(box.get_local_pose()[0].cpu().numpy().copy())
        rows = np.asarray(poses)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(
            out / "traj.npz",
            t=np.arange(steps + 1) * dt,
            **{uid + ".pos": rows[:, :3], uid + ".quat_wxyz": rows[:, [6, 3, 4, 5]]},
        )
        print(f"rest_height_m={rows[-1,2]:.6f}")
        if not np.isfinite(rows).all() or abs(rows[-1, 2] - expected) > 0.005:
            raise RuntimeError("Box did not come to rest on the table")
    finally:
        sim.destroy(exit_process=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--bare-table",
        action="store_true",
        help="Ball on table control for the coupled cloth example",
    )
    args = parser.parse_args()
    simulate(args.out, args.device, bare_table=args.bare_table)
