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

"""Reproduce the Alloy two-finger lift and hold with native articulation targets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    MassPropertiesCfg,
    NewtonJointDrivePropertiesCfg,
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.shapes import CubeCfg
from embodichain.lab.sim.sim_manager import SimulationManager, SimulationManagerCfg


def simulate(out: Path, device: str = "cpu") -> None:
    """Close the gripper, raise the palm and hold the cube."""
    sim = SimulationManager(
        SimulationManagerCfg(
            device=device,
            headless=True,
            render_cfg=RenderCfg(renderer="no-render"),
            physics_cfg=NewtonPhysicsCfg(
                device=device,
                physics_dt=0.01,
                num_substeps=8,
                collision_cfg=None,
                use_cuda_graph=False,
                solver_cfg={
                    "solver_type": "alloy",
                    "options": {"impratio": 300.0, "cone": "elliptic"},
                },
            ),
        )
    )
    try:
        material = NewtonRigidBodyMaterialCfg(dynamic_friction=1.0)
        cube = sim.add_rigid_object(
            RigidObjectCfg(
                uid="cube",
                body_type="dynamic",
                shape=CubeCfg(size=(0.06,) * 3),
                init_pos=(0, 0, 0.03),
                attrs=RigidBodyPhysicsCfg(
                    mass_props=MassPropertiesCfg(mass=0.15), material_props=material
                ),
            )
        )
        hand = sim.add_articulation(
            ArticulationCfg(
                uid="gripper",
                fpath=str(Path(__file__).with_name("gripper.urdf")),
                init_pos=(0, 0, 0.075),
                asset_physics_mode="overlay",
                build_pk_chain=False,
                attrs=RigidBodyPhysicsCfg(material_props=material),
                joint_drive_props=NewtonJointDrivePropertiesCfg(
                    target_mode="position_velocity",
                    stiffness={"lift": 3000, "close_.*": 400},
                    damping={"lift": 150, "close_.*": 10},
                    passive_damping={"lift": 40, "close_.*": 5},
                ),
            )
        )
        sim.prepare()
        names = ("cube", "palm", "finger_left", "finger_right")
        tracks = {name: [] for name in names}
        for step in range(411):
            for name in names:
                pose = (
                    cube.get_local_pose()
                    if name == "cube"
                    else hand.get_link_pose(name)
                )
                tracks[name].append(pose[0].cpu().numpy().copy())
            if step == 410:
                break
            lift = 0.12 * np.clip((step + 1 - 60) / 100, 0.0, 1.0)
            target = torch.tensor(
                [[lift if key == "lift" else 0.03 for key in hand.joint_names]],
                dtype=torch.float32,
                device=device,
            )
            hand.set_qpos(target, target=True)
            sim.update(step=1, render_final_step=False)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(
            out / "traj.npz",
            t=np.arange(411) * 0.01,
            **{k: np.asarray(v) for k, v in tracks.items()},
        )
        z = np.asarray(tracks["cube"])[:, 2]
        print(f"lift_m={z[-1]-z[0]:.6f} min_z_last_2s={min(z[-200:]):.6f}")
        if not np.isfinite(z).all() or min(z[-200:]) < 0.13:
            raise RuntimeError("Cube slipped before the final hold completed")
    finally:
        sim.destroy(exit_process=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    simulate(args.out, args.device)
