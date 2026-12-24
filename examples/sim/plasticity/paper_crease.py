# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Fold the free half of a two-triangle sheet, then measure its residual angle."""

from __future__ import annotations

from pathlib import Path
import torch

from embodichain.lab.sim.cfg import (
    NewtonJointDrivePropertiesCfg,
    RobotCfg,
    ClothPlasticityCfg,
    SurfaceDeformableObjectCfg,
    SurfaceDeformablePhysicsCfg,
    SurfaceElementPropertiesCfg,
    TriangleSurfaceModelCfg,
)
from embodichain.lab.sim.shapes import MeshCfg

from ._scene import simulation

__all__ = ["main"]


def main() -> None:
    """Compare an elastic hinge to a yielding hinge under the same fold."""
    with simulation(press=True) as sim:
        press = sim.add_robot(
            RobotCfg(
                uid="press",
                fpath=str(Path(__file__).with_name("press.urdf")),
                init_qpos=[0.0],
                build_pk_chain=False,
                asset_physics_mode="overlay",
                joint_drive_props=NewtonJointDrivePropertiesCfg(
                    target_mode="position", stiffness=800.0, damping=12.0
                ),
            )
        )
        sheets = []
        for i, name in enumerate(("elastic", "paper")):
            sheet = sim.add_deformable_object(
                SurfaceDeformableObjectCfg(
                    uid=name,
                    init_pos=(0.0, (i - 0.5) * 0.2, 0.5),
                    particle_flags=[0, 0, 0, 1],
                    particle_radius=0.001,
                    model=TriangleSurfaceModelCfg(
                        shape=MeshCfg(
                            vertices=[
                                (0.0, -0.06, 0.0),
                                (0.0, 0.06, 0.0),
                                (-0.06, 0.0, 0.0),
                                (0.06, 0.0, 0.0),
                            ],
                            triangles=[[0, 1, 2], [1, 0, 3]],
                        ),
                        attrs=SurfaceDeformablePhysicsCfg(
                            density=0.5,
                            surface_props=SurfaceElementPropertiesCfg(
                                tri_ke=3000.0,
                                tri_ka=3000.0,
                                tri_kd=0.01,
                                edge_ke=0.02,
                                edge_kd=0.001,
                            ),
                            plasticity=(
                                ClothPlasticityCfg(edge_bend_yield_angle=0.08)
                                if i
                                else None
                            ),
                        ),
                    ),
                )
            )
            sheets.append(sheet)
        sim.prepare()
        # Drive the same press down and back up. Only contact can fold the sheets.
        for height in (-0.055, 0.0):
            press.set_qpos(torch.full((2, 1), height, device=sim.device), target=True)
            sim.update(step=180)
        sim.set_newton_contact_properties(
            "press", link_name="finger", env_ids=[0], dynamic_friction=0.8
        )
        sim.update(step=240)
        for sheet in sheets:
            delta = sheet.data.nodal_pos_w[:, 3] - sheet.data.nodal_pos_w[:, 0]
            print(
                sheet.uid,
                "residual fold (deg)",
                torch.rad2deg(torch.atan2(delta[:, 2], delta[:, 0])).tolist(),
            )
        sheets[1].reset(env_ids=[0])
        print(
            "Paper tip height after resetting arena 0 (m)",
            sheets[1].data.nodal_pos_w[:, 3, 2].tolist(),
        )


if __name__ == "__main__":
    main()
