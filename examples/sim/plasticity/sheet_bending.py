# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Bend two sheets with identical rollers and measure the folds after release."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from embodichain.lab.sim import SimulationManager, VisualMaterialCfg
from embodichain.lab.sim.cfg import (
    ClothPlasticityCfg,
    RigidObjectCfg,
    SurfaceDeformableObjectCfg,
    SurfaceDeformablePhysicsCfg,
    SurfaceElementPropertiesCfg,
    TriangleSurfaceModelCfg,
)
from embodichain.lab.sim.shapes import CubeCfg, CylinderCfg, MeshCfg

from ._scene import CENTERS, compare, fixture, material, metal, simulation, smooth

__all__ = ["main"]

DT = 1 / 600
SPAN = 0.08


def _sheet(x: float, y: float, plastic: bool) -> SurfaceDeformableObjectCfg:
    # Three columns define the fixed edge, crease and moving edge.
    u, v = np.meshgrid([-SPAN, 0.0, SPAN], np.linspace(-0.06, 0.06, 13), indexing="ij")
    vertices = np.column_stack((u.ravel(), v.ravel(), np.zeros(u.size))).astype(
        np.float32
    )
    ids = np.arange(u.size).reshape(u.shape)
    a, b, c, d = ids[:-1, :-1], ids[1:, :-1], ids[:-1, 1:], ids[1:, 1:]
    faces = np.stack((a, b, d, a, d, c), axis=-1).reshape(-1, 3)
    return SurfaceDeformableObjectCfg(
        uid="paper" if plastic else "elastic",
        init_pos=(x, y, 0.5),
        particle_flags=(vertices[:, 0] > 0.0).astype(np.int32),
        particle_radius=0.0015,
        model=TriangleSurfaceModelCfg(
            shape=MeshCfg(
                vertices=vertices, triangles=faces, visual_material=material(plastic)
            ),
            attrs=SurfaceDeformablePhysicsCfg(
                density=0.55,
                surface_props=SurfaceElementPropertiesCfg(
                    tri_ke=2800.0,
                    tri_ka=2800.0,
                    tri_kd=0.018,
                    edge_ke=0.06,
                    edge_kd=0.010,
                ),
                plasticity=(
                    ClothPlasticityCfg(edge_bend_yield_angle=0.065) if plastic else None
                ),
                contact_material={
                    "stiffness": 16000.0,
                    "damping": 8.0,
                    "dynamic_friction": 0.1,
                },
            ),
        ),
    )


def _run(sim: SimulationManager, video: Path | None) -> None:
    sheets, rollers = [], []
    poses = torch.zeros((2, sim.num_envs, 7), device=sim.device)
    poses[:, :, 6] = 1.0
    for i, (x, y) in enumerate(CENTERS):
        sheets.append(sim.add_deformable_object(_sheet(x, y, plastic=i == 1)))
        rollers.append(
            sim.add_rigid_object(
                RigidObjectCfg(
                    uid=f"roller{i}",
                    body_type="kinematic",
                    init_pos=(x + SPAN, y, 0.703),
                    shape=CylinderCfg(
                        radius=0.012,
                        half_height=0.07,
                        axis="Y",
                        visual_material=metal(),
                    ),
                )
            )
        )
        poses[i, :, 1] = y
        fixture(
            sim,
            f"stand{i}",
            (x - 0.04, y, 0.445),
            CubeCfg(
                size=(0.08, 0.14, 0.102),
                visual_material=VisualMaterialCfg(base_color=[0.20, 0.27, 0.34, 1.0]),
            ),
        )
        fixture(
            sim,
            f"cap{i}",
            (x - 0.04, y, 0.4975),
            CubeCfg(size=(0.08, 0.143, 0.003), visual_material=metal()),
        )

    def drive(step: int) -> None:
        t = step * DT
        if t > 1.16:
            return
        # Follow the free edge along an arc, then withdraw vertically.
        angle = math.radians(52.0) * smooth((t - 0.2) / 0.45)
        lift = 0.19 * smooth(1.0 - t / 0.2) + 0.245 * smooth((t - 0.78) / 0.38)
        dx = SPAN * math.cos(angle) + 0.013 * math.sin(angle)
        poses[:, :, 2] = 0.5 - SPAN * math.sin(angle) + 0.013 * math.cos(angle) + lift
        for i, roller in enumerate(rollers):
            poses[i, :, 0] = CENTERS[i][0] + dx
            roller.set_local_pose(poses[i])

    def fold_angles() -> torch.Tensor:
        angles = []
        for sheet in sheets:
            nodes = sheet.data.nodal_pos_w
            _, hinge, edge = nodes.chunk(3, dim=1)
            delta = (edge - hinge).mean(dim=1)
            angles.append(torch.rad2deg(torch.atan2(-delta[:, 2], delta[:, 0])))
        return torch.stack(angles)

    compare(
        sim,
        video,
        target=(0.0, 0.0, 0.47),
        elevation=0.55,
        focal=2710.0,
        steps=1920,
        drive=drive,
        measure=fold_angles,
        specimen=sheets[1],
        unit="deg",
    )


def main() -> None:
    """Compare a clamped elastic sheet and one with bending plasticity."""
    with simulation(__doc__, dt=DT, substeps=3, iterations=10, table_z=0.394) as (
        sim,
        video,
    ):
        _run(sim, video)


if __name__ == "__main__":
    main()
