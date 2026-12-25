# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Stamp elastic and yielding tetrahedral solids with identical cylindrical dies."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from embodichain.lab.sim import SimulationManager, VisualMaterialCfg
from embodichain.lab.sim.cfg import (
    RigidObjectCfg,
    SoftBodyPlasticityCfg,
    TetrahedralModelCfg,
    VolumeDeformableObjectCfg,
    VolumeDeformablePhysicsCfg,
)
from embodichain.lab.sim.shapes import CubeCfg, CylinderCfg, MeshCfg

from ._scene import CENTERS, compare, fixture, material, metal, simulation, smooth

__all__ = ["main"]

DT = 1 / 600


def _slab() -> tuple[np.ndarray, np.ndarray]:
    """Split each cell into six tetrahedra around its body diagonal."""
    x = np.linspace(-0.08, 0.08, 21)
    z = np.linspace(0.0, 0.056, 8)
    vertices = (
        np.stack(np.meshgrid(x, x, z, indexing="ij"), -1)
        .reshape(-1, 3)
        .astype(np.float32)
    )
    ids = np.arange(len(vertices)).reshape(len(x), len(x), len(z))
    base = ids[:-1, :-1, :-1].reshape(-1, 1)
    dx, dy, dz = len(z) * len(x), len(z), 1
    ring = [dx, dx + dy, dy, dy + dz, dz, dz + dx, dx]
    tets = np.vstack([base + [0, a, b, dx + dy + dz] for a, b in zip(ring, ring[1:])])
    return vertices, tets.astype(np.int32)


def _run(sim: SimulationManager, video: Path | None) -> None:
    vertices, tets = _slab()
    # Measure the same top-surface nodes throughout the test, even after lateral flow.
    center = (np.linalg.norm(vertices[:, :2], axis=1) < 0.021) & (
        vertices[:, 2] == vertices[:, 2].max()
    )
    idx = torch.as_tensor(np.flatnonzero(center), device=sim.device)
    blocks, dies = [], []
    poses = torch.zeros((2, sim.num_envs, 7), device=sim.device)
    poses[:, :, 6] = 1.0
    for i, (x, y) in enumerate(CENTERS):
        model = TetrahedralModelCfg(
            shape=MeshCfg(vertices=vertices, visual_material=material(i == 1)),
            tetrahedra=tets,
            attrs=VolumeDeformablePhysicsCfg(
                density=900.0,
                youngs=125000.0,
                poissons=0.25,
                elasticity_damping=0.035,
                add_surface_edges=False,
                plasticity=SoftBodyPlasticityCfg(tet_yield_strain=0.012) if i else None,
                contact_material={
                    "stiffness": 400000.0,
                    "damping": 40.0,
                    "dynamic_friction": 0.0,
                },
            ),
        )
        blocks.append(
            sim.add_deformable_object(
                VolumeDeformableObjectCfg(
                    uid="clay" if i else "elastic",
                    init_pos=(x, y, 0.5),
                    particle_radius=0.0015,
                    particle_flags=(vertices[:, 2] > 0.0).astype(np.int32),
                    model=model,
                )
            )
        )
        dies.append(
            sim.add_rigid_object(
                RigidObjectCfg(
                    uid=f"die{i}",
                    body_type="kinematic",
                    init_pos=(x, y, 0.856),
                    shape=CylinderCfg(
                        radius=0.036, half_height=0.036, visual_material=metal()
                    ),
                )
            )
        )
        poses[i, :, 0] = x
        poses[i, :, 1] = y
        fixture(
            sim,
            f"stand{i}",
            (x, y, 0.487),
            CubeCfg(
                size=(0.194, 0.194, 0.014),
                visual_material=VisualMaterialCfg(base_color=[0.20, 0.27, 0.34, 1.0]),
            ),
        )
        fixture(
            sim,
            f"cap{i}",
            (x, y, 0.497),
            CubeCfg(size=(0.188, 0.188, 0.006), visual_material=metal()),
        )

    def drive(step: int) -> None:
        t = step * DT
        if t > 1.43:
            return
        stroke = smooth(min((t - 0.08) / 0.38, (1.05 - t) / 0.34))
        clearance = smooth(max((0.2 - t) / 0.2, (t - 1.05) / 0.38))
        poses[:, :, 2] = 0.636 - 0.069 * stroke + 0.22 * clearance
        for die, pose in zip(dies, poses):
            die.set_local_pose(pose)

    def indentation() -> torch.Tensor:
        depths = []
        for obj in blocks:
            z0 = obj.data.default_nodal_state_w[:, idx, 2]
            z = obj.data.nodal_pos_w[:, idx, 2]
            depths.append((z0 - z).mean(dim=1) * 1000.0)
        return torch.stack(depths)

    compare(
        sim,
        video,
        target=(0.0, 0.0, 0.532),
        elevation=0.96,
        focal=3000.0,
        steps=1200,
        drive=drive,
        measure=indentation,
        specimen=blocks[1],
        unit="mm",
    )


def main() -> None:
    """Measure the residual central depression after withdrawing the dies."""
    with simulation(__doc__, dt=DT, substeps=3, iterations=10, table_z=0.48) as (
        sim,
        video,
    ):
        _run(sim, video)


if __name__ == "__main__":
    main()
