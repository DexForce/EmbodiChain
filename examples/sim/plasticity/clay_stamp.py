# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Compress one tetrahedron by 40 percent and measure permanent indentation."""

from __future__ import annotations

from embodichain.lab.sim.cfg import (
    SoftBodyPlasticityCfg,
    TetrahedralModelCfg,
    VolumeDeformableObjectCfg,
    VolumeDeformablePhysicsCfg,
)
from embodichain.lab.sim.shapes import MeshCfg

from ._scene import simulation

__all__ = ["main"]


def main() -> None:
    """Release identical elastic and plastic specimens with a fixed base."""
    with simulation() as sim:
        bodies = []
        for i, name in enumerate(("elastic", "clay")):
            bodies.append(
                sim.add_deformable_object(
                    VolumeDeformableObjectCfg(
                        uid=name,
                        init_pos=(0.0, i * 0.4, 0.5),
                        particle_radius=0.001,
                        particle_flags=[0, 0, 0, 1],
                        model=TetrahedralModelCfg(
                            shape=MeshCfg(
                                vertices=[
                                    [0, 0, 0],
                                    [0.1, 0, 0],
                                    [0, 0.1, 0],
                                    [0, 0, 0.1],
                                ]
                            ),
                            tetrahedra=[[0, 1, 2, 3]],
                            attrs=VolumeDeformablePhysicsCfg(
                                density=600.0,
                                youngs=4e4,
                                poissons=0.3,
                                elasticity_damping=0.035,
                                plasticity=(
                                    SoftBodyPlasticityCfg(
                                        tet_yield_strain=0.035, tet_hardening=0.2
                                    )
                                    if i
                                    else None
                                ),
                            ),
                        ),
                    )
                )
            )
        sim.prepare()
        for body in bodies:
            state = body.data.default_nodal_state_w
            state[:, 3, 2] -= 0.04
            body.set_nodal_state(state)
        sim.update(step=1800)
        for body in bodies:
            depth = (
                body.data.default_nodal_state_w[:, 3, 2]
                - body.data.nodal_pos_w[:, 3, 2]
            )
            print(body.uid, "residual indentation (mm)", (depth * 1000).tolist())
        bodies[1].reset(env_ids=[0])
        print(
            "Clay height after resetting arena 0 (m)",
            bodies[1].data.nodal_pos_w[:, 3, 2].tolist(),
        )


if __name__ == "__main__":
    main()
