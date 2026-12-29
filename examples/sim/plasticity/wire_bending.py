# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Apply a torque pulse to two clamped cables and compare their unloaded tips."""

from __future__ import annotations

import torch

from embodichain.lab.sim import VisualMaterialCfg
from embodichain.lab.sim.cfg import CableObjectCfg, CablePhysicsCfg, CablePlasticityCfg
from embodichain.lab.sim.shapes import CylinderCfg

from ._scene import CENTERS, compare, fixture, material, metal, simulation

__all__ = ["main"]


def main() -> None:
    """Compare elastic bending and Dahl hysteresis under the same torque."""
    with simulation(__doc__, dt=1 / 1200, substeps=2, iterations=5, table_z=0.476) as (
        sim,
        video,
    ):
        wires = []
        for i, (x, y) in enumerate(CENTERS):
            wire = sim.add_cable_object(
                CableObjectCfg(
                    uid="wire" if i else "elastic",
                    init_pos=(x, y, 0.5),
                    points=[[0.0, 0.0, j * 0.04] for j in range(6)],
                    radius=0.005,
                    fixed_segments=(0,),
                    visual_material=material(i == 1),
                    attrs=CablePhysicsCfg(
                        bend_stiffness=0.05,
                        bend_damping=0.004,
                        plasticity=(
                            CablePlasticityCfg(dahl_eps_max=0.18, dahl_tau=0.025)
                            if i
                            else None
                        ),
                    ),
                )
            )
            wires.append(wire)
            fixture(
                sim,
                f"base{i}",
                (x, y, 0.485),
                CylinderCfg(
                    radius=0.060,
                    half_height=0.009,
                    visual_material=VisualMaterialCfg(
                        base_color=[0.20, 0.27, 0.34, 1.0]
                    ),
                ),
            )
            fixture(
                sim,
                f"collar{i}",
                (x, y, 0.501),
                CylinderCfg(radius=0.040, half_height=0.007, visual_material=metal()),
            )
            fixture(
                sim,
                f"clamp{i}",
                (x, y, 0.515),
                CylinderCfg(
                    radius=0.018,
                    half_height=0.007,
                    visual_material=VisualMaterialCfg(
                        base_color=[0.20, 0.27, 0.34, 1.0]
                    ),
                ),
            )

        def drive(step: int) -> None:
            # Each call lasts one outer step. Reapply for 0.15 s and then release.
            if step <= 180:
                for wire in wires:
                    wire.set_torque((0.0, 0.018, 0.0))

        def tip_displacement() -> torch.Tensor:
            return torch.stack(
                [
                    (
                        wire.data.segment_state_w[:, -1, 0]
                        - wire.data.default_segment_state_w[:, -1, 0]
                    )
                    * 1000.0
                    for wire in wires
                ]
            )

        compare(
            sim,
            video,
            target=(0.028, 0.0, 0.589),
            elevation=0.42,
            focal=2800.0,
            steps=1980,
            drive=drive,
            measure=tip_displacement,
            specimen=wires[1],
            unit="mm",
        )


if __name__ == "__main__":
    main()
