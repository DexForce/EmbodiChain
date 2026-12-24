# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Bend two clamped cables with the same torque and compare unloaded tips."""

from __future__ import annotations

from embodichain.lab.sim.cfg import CableObjectCfg, CablePhysicsCfg, CablePlasticityCfg

from ._scene import simulation

__all__ = ["main"]


def main() -> None:
    """Measure the lateral displacement left by a torque pulse."""
    with simulation() as sim:
        wires = []
        for i, name in enumerate(("elastic", "wire")):
            wires.append(
                sim.add_cable_object(
                    CableObjectCfg(
                        uid=name,
                        init_pos=(0.0, i * 0.4, 0.5),
                        points=[[0.0, 0.0, j * 0.04] for j in range(6)],
                        radius=0.005,
                        fixed_segments=(0,),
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
            )
        sim.prepare()
        for _ in range(180):
            for wire in wires:
                wire.set_torque((0.0, 0.018, 0.0))
            sim.update(step=1)
        sim.update(step=1800)
        for wire in wires:
            tip = (
                wire.data.segment_state_w[:, -1, 0]
                - wire.data.default_segment_state_w[:, -1, 0]
            )
            print(wire.uid, "residual tip displacement (mm)", (tip * 1000).tolist())
        wires[1].reset(env_ids=[0])
        print(
            "Wire end after resetting arena 0 (m)",
            wires[1].data.segment_state_w[:, -1, 0].tolist(),
        )


if __name__ == "__main__":
    main()
