# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Run isolated material comparisons with an elastic reference in each arena."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from collections.abc import Iterator

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg, RenderCfg

__all__ = ["simulation"]


@contextmanager
def simulation(*, press: bool = False) -> Iterator[SimulationManager]:
    """Create a zero-gravity VBD scene with two independent environments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    coupling = (
        {
            "coupling": "two_way",
            "mujoco_articulation_paths": ("arena_0/press", "arena_1/press"),
            "collision_options": {"broad_phase": "nxn"},
        }
        if press
        else {}
    )
    cfg = SimulationManagerCfg(
        device="cuda:0",
        headless=True,
        num_envs=2,
        arena_space=2,
        enable_entity_gizmo=False,
        robot_ik_gizmo=None,
        enable_ground_plane=False,
        render_cfg=RenderCfg(renderer="no-render"),
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            physics_dt=1 / 1200,
            num_substeps=2,
            gravity=(0.0, 0.0, 0.0),
            use_cuda_graph=args.graph,
            solver_cfg={
                "solver_type": "dexuni",
                **coupling,
                "vbd_options": {
                    "iterations": 5,
                    "particle_enable_self_contact": False,
                    "particle_enable_tile_solve": False,
                    "particle_enable_multilevel_correction": False,
                },
            },
        ),
    )
    sim = SimulationManager(cfg)
    try:
        yield sim
    finally:
        sim.close()
