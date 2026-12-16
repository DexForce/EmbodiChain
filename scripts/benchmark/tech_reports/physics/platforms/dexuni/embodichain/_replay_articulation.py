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

"""Preserve benchmark-specific Newton source settings on the resolved URDF."""

from __future__ import annotations

from dataclasses import fields, replace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from dexsim.spawn import ArticulationDesc, NewtonCollisionDesc

if TYPE_CHECKING:
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.cfg import ArticulationCfg
    from embodichain.lab.sim.objects import Articulation

__all__ = ["add_replay_articulation"]


def add_replay_articulation(
    sim: SimulationManager,
    cfg: ArticulationCfg,
    *,
    force_sdf: bool | None = None,
    kinematic: bool | None = None,
) -> Articulation:
    """Apply frozen source properties before the Newton model is built.

    Args:
        sim: Benchmark simulation manager awaiting preparation.
        cfg: Articulation and its normal source overlays.
        force_sdf: Whether the resolved collision meshes must keep their SDF intent.
        kinematic: Whether the source articulation is authored as kinematic.

    Returns:
        The declared articulation facade.
    """
    scene = sim._spawn_scene
    declare = scene.declare

    def declare_replay(kind: str, uid: str, descriptor: Any, **kwargs: Any) -> Any:
        """Wrap the source callback before eager or deferred declaration."""
        if kind != "articulation":
            return declare(kind, uid, descriptor, **kwargs)
        configure_source = kwargs.get("configure_source")
        if configure_source is None:
            raise RuntimeError("The replay articulation requires a resolved source")

        def configure_replay_source(desc: ArticulationDesc) -> None:
            """Apply the replay options after the ordinary source configuration."""
            configure_source(desc)
            if kinematic is not None:
                if not hasattr(desc, "newton_kinematic"):
                    raise RuntimeError(
                        "This DexSim build cannot author a kinematic articulation"
                    )
                desc.newton_kinematic = kinematic
            if force_sdf is not None:
                for link in desc.links:
                    for collision in link.collisions:
                        native = collision.newton
                        if native is None:
                            native = NewtonCollisionDesc(
                                **{
                                    field.name: None
                                    for field in fields(NewtonCollisionDesc)
                                }
                            )
                        collision.newton = replace(native, force_sdf=force_sdf)

        kwargs["configure_source"] = configure_replay_source
        return declare(kind, uid, descriptor, **kwargs)

    with patch.object(scene, "declare", declare_replay):
        return sim.add_articulation(cfg)
