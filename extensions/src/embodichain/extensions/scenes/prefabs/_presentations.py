# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Reusable render-only presentation packs (visual room shells & lighting)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ._assets import default_studio_lights

__all__ = [
    "PRESENTATION_PACK_ASSETS",
    "build_presentation_bundle",
    "presentation_subpaths",
]

PRESENTATION_PACK_ASSETS: Mapping[str, str] = {
    "demo-studio": "DemoStudio/demo_studio/visual/room.glb",
    "industrial-workshop": "IndustrialWorkshop/industrial_workshop/visual/room.glb",
    "clean-lab": "CleanLab/clean_lab/visual/room.glb",
    "wood-lab": "WoodLab/wood_lab/visual/room.glb",
}


def presentation_subpaths(pack_id: str | None) -> dict[str, str]:
    """Return required data-asset subpaths for one presentation pack."""
    if not pack_id or pack_id in {"none", "outdoor-studio"}:
        return {}
    if pack_id in PRESENTATION_PACK_ASSETS:
        return {"presentation_room_shell": PRESENTATION_PACK_ASSETS[pack_id]}
    raise ValueError(
        f"Unknown presentation pack {pack_id!r}. "
        f"Available: {sorted([*PRESENTATION_PACK_ASSETS, 'outdoor-studio', 'none'])}."
    )


def build_presentation_bundle(
    pack_id: str | None,
    *,
    artifact_paths: Mapping[str, Path],
    room_offset: tuple[float, float, float] = (0.0, 0.0, -0.004),
) -> tuple[Any | None, tuple[Any, ...]]:
    """Build ``(presentation_fragment, lights)`` for a visual presentation pack."""
    from embodichain.lab.sim.cfg import LightCfg, VisualObjectCfg
    from embodichain.lab.sim.scene import SceneFragment
    from embodichain.lab.sim.shapes import MeshCfg

    if pack_id == "outdoor-studio":
        lights = (
            LightCfg(
                uid="outdoor_sun",
                light_type="sun",
                color=(1.0, 0.96, 0.88),
                intensity=2.8,
                direction=(-0.68, 0.42, -0.62),
            ),
            LightCfg(
                uid="outdoor_sky_fill",
                light_type="point",
                color=(0.76, 0.86, 1.0),
                intensity=7.5,
                radius=28.0,
                init_pos=(6.0, -6.0, 8.0),
            ),
        )
        return None, lights

    if pack_id == "clean-lab":
        lights = (
            LightCfg(
                uid="lab_key_light",
                light_type="sun",
                color=(0.95, 0.98, 1.0),
                intensity=2.3,
                direction=(-0.25, 0.35, -1.0),
            ),
            LightCfg(
                uid="lab_fill_light",
                light_type="point",
                color=(0.92, 0.96, 1.0),
                intensity=7.0,
                radius=14.0,
                init_pos=(1.4, -1.4, 2.6),
            ),
        )
    elif pack_id == "industrial-workshop":
        lights = (
            LightCfg(
                uid="workshop_key_light",
                light_type="sun",
                color=(1.0, 0.94, 0.86),
                intensity=2.2,
                direction=(-0.40, 0.40, -1.0),
            ),
            LightCfg(
                uid="workshop_fill_light",
                light_type="point",
                color=(0.82, 0.89, 1.0),
                intensity=6.5,
                radius=15.0,
                init_pos=(2.0, -2.0, 2.5),
            ),
        )
    else:
        lights = default_studio_lights()

    shell_path = artifact_paths.get("presentation_room_shell") or artifact_paths.get(
        "room_shell"
    )
    if shell_path is None:
        return None, lights
    fragment = SceneFragment(
        [
            VisualObjectCfg(
                uid="presentation_room_shell",
                shape=MeshCfg(fpath=str(shell_path)),
                init_pos=tuple(float(v) for v in room_offset),
            )
        ]
    )
    return fragment, lights
