# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Tabletop precision and industrial assembly scene providers."""

from __future__ import annotations

from ._parts import (
    VALID_HOLE_SHAPES,
    build_fixture_plate_mesh,
    build_hex_block_mesh,
    build_locator_pin_mesh,
    build_peg_mesh,
    build_sleeve_mesh,
)
from .workbench import (
    CabinetStorageWorkcellSceneProvider,
    IndustrialAssemblyWorkbenchSceneProvider,
    TabletopFourBasesSceneProvider,
)

__all__ = [
    "CabinetStorageWorkcellSceneProvider",
    "IndustrialAssemblyWorkbenchSceneProvider",
    "TabletopFourBasesSceneProvider",
    "VALID_HOLE_SHAPES",
    "build_fixture_plate_mesh",
    "build_hex_block_mesh",
    "build_locator_pin_mesh",
    "build_peg_mesh",
    "build_sleeve_mesh",
]
