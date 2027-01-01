# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Backward-compatible re-export shim for official scene providers."""

from __future__ import annotations

from ._usd_rooms import UsdDataSceneProvider
from .assembly.workbench import (
    CabinetStorageWorkcellSceneProvider,
    IndustrialAssemblyWorkbenchSceneProvider,
    TabletopFourBasesSceneProvider,
)
from .household.kitchen import (
    KitchenWorkcellSceneProvider,
    RobocasaKitchenSceneProvider,
)
from .locomotion.terrain_course import LocomotionTerrainCourseSceneProvider

__all__ = [
    "CabinetStorageWorkcellSceneProvider",
    "IndustrialAssemblyWorkbenchSceneProvider",
    "KitchenWorkcellSceneProvider",
    "LocomotionTerrainCourseSceneProvider",
    "RobocasaKitchenSceneProvider",
    "TabletopFourBasesSceneProvider",
    "UsdDataSceneProvider",
]
