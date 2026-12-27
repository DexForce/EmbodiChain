# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Reusable scene prefabs: assets, furniture, object pools, and presentation packs."""

from __future__ import annotations

from ._assets import (
    data_root,
    default_studio_lights,
    load_zup_mesh,
    prepare_data_assets,
    resolve_asset_subpath,
    status_for_data_assets,
)
from ._furniture import (
    make_bedside_cabinet_articulation,
    make_counter_cfg,
    make_drawer_articulation,
    make_floor_cfg,
    make_microwave_articulation,
    make_pedestal_cfg,
    make_static_box_cfg,
    make_workbench_cfg,
)
from ._object_pools import (
    build_assembly_bin_cfg,
    build_assembly_tray_cfg,
    build_kitchen_prop_pool,
)
from ._presentations import (
    PRESENTATION_PACK_ASSETS,
    build_presentation_bundle,
    presentation_subpaths,
)

__all__ = [
    "PRESENTATION_PACK_ASSETS",
    "build_assembly_bin_cfg",
    "build_assembly_tray_cfg",
    "build_kitchen_prop_pool",
    "build_presentation_bundle",
    "data_root",
    "default_studio_lights",
    "load_zup_mesh",
    "make_bedside_cabinet_articulation",
    "make_counter_cfg",
    "make_drawer_articulation",
    "make_floor_cfg",
    "make_microwave_articulation",
    "make_pedestal_cfg",
    "make_static_box_cfg",
    "make_workbench_cfg",
    "prepare_data_assets",
    "presentation_subpaths",
    "resolve_asset_subpath",
    "status_for_data_assets",
]
