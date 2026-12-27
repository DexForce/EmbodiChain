# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Thin extensions adapter over core :class:`UsdSceneProvider` for USD room bundles."""

from __future__ import annotations

from embodichain.lab.sim.scene.providers import UsdSceneProvider

__all__ = ["UsdDataSceneProvider"]


class UsdDataSceneProvider(UsdSceneProvider):
    """Official extensions provider for data-backed SimReady USD rooms and 3DGS scenes."""
