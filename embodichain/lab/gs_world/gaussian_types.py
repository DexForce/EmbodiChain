# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Values exchanged by Gaussian renderers, point builders, and their callers.

Backward-compatible re-export of :mod:`gs_world.rendering.gaussian_types`.
"""

from __future__ import annotations

from gs_world.rendering.gaussian_types import (
    STANDARD_AOV_CHANNELS,
    BatchedGaussianPointState,
    GaussianChannelInfo,
    GaussianImages,
    GaussianInstanceValues,
    GaussianPointSource,
    GaussianPointState,
    GaussianPointTable,
    GaussianPointValues,
    GaussianRenderCapabilities,
    GaussianRenderLayout,
    GaussianRenderState,
    GaussianRigidBinding,
    GaussianTarget,
    GaussianViews,
    GaussianVisual,
    InputRepresentation,
    RenderCapabilities,
    RenderImages,
)

__all__ = [
    "STANDARD_AOV_CHANNELS",
    "InputRepresentation",
    "GaussianTarget",
    "GaussianVisual",
    "GaussianRenderLayout",
    "GaussianPointValues",
    "GaussianInstanceValues",
    "RenderCapabilities",
    "GaussianRenderCapabilities",
    "GaussianRenderState",
    "GaussianRigidBinding",
    "GaussianViews",
    "RenderImages",
    "GaussianImages",
    "GaussianChannelInfo",
    "GaussianPointSource",
    "GaussianPointTable",
    "GaussianPointState",
    "BatchedGaussianPointState",
]
