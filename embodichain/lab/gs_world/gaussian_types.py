# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Values exchanged by Gaussian renderers, point builders, and their callers.

Backward-compatible re-export of :mod:`gs_world.gaussian_types`.
"""

from __future__ import annotations

from gs_world.gaussian_types import (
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
)

__all__ = [
    "GaussianTarget",
    "GaussianVisual",
    "GaussianRenderLayout",
    "GaussianPointValues",
    "GaussianInstanceValues",
    "GaussianRenderCapabilities",
    "GaussianRenderState",
    "GaussianRigidBinding",
    "GaussianViews",
    "GaussianImages",
    "GaussianChannelInfo",
    "GaussianPointSource",
    "GaussianPointTable",
    "GaussianPointState",
    "BatchedGaussianPointState",
]
