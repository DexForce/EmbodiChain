# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Differentiable rigid placement of anisotropic Gaussian primitives.

Re-exports single and batched rigid placement primitives from
:mod:`gs_world.geometry.gaussian`.
"""

from __future__ import annotations

from gs_world.geometry.gaussian import (
    batched_transform_gaussian_geometry,
    transform_gaussian_geometry,
)

__all__ = [
    "transform_gaussian_geometry",
    "batched_transform_gaussian_geometry",
]
