# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Differentiable SE(3) increments independent of simulation engines.

Re-exports :func:`gs_world.geometry.lie.se3_exp` for backward compatibility
and Sphinx API coverage.
"""

from __future__ import annotations

from gs_world.geometry.lie import se3_exp

__all__ = ["se3_exp"]
