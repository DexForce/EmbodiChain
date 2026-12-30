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

"""URDF collision optimization, loaded only when requested."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .urdf_modifider import (
        CollisionOptimizationResult,
        URDFCollisionOptimizeCfg,
        URDFModifider,
        generate_urdf_collision_convexes,
    )

__all__ = [
    "CollisionOptimizationResult",
    "URDFCollisionOptimizeCfg",
    "URDFModifider",
    "generate_urdf_collision_convexes",
]


def __getattr__(name: str) -> Any:
    """Load the optimizer without importing geometry backends at package import."""
    if name in __all__:
        from . import urdf_modifider

        return getattr(urdf_modifider, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
