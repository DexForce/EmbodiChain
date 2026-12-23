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

"""Deployment-specific simulation and imagination."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .packed import PackedBackend
    from .scene import SceneBackend


__all__: list[str] = []


def backend_type(layout: str) -> type[SceneBackend] | type[PackedBackend]:
    """Load only the implementation selected by the physical deployment."""
    if layout == "scene":
        from .scene import SceneBackend

        return SceneBackend
    if layout == "packed":
        from .packed import PackedBackend

        return PackedBackend
    raise ValueError(f"Unknown motion state layout {layout!r}")
