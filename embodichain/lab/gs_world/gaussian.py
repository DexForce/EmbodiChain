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

"""Differentiable DexSim Gaussian capture behind the GS-World Renderer port."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING

from . import PinholeViews, StateFrame

if TYPE_CHECKING:
    import torch
    from dexsim.gaussian import GaussianAppearanceOverride
    from dexsim.scene import GaussianPoseBinding

__all__ = ["GaussianRenderer"]


class GaussianRenderer:
    """Capture linear, premultiplied RGB/alpha for bound Gaussian instance poses.

    The owner supplies a Scene pose binding and one arena per camera view.
    Appearance overrides belong to this renderer. Capture preserves the native
    tensor graph for supported first-order derivatives and does not apply poses
    to the scene. Requires the DexSim differentiable Gaussian capture API.
    """

    def __init__(
        self,
        binding: GaussianPoseBinding,
        arenas: Sequence[str],
        *,
        appearance_overrides: Sequence[GaussianAppearanceOverride] = (),
    ) -> None:
        self._binding = binding
        self._arenas = tuple(arenas)
        self._overrides = tuple(appearance_overrides)

    def render(
        self,
        view: StateFrame[torch.Tensor],
        cameras: PinholeViews,
        channels: Sequence[str],
    ) -> StateFrame[Mapping[str, torch.Tensor]]:
        """Project [instances,4,4] world transforms at the supplied frame identity."""
        from dexsim.gaussian import GaussianCameras

        if not channels or set(channels) - {"rgb", "alpha"}:
            raise ValueError("Gaussian capture supports rgb and alpha")
        if len(self._arenas) != len(cameras.intrinsics):
            raise ValueError("A bound arena is required for every camera view")
        cam = GaussianCameras(
            cameras.intrinsics,
            cameras.world_to_optical,
            cameras.width,
            cameras.height,
            self._arenas,
            near=cameras.near,
            far=cameras.far,
            view_ids=(
                cameras.view_ids
                if cameras.view_ids is not None
                else tuple(range(len(self._arenas)))
            ),
        )
        result = self._binding.capture(
            object_to_world=view.value,
            cameras=cam,
            appearance_overrides=self._overrides,
        )
        return view.with_value(
            MappingProxyType({name: getattr(result, name) for name in channels})
        )
