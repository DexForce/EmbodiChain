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

from collections.abc import Sequence
from typing import TYPE_CHECKING

from . import PinholeViews, StateFrame
from .gaussian_types import (
    GaussianImages,
    GaussianPointValues,
    GaussianRenderLayout,
    GaussianRenderState,
    GaussianTarget,
    GaussianViews,
    GaussianVisual,
)

if TYPE_CHECKING:
    import torch
    from dexsim.render.gaussian import GaussianAttributeOverride
    from dexsim.scene import GaussianCaptureBinding

__all__ = ["GaussianRenderer"]


class GaussianRenderer:
    """Render an explicit state without changing or stepping the owning Scene.

    Use arena_names for environment-indexed GaussianViews. The positional
    arenas argument retains the fixed per-view routing of PinholeViews.
    """

    def __init__(
        self,
        binding: GaussianCaptureBinding,
        arenas: Sequence[str] = (),
        *,
        arena_names: Sequence[str] = (),
        appearance_overrides: Sequence[GaussianAttributeOverride] = (),
    ) -> None:
        self._binding = binding
        self._arenas = tuple(arenas)
        self._arena_names = tuple(arena_names) or tuple(dict.fromkeys(arenas))
        self._overrides = tuple(appearance_overrides)
        self._root_transforms = ()
        self._sources = {}
        self.layout = GaussianRenderLayout((), (), (), ("rgb", "alpha"))
        if hasattr(binding, "layout"):
            roots = tuple(GaussianTarget(path) for path in binding.layout.paths)
            self._set_layout(
                roots,
                tuple(range(len(roots))),
                tuple(str(v.visual_index) for v in binding.layout.visuals),
            )

    def _set_layout(self, roots, root_rows, element_ids):
        native = self._binding.layout
        visuals = tuple(
            GaussianVisual(
                roots[root_rows[v.root_index]], key, v.point_count, v.sh_degree
            )
            for v, key in zip(native.visuals, element_ids, strict=True)
        )
        self._sources = {
            v: (native.paths[info.root_index], info.visual_index)
            for v, info in zip(visuals, native.visuals)
        }
        self.layout = GaussianRenderLayout(
            roots, visuals, native.differentiable_fields, native.channels
        )

    @classmethod
    def _from_spawn(cls, scene, spawn, targets):
        handles, rows, element_ids, local_poses = [], [], [], []
        for row, target in enumerate(targets):
            for handle, ids, local in spawn.gaussian_render_targets(
                target.object_uid, target.env_id
            ):
                handles.append(handle)
                rows.append(row)
                element_ids.extend(ids)
                local_poses.append(local)
        renderer = cls(
            scene.bind_gaussian_capture(handles), arena_names=spawn.arena_names
        )
        renderer._set_layout(targets, rows, element_ids)
        if any(local is not None for local in local_poses):
            renderer._root_transforms = tuple(zip(rows, local_poses))
        return renderer

    def initial_object_to_world(self, *, device: str = "cpu") -> torch.Tensor:
        """Return independent world transforms in logical root order."""
        poses = self._binding.initial_object_to_world(device=device)
        if not self._root_transforms:
            return poses
        import torch

        roots = {}
        for pose, (row, local) in zip(poses, self._root_transforms):
            if row not in roots:
                roots[row] = (
                    pose
                    if local is None
                    else pose @ torch.linalg.inv(pose.new_tensor(local))
                )
        return torch.stack(list(roots.values()))

    def initial_attributes(
        self,
        visual: GaussianVisual,
        *,
        device: str = "cpu",
        fields: Sequence[str] = ("sh", "opacities"),
    ) -> GaussianPointValues:
        """Copy selected source-row tensors for a visual in this layout."""
        path, index = self._sources[visual]
        values = self._binding.initial_attributes(
            path, index, fields=fields, device=device
        )
        return GaussianPointValues(values.sh, values.opacities)

    def render(
        self,
        view: StateFrame[GaussianRenderState | torch.Tensor],
        cameras: GaussianViews | PinholeViews,
        channels: Sequence[str],
    ) -> StateFrame[GaussianImages]:
        """Render one state from multiple cameras with first-order autograd."""
        from dexsim.render.gaussian import GaussianCameras

        if not channels or set(channels) - {"rgb", "alpha"}:
            raise ValueError("Gaussian capture supports rgb and alpha")
        if isinstance(cameras, GaussianViews):
            env_ids = cameras.env_ids
            if any(i >= len(self._arena_names) for i in env_ids):
                raise ValueError("Unknown environment in GaussianViews")
            arenas = tuple(self._arena_names[i] for i in env_ids)
            cameras = cameras.cameras
        else:
            arenas = self._arenas
            env_ids = tuple(self._arena_names.index(name) for name in arenas)
        if len(arenas) != len(cameras.intrinsics):
            raise ValueError("A bound arena is required for every camera view")
        ids = (
            cameras.view_ids
            if cameras.view_ids is not None
            else tuple(range(len(arenas)))
        )
        cam = GaussianCameras(
            cameras.intrinsics,
            cameras.world_to_optical,
            cameras.width,
            cameras.height,
            arenas,
            near=cameras.near,
            far=cameras.far,
            view_ids=ids,
        )
        state = view.value
        structured = isinstance(state, GaussianRenderState)
        poses = state.object_to_world if structured else state
        if poses is not None and self._root_transforms:
            import torch

            if poses.shape != (len(self.layout.roots), 4, 4):
                raise ValueError("Expected one rigid pose per logical root")
            poses = torch.stack(
                [
                    (
                        poses[row]
                        if local is None
                        else poses[row] @ poses.new_tensor(local)
                    )
                    for row, local in self._root_transforms
                ]
            )

        if structured:
            from dexsim.render.gaussian import (
                GaussianAttributeOverride,
                GaussianCaptureInputs,
            )

            if state.visuals and self._overrides:
                raise ValueError("Choose per-frame or constructor appearance overrides")
            if any(key not in self._sources for key in state.visuals):
                raise ValueError("Visual does not belong to this renderer")
            attributes = tuple(
                GaussianAttributeOverride(
                    *self._sources[key], sh=value.sh, opacities=value.opacities
                )
                for key, value in state.visuals.items()
            )
            result = self._binding.capture(
                GaussianCaptureInputs(cam, poses, attributes or self._overrides)
            )
        else:
            result = self._binding.capture(
                object_to_world=poses, cameras=cam, appearance_overrides=self._overrides
            )
        return view.with_value(
            GaussianImages(
                {name: getattr(result, name) for name in channels}, tuple(ids), env_ids
            )
        )
