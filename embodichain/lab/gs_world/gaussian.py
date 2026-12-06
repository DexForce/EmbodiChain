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
from copy import copy
from typing import TYPE_CHECKING

from . import PinholeViews, StateFrame
from .gaussian_types import (
    GaussianImages,
    GaussianInstanceValues,
    GaussianPointValues,
    GaussianRenderCapabilities,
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
        self._companion_offsets = {}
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
        fields = tuple(
            "intrinsics" if field == "K" else field
            for field in native.differentiable_fields
        )
        self.layout = GaussianRenderLayout(roots, visuals, fields, native.channels)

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
            renderer._companion_offsets = {
                visual: local_poses[info.root_index]
                for visual, info in zip(
                    renderer.layout.visuals,
                    renderer._binding.layout.visuals,
                    strict=True,
                )
                if local_poses[info.root_index] is not None
            }
        return renderer

    @property
    def capabilities(self) -> GaussianRenderCapabilities:
        """Describe available gradients, outputs, device constraints and base mode."""
        caps = getattr(self._binding, "capabilities", None)
        if caps is None:
            raise RuntimeError("Install DexSim with Gaussian capture capabilities")
        return GaussianRenderCapabilities(
            self.layout.differentiable_fields,
            caps.outputs,
            caps.state_mode,
            caps.gradient_order,
            caps.device_type,
            caps.supported_dtypes,
            caps.supports_mesh_occlusion,
            caps.supports_geometry_gradients,
        )

    def require(
        self, *, gradients: Sequence[str] = (), outputs: Sequence[str] = ()
    ) -> None:
        """Check GS-World fields and channels before running a training loop.

        Args:
            gradients: Requested differentiable fields, such as "intrinsics".
            outputs: Requested image channels, such as "alpha".

        Raises:
            ValueError: The binding does not provide every requested field or channel.
        """
        missing = set(gradients).difference(self.layout.differentiable_fields)
        unknown = set(outputs).difference(self.layout.channels)
        if missing or unknown:
            raise ValueError(
                f"Unsupported Gaussian gradients {sorted(missing)} or outputs {sorted(unknown)}"
            )

    def snapshot(self) -> GaussianRenderer:
        """Freeze the published Gaussian base and keep the existing visual keys.

        Camera and per-call tensors remain caller-owned. Recreate the binding
        after a Gaussian topology change. Each render retains its own graph.

        Returns:
            A renderer that replays the same base until its binding expires.
        """
        if not hasattr(self._binding, "snapshot"):
            raise RuntimeError("Install DexSim with Gaussian snapshot support")
        frozen = copy(self)
        frozen._binding = self._binding.snapshot()
        return frozen

    def initial_visual_to_object(
        self, visual: GaussianVisual, *, device: str = "cpu"
    ) -> torch.Tensor:
        """Read one fixed rigid visual offset without its asset scale.

        Args:
            visual: Key from this renderer's layout.
            device: Torch device for the returned tensor.

        Returns:
            A [4,4] FP32 transform from the visual frame to the object frame.
        """
        path, index = self._sources[visual]
        if visual in self._companion_offsets:
            import torch

            return torch.tensor(
                self._companion_offsets[visual], device=device, dtype=torch.float32
            )
        return self._binding.initial_visual_to_object(path, index, device=device)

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

    def _capture_state(self, state: GaussianRenderState, cameras):
        from dexsim.render.gaussian import (
            GaussianAttributeOverride,
            GaussianCaptureInputs,
        )

        keys = dict.fromkeys((*state.visuals, *state.instances))
        if any(key not in self._sources for key in keys):
            raise ValueError("Visual does not belong to this renderer")
        poses, scales = state.object_to_world, state.object_scale
        instance_inputs = bool(state.instances) or scales is not None
        if instance_inputs and not hasattr(self._binding, "capabilities"):
            raise RuntimeError("Install DexSim with Gaussian instance overrides")
        if self._root_transforms and poses is not None:
            if poses.shape != (len(self.layout.roots), 4, 4):
                raise ValueError("Expected one rigid pose per logical root")
            if instance_inputs:
                # Gather one logical root for each standalone splat. DexSim
                # applies the scale before the local translation.
                rows = [row for row, _ in self._root_transforms]
                poses = poses[rows]
                if scales is not None:
                    if scales.shape != (len(self.layout.roots),):
                        raise ValueError("Expected one scale per logical root")
                    scales = scales[rows]
                keys.update(self._companion_offsets)
            else:
                # The original structured SDK accepts world transforms only.
                import torch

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

        if keys and self._overrides:
            raise ValueError("Choose per-frame or constructor appearance overrides")
        overrides = []
        for key in keys:
            points = state.visuals.get(key, GaussianPointValues())
            values = {}
            if instance_inputs:
                instance = state.instances.get(key, GaussianInstanceValues())
                offset = instance.visual_to_object
                if (
                    offset is None
                    and poses is not None
                    and key in self._companion_offsets
                ):
                    offset = poses.new_tensor(self._companion_offsets[key])
                values = dict(
                    color_gain=instance.color_gain,
                    opacity_gain=instance.opacity_gain,
                    visual_to_object=offset,
                )
            overrides.append(
                GaussianAttributeOverride(
                    *self._sources[key],
                    sh=points.sh,
                    opacities=points.opacities,
                    **values,
                )
            )
        extra = {} if scales is None else {"object_scale": scales}
        return self._binding.capture(
            GaussianCaptureInputs(
                cameras, poses, tuple(overrides) or self._overrides, **extra
            )
        )

    def render(
        self,
        view: StateFrame[GaussianRenderState | torch.Tensor],
        cameras: GaussianViews | PinholeViews,
        channels: Sequence[str],
    ) -> StateFrame[GaussianImages]:
        """Render one state from multiple cameras with first-order autograd."""
        from dexsim.render.gaussian import GaussianCameras

        if not channels or set(channels).difference(self.layout.channels):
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
        if isinstance(state, GaussianRenderState):
            result = self._capture_state(state, cam)
        elif self._root_transforms:
            result = self._capture_state(GaussianRenderState(state), cam)
        else:
            result = self._binding.capture(
                object_to_world=state, cameras=cam, appearance_overrides=self._overrides
            )
        return view.with_value(
            GaussianImages(
                {name: getattr(result, name) for name in channels}, tuple(ids), env_ids
            )
        )
