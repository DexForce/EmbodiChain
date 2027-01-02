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
from typing import TYPE_CHECKING, Any

from .protocols import CameraViews, RenderOptions, StateFrame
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
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.diff.gaussian_capture import GaussianCaptureBinding
    from .pose_fit import PoseEstimate, VisualPoseReceipt

__all__ = ["GaussianRenderer"]


class GaussianRenderer:
    """Render an explicit state without changing or stepping the owning Scene.

    Construct managed renderers with SimulationManager.create_gaussian_renderer.
    Camera/environment rows and logical root identities are always explicit.
    """

    def __init__(
        self,
        binding: GaussianCaptureBinding,
        *,
        arena_names: Sequence[str],
        roots: Sequence[GaussianTarget],
        root_rows: Sequence[int],
        element_ids: Sequence[str],
    ) -> None:
        roots, root_rows, element_ids = (
            tuple(roots),
            tuple(root_rows),
            tuple(element_ids),
        )
        if len(root_rows) != len(binding.layout.paths) or set(root_rows) != set(
            range(len(roots))
        ):
            raise ValueError(
                "Native binding rows must cover the explicit logical roots"
            )
        if len(set(roots)) != len(roots) or len(element_ids) != len(
            binding.layout.visuals
        ):
            raise ValueError(
                "Root identities and visual element metadata must be unambiguous"
            )
        self._binding = binding
        self._identity = object()
        self._arena_names = tuple(arena_names)
        self._root_transforms = tuple((row, None) for row in root_rows)
        self._companion_offsets = {}
        self._sources = {}
        self._set_layout(roots, root_rows, element_ids)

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
    def from_simulation(
        cls,
        sim: SimulationManager,
        targets: Sequence[GaussianTarget],
        *,
        state_mode: str = "live",
    ) -> GaussianRenderer:
        """Bind logical visual roots through the current managed capture owner."""
        if state_mode not in ("live", "snapshot"):
            raise ValueError("state_mode must be live or snapshot")
        targets = tuple(targets)
        if any(not isinstance(target, GaussianTarget) for target in targets):
            raise TypeError("Select explicit GaussianTarget(object_uid, env_id) values")
        if len(set(targets)) != len(targets):
            raise ValueError("Select unique logical Gaussian targets")
        records, rows, locals_ = [], [], []
        for row, target in enumerate(targets):
            selected = sim._resolve_gaussian_capture_records(
                [target.object_uid], env_ids=[target.env_id]
            )
            for record in selected:
                if record.visual is None or record.env_id != target.env_id:
                    raise ValueError(
                        "GS-World targets must be managed visual objects in their selected environment"
                    )
                records.append(record)
                rows.append(row)
                local = None
                if record.visual is not None and record.element_index is not None:
                    local = record.visual._visual_binding.get_gaussian_local_pose(
                        record.element_index, record.env_id
                    )
                locals_.append(local)
        binding = sim.bind_gaussian_capture([record.handle for record in records])
        element_ids = []
        for info in binding.layout.visuals:
            record = records[info.root_index]
            if record.element_index is not None:
                element_ids.append(
                    record.visual._visual_binding.elements[
                        record.element_index
                    ].config.id
                )
            else:
                elements = [
                    element
                    for element in record.visual.get_visual_elements()
                    if element["representation"] == "gaussian_splat"
                ]
                if info.visual_index >= len(elements):
                    raise ValueError("Native Gaussian element metadata is incomplete")
                element_ids.append(str(elements[info.visual_index]["id"]))
        renderer = cls(
            binding,
            arena_names=sim._spawn_scene.arena_names,
            roots=targets,
            root_rows=rows,
            element_ids=element_ids,
        )
        renderer._manager = sim
        renderer._scene_identity = id(sim._spawn_scene.builder.result)
        renderer._topology_revision = int(
            sim._spawn_scene.builder.result.topology_revision
        )
        renderer._managed_records = tuple(records)
        renderer._root_transforms = tuple(zip(rows, locals_))
        renderer._companion_offsets = {
            visual: locals_[info.root_index]
            for visual, info in zip(
                renderer.layout.visuals, binding.layout.visuals, strict=True
            )
            if locals_[info.root_index] is not None
        }
        return renderer.snapshot() if state_mode == "snapshot" else renderer

    @property
    def binding_identity(self) -> object:
        """Opaque identity token associating rendered frames and estimates with this binding."""
        return self._identity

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
            input_representation="managed_scene",
        )

    def validate(self) -> None:
        """Reject expired native bindings and changed managed element relationships."""
        if hasattr(self, "_manager"):
            builder = getattr(
                getattr(self._manager, "_spawn_scene", None), "builder", None
            )
            scene = getattr(builder, "result", None)
            if (
                scene is None
                or id(scene) != self._scene_identity
                or int(scene.topology_revision) != self._topology_revision
            ):
                raise RuntimeError(
                    "Scene closed or topology changed; rebind the renderer"
                )
        self._binding.initial_object_to_world(device="cpu")
        if not hasattr(self, "_managed_records"):
            return
        import numpy as np

        for index, record in enumerate(self._managed_records):
            if (
                self._manager._visual_objects.get(record.visual.uid)
                is not record.visual
            ):
                raise RuntimeError(
                    "Managed Gaussian target was replaced; rebind the renderer"
                )
            local = self._root_transforms[index][1]
            if local is not None:
                current = record.visual._visual_binding.get_gaussian_local_pose(
                    record.element_index, record.env_id
                )
                if not np.allclose(current, local, atol=1e-6, rtol=1e-6):
                    raise RuntimeError(
                        "Managed visual offset changed; rebind the renderer"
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
        if (
            outputs
            and "rgb" not in outputs
            and set(gradients).intersection(("sh", "color_gain"))
        ):
            raise ValueError("Appearance derivatives require an RGB output")

    def snapshot(self) -> GaussianRenderer:
        """Freeze the published Gaussian base and keep the existing visual keys.

        Camera and per-call tensors remain caller-owned. Recreate the binding
        after a Gaussian topology change. Each render retains its own graph.

        Returns:
            A renderer that replays the same base until its binding expires.
        """
        self.validate()
        if self.capabilities.state_mode == "snapshot":
            return self
        if hasattr(self, "_manager"):
            self._manager.sync_render_state()
        frozen = copy(self)
        frozen._binding = self._binding.snapshot()
        frozen._baseline_instances = {}
        if hasattr(self, "_managed_records"):
            for visual, info in zip(
                self.layout.visuals, self._binding.layout.visuals, strict=True
            ):
                record = self._managed_records[info.root_index]
                if record.element_index is not None:
                    visual_binding = record.visual._visual_binding
                    state = visual_binding.gaussian_state[record.element_index]
                    frozen._baseline_instances[visual] = {
                        key: value[record.env_id].copy() for key, value in state.items()
                    }
                    frozen._baseline_instances[visual]["visible"] = bool(
                        visual_binding.visibility[record.env_id]
                        and state["visible"][record.env_id]
                    )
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
        return torch.stack([roots[row] for row in range(len(self.layout.roots))])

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
            GaussianCaptureInputs(cameras, poses, tuple(overrides), **extra)
        )

    def render(
        self,
        view: StateFrame[GaussianRenderState],
        cameras: GaussianViews,
        channels: Sequence[str],
        *,
        options: RenderOptions | None = None,
    ) -> StateFrame[GaussianImages]:
        """Render one state from multiple cameras with first-order autograd."""
        if options is not None:
            if not isinstance(options, RenderOptions):
                raise TypeError("options must be a RenderOptions instance or None")
            if options.spp != 1:
                raise ValueError(
                    "GaussianRenderer only supports deterministic spp=1, "
                    f"got spp={options.spp}"
                )
            if options.enable_restir or options.enable_param_space_restir:
                raise ValueError(
                    "GaussianRenderer does not support enable_restir or "
                    "enable_param_space_restir"
                )
            if options.adjoint_seed is not None:
                raise ValueError(
                    "GaussianRenderer does not support dual-seed adjoint_seed"
                )
        self.validate()
        if (
            not isinstance(view, StateFrame)
            or not isinstance(view.value, GaussianRenderState)
            or not isinstance(cameras, GaussianViews)
        ):
            raise TypeError(
                "Use a GaussianRenderState frame and explicit GaussianViews"
            )
        if isinstance(cameras.cameras, CameraViews):
            if cameras.cameras.camera_model != "pinhole":
                raise ValueError(
                    "GaussianRenderer only supports camera_model='pinhole', "
                    f"got {cameras.cameras.camera_model!r}"
                )
            if cameras.cameras.shutter_end_world_to_optical is not None:
                raise ValueError(
                    "GaussianRenderer does not support rolling-shutter cameras"
                )
        if not channels or len(set(channels)) != len(channels):
            raise ValueError("Select nonempty, unique channels")
        self.require(outputs=channels)
        env_ids = cameras.env_ids
        if any(i >= len(self._arena_names) for i in env_ids):
            raise ValueError("Unknown environment in GaussianViews")
        arenas = tuple(self._arena_names[i] for i in env_ids)
        cameras = cameras.cameras
        if len(arenas) != len(cameras.intrinsics):
            raise ValueError("A bound arena is required for every camera view")
        ids = (
            cameras.view_ids
            if cameras.view_ids is not None
            else tuple(range(len(arenas)))
        )
        from dexsim.render.gaussian import GaussianCameras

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
        result = self._capture_state(view.value, cam)
        return view.with_value(
            GaussianImages(
                {name: getattr(result, name) for name in channels},
                tuple(ids),
                env_ids,
                binding_identity=self._identity,
            )
        )

    def apply_visual_poses(
        self,
        sim: Any,
        estimate: PoseEstimate,
        *,
        targets: Sequence[GaussianTarget],
    ) -> VisualPoseReceipt:
        """Apply explicitly selected logical roots through current managed bindings.

        Args:
            sim: The same SimulationManager that owns this live binding.
            estimate: A bound, detached pose estimate with unchanged target identities.
            targets: Nonempty unique logical roots to write. Element-offset selection
                is deliberately separate from this root-pose API.

        Returns:
            Native publication and managed reconciliation outcomes for selected rows.

        Raises:
            ValueError: Snapshot binding, mismatched SimulationManager, invalid
                poses, or mismatched target selection.
            RuntimeError: Stale scene, target, or visual relationships.
            VisualPoseApplicationError: Partial publication, with a receipt. Rebind
                after reconciliation before attempting a new update.
        """
        import torch

        from embodichain.compute.geometry.pose_checks import as_rigid_matrix
        from .pose_fit import VisualPoseApplicationError, VisualPoseReceipt

        if self.capabilities.state_mode != "live":
            raise ValueError(
                "Apply visual poses through a live GaussianRenderer binding, not a snapshot"
            )
        if getattr(self, "_manager", None) is not sim:
            raise ValueError(
                "Estimate has no current binding to this SimulationManager"
            )
        if estimate._binding is not self:
            raise ValueError("Estimate has no current binding to this GaussianRenderer")
        selected_targets = tuple(targets)
        if (
            not selected_targets
            or any(
                not isinstance(target, GaussianTarget) for target in selected_targets
            )
            or len(set(selected_targets)) != len(selected_targets)
        ):
            raise ValueError("Explicitly select distinct logical Gaussian roots")
        if estimate.targets != self.layout.roots or set(selected_targets) - set(
            estimate.targets
        ):
            raise ValueError(
                "Estimate target identities do not match the current binding"
            )
        if (
            estimate.object_to_world.shape != (len(estimate.targets), 4, 4)
            or estimate.object_to_world.requires_grad
        ):
            raise ValueError(
                "Supply detached world poses matching the estimate's roots"
            )
        for target in selected_targets:
            as_rigid_matrix(estimate.object_to_world[estimate.targets.index(target)])
        self.validate()

        records, matrices, root_poses = [], [], {}
        for record, (row, local) in zip(
            self._managed_records, self._root_transforms, strict=True
        ):
            target = self.layout.roots[row]
            if target not in selected_targets:
                continue
            matrix = estimate.object_to_world[row]
            root_poses[(target.object_uid, target.env_id)] = matrix
            records.append(record)
            matrices.append(
                matrix if local is None else matrix @ matrix.new_tensor(local)
            )
        binding = sim.bind_gaussian_poses([record.handle for record in records])

        def receipt(native: Any, status: str, reconciled: bool) -> VisualPoseReceipt:
            accepted = set(getattr(native, "accepted_paths", ()))
            uncertain = set(getattr(native, "uncertain_paths", ()))
            entries = []
            for path, record in zip(binding.layout.paths, records, strict=True):
                state = (
                    "published"
                    if status == "published"
                    else (
                        "uncertain"
                        if path in uncertain
                        else "accepted" if path in accepted else "unapplied"
                    )
                )
                element = (
                    None
                    if record.element_index is None
                    else record.visual._visual_binding.elements[
                        record.element_index
                    ].config.id
                )
                entries.append(
                    {
                        "object_uid": record.visual.uid,
                        "env_id": record.env_id,
                        "element_id": element,
                        "native_path": path,
                        "status": state,
                    }
                )
            return VisualPoseReceipt(
                selected_targets, status, tuple(entries), reconciled, native
            )

        try:
            native = binding.apply_object_poses(
                torch.stack(matrices).detach(), root_poses=root_poses
            )
        except Exception as error:
            native = getattr(error, "receipt", None)
            if native is None:
                raise
            raise VisualPoseApplicationError(
                receipt(
                    native,
                    "failed",
                    bool(getattr(error, "managed_reconciled", False)),
                )
            ) from error
        return receipt(native, "published", True)
