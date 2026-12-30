# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""EmbodiChain public API for differentiable CUDA 3D Gaussian Splatting capture.

Isolates user code from internal DexSim ``dexsim.render.gaussian`` data types,
private scene arena names, and native target paths while remaining backward
compatible with native binding inputs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from embodichain.compute.geometry.lie import se3_exp
from embodichain.utils.math import look_at_to_pose

if TYPE_CHECKING:
    from embodichain.lab.sim.objects import VisualObject
    from embodichain.lab.sim.sensors import Camera
    from embodichain.lab.sim.sim_manager import SimulationManager

__all__ = [
    "GaussianAttributeOverride",
    "GaussianCameras",
    "GaussianCaptureBinding",
    "GaussianCaptureInputs",
    "GaussianPoseBinding",
    "se3_exp",
]


def _invert_rigid_transform(matrix: np.ndarray) -> np.ndarray:
    """Return the exact float64 SE(3) inverse of a 4x4 rigid transform."""
    mat = np.asarray(matrix, dtype=np.float64)
    rot_t = mat[:3, :3].T
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rot_t
    inv[:3, 3] = -(rot_t @ mat[:3, 3])
    return inv


def _orthonormalize_rigid(matrix: np.ndarray) -> np.ndarray:
    """Project a 4x4 rigid transform onto SO(3) x R^3 to avoid float32 drift."""
    mat = np.asarray(matrix, dtype=np.float64)
    u, _, vt = np.linalg.svd(mat[:3, :3])
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot
    out[:3, 3] = mat[:3, 3]
    return out


@dataclass(frozen=True)
class _GaussianTargetRecord:
    """Resolved native Gaussian capture handle paired with its managed owner."""

    handle: Any
    visual: VisualObject | None = None
    env_id: int | None = None
    element_index: int | None = None


@dataclass(frozen=True)
class GaussianCameras:
    """Pinhole camera views for differentiable CUDA 3DGS capture.

    ``K`` has shape ``(V, 3, 3)`` and ``world_to_optical`` has shape
    ``(V, 4, 4)`` in OpenCV optical coordinates (+X right, +Y down, +Z forward).
    Pass ``env_ids`` (one environment index per view, or a single index
    broadcast across all views; defaults to environment ``0``) instead of
    internal scene arena names.
    """

    K: torch.Tensor
    world_to_optical: torch.Tensor
    width: int
    height: int
    env_ids: tuple[int, ...] | Sequence[int] | None = None
    near: float | Sequence[float] = 0.01
    far: float | Sequence[float] = 1000.0
    view_ids: tuple[Any, ...] | None = None
    arenas: tuple[str, ...] | None = None

    @classmethod
    def from_look_at(
        cls,
        K: torch.Tensor | Sequence[Any],
        eye: torch.Tensor | Sequence[Any],
        target: torch.Tensor | Sequence[Any],
        *,
        width: int,
        height: int,
        up: torch.Tensor | Sequence[Any] = (0.0, 0.0, 1.0),
        env_ids: Sequence[int] | None = None,
        near: float | Sequence[float] = 0.01,
        far: float | Sequence[float] = 1000.0,
        view_ids: Sequence[Any] | None = None,
        device: str | torch.device | None = None,
    ) -> GaussianCameras:
        """Build calibrated ``GaussianCameras`` from world-space look-at vectors.

        Args:
            K: Intrinsics matrix ``(3, 3)`` (broadcast to all views) or
                ``(V, 3, 3)``.
            eye: Camera positions ``(3,)`` or ``(V, 3)`` in world coordinates.
            target: Look-at target points ``(3,)`` or ``(V, 3)``.
            width: Image width in pixels.
            height: Image height in pixels.
            up: World up direction ``(3,)`` or ``(V, 3)``.
            env_ids: Optional environment indices (length ``1`` or ``V``).
                Defaults to environment ``0`` for every view.
            near: Near clipping plane in world units.
            far: Far clipping plane in world units.
            view_ids: Optional view labels preserved on returned images.
            device: Target torch device (defaults to ``eye`` or ``K`` device,
                or ``"cuda"`` when CUDA is available).

        Returns:
            Calibrated :class:`GaussianCameras` in OpenCV optical convention.
        """
        resolved_device: torch.device
        if device is not None:
            resolved_device = torch.device(device)
        elif isinstance(eye, torch.Tensor):
            resolved_device = eye.device
        elif isinstance(K, torch.Tensor):
            resolved_device = K.device
        else:
            resolved_device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        eye_t = torch.as_tensor(eye, dtype=torch.float32, device=resolved_device)
        target_t = torch.as_tensor(target, dtype=torch.float32, device=resolved_device)
        up_t = torch.as_tensor(up, dtype=torch.float32, device=resolved_device)
        if eye_t.ndim == 1:
            eye_t = eye_t.unsqueeze(0)
        if target_t.ndim == 1:
            target_t = target_t.unsqueeze(0)
        if up_t.ndim == 1:
            up_t = up_t.unsqueeze(0)
        num_views = int(eye_t.shape[0])
        if target_t.shape[0] == 1 and num_views > 1:
            target_t = target_t.expand(num_views, -1)
        if up_t.shape[0] == 1 and num_views > 1:
            up_t = up_t.expand(num_views, -1)

        # look_at_to_pose returns optical-to-world (+X right, +Y down, +Z forward).
        opt_to_world = look_at_to_pose(eye_t, target_t, up_t)
        rot_w2o = opt_to_world[:, :3, :3].transpose(-1, -2)
        trans_w2o = -(rot_w2o @ opt_to_world[:, :3, 3:4])
        top = torch.cat((rot_w2o, trans_w2o), dim=-1)
        bottom = torch.tensor(
            [[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=resolved_device
        ).expand(num_views, 1, 4)
        world_to_optical = torch.cat((top, bottom), dim=-2).contiguous()

        K_t = torch.as_tensor(K, dtype=torch.float32, device=resolved_device)
        if K_t.ndim == 2:
            K_t = K_t.unsqueeze(0).expand(num_views, 3, 3).clone()
        elif K_t.ndim == 3 and K_t.shape[0] == 1 and num_views > 1:
            K_t = K_t.expand(num_views, 3, 3).clone()
        if K_t.shape != (num_views, 3, 3):
            raise ValueError(
                f"K must have shape (3, 3) or ({num_views}, 3, 3), got {tuple(K_t.shape)}."
            )

        resolved_env_ids = (
            tuple(int(i) for i in env_ids) if env_ids is not None else None
        )
        resolved_view_ids = tuple(view_ids) if view_ids is not None else None
        return cls(
            K=K_t.contiguous(),
            world_to_optical=world_to_optical,
            width=int(width),
            height=int(height),
            env_ids=resolved_env_ids,
            near=near,
            far=far,
            view_ids=resolved_view_ids,
        )

    @classmethod
    def from_camera(
        cls,
        camera: Camera,
        *,
        env_ids: Sequence[int] | None = None,
        device: str | torch.device | None = None,
    ) -> GaussianCameras:
        """Build calibrated ``GaussianCameras`` from a prepared EmbodiChain :class:`Camera`.

        Converts the camera's native OpenGL world pose (+X right, +Y up, -Z forward)
        into the OpenCV ``world_to_optical`` (+X right, +Y down, +Z forward) frame
        expected by differentiable Gaussian capture.

        Args:
            camera: Prepared :class:`~embodichain.lab.sim.sensors.Camera` sensor.
            env_ids: Optional subset of environment indices (defaults to all
                camera instances in environment order).
            device: Target device for ``K`` and ``world_to_optical`` tensors
                (defaults to ``"cuda"`` when CUDA is available, else ``"cpu"``).

        Returns:
            Calibrated :class:`GaussianCameras` matching the sensor's intrinsics,
            world poses, resolution, and clipping planes.
        """
        num_instances = int(getattr(camera, "num_instances", len(camera._entities)))
        ids = (
            tuple(range(num_instances))
            if env_ids is None
            else tuple(int(i) for i in env_ids)
        )
        if not ids:
            raise ValueError("GaussianCameras.from_camera() requires at least one env.")
        target_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        all_K = camera.get_intrinsics()
        K = torch.as_tensor(
            all_K[list(ids)], dtype=torch.float32, device=target_device
        ).contiguous()

        w2o_list = []
        for idx in ids:
            gl_c2w = np.asarray(
                camera._entities[idx].get_world_pose(), dtype=np.float64
            )
            opt_c2w = gl_c2w.copy()
            opt_c2w[:3, 1] = -opt_c2w[:3, 1]
            opt_c2w[:3, 2] = -opt_c2w[:3, 2]
            w2o_list.append(_invert_rigid_transform(opt_c2w).astype(np.float32))
        world_to_optical = torch.as_tensor(
            np.stack(w2o_list, axis=0), dtype=torch.float32, device=target_device
        ).contiguous()

        return cls(
            K=K,
            world_to_optical=world_to_optical,
            width=int(camera.cfg.width),
            height=int(camera.cfg.height),
            env_ids=ids,
            near=float(camera.cfg.near),
            far=float(camera.cfg.far),
        )


@dataclass(frozen=True)
class GaussianAttributeOverride:
    """Per-call differentiable appearance or local-transform override for one target.

    ``target`` may be a bound :class:`~embodichain.lab.sim.objects.VisualObject`,
    its UID string, an integer target index in binding order, or a native bound
    path. When the same ``VisualObject`` was bound across multiple environments
    or elements, pass ``env_id`` and/or ``element_id`` to disambiguate.
    """

    target: Any
    visual_index: int = 0
    env_id: int | None = None
    element_id: str | None = None
    sh: Any = None
    opacities: Any = None
    color_gain: Any = None
    opacity_gain: Any = None
    visual_to_object: Any = None


@dataclass(frozen=True)
class GaussianCaptureInputs:
    """Inputs for one differentiable CUDA 3DGS capture evaluation.

    Accepts either an EmbodiChain :class:`GaussianCameras`, a prepared
    :class:`~embodichain.lab.sim.sensors.Camera`, or a native DexSim camera
    descriptor.
    """

    cameras: GaussianCameras | Camera | Any
    object_to_world: Any = None
    attributes: tuple[GaussianAttributeOverride | Any, ...] = ()
    object_scale: Any = None


class GaussianCaptureBinding:
    """Managed EmbodiChain wrapper around DexSim's differentiable capture binding.

    Resolves EmbodiChain :class:`GaussianCameras`, :class:`Camera` sensors,
    :class:`~embodichain.lab.sim.objects.VisualObject` / UID targets, and
    environment indices into native DexSim capture calls automatically, while
    staying compatible with native ``dexsim.render.gaussian`` input objects.
    """

    def __init__(
        self,
        sim: SimulationManager,
        binding: Any,
        records: tuple[_GaussianTargetRecord, ...],
    ) -> None:
        self._sim = sim
        self._binding = binding
        self._records = records

    @property
    def native_binding(self) -> Any:
        """Return the underlying native DexSim capture binding instance."""
        return self._binding

    def _arena_names(self) -> tuple[str, ...]:
        return tuple(getattr(self._sim._spawn_scene, "arena_names", ()))

    def _target_key(self, index: int) -> Any:
        layout = getattr(self._binding, "layout", None)
        paths = getattr(layout, "paths", None) if layout is not None else None
        if paths is not None and index < len(paths):
            return paths[index]
        return self._records[index].handle

    def _matches_element(self, rec: _GaussianTargetRecord, element_id: str) -> bool:
        if rec.visual is None or rec.element_index is None:
            return False
        visual_binding = getattr(rec.visual, "_visual_binding", None)
        if visual_binding is None:
            return False
        elements = getattr(visual_binding, "elements", ())
        if rec.element_index >= len(elements):
            return False
        cfg = getattr(elements[rec.element_index], "config", None)
        return getattr(cfg, "id", None) == element_id

    def _resolve_override_target(self, override: GaussianAttributeOverride) -> Any:
        target = override.target
        if isinstance(target, int) and not isinstance(target, bool):
            if target < 0 or target >= len(self._records):
                raise IndexError(
                    f"GaussianAttributeOverride target index {target} is out of "
                    f"range for {len(self._records)} bound target(s)."
                )
            return self._target_key(target)

        matches: list[int] = []
        if isinstance(target, str):
            for idx, rec in enumerate(self._records):
                if rec.visual is None or rec.visual.uid != target:
                    continue
                if override.env_id is not None and rec.env_id != override.env_id:
                    continue
                if override.element_id is not None and not self._matches_element(
                    rec, override.element_id
                ):
                    continue
                matches.append(idx)
            if not matches:
                # Preserve direct native bound path strings.
                return target
        else:
            from embodichain.lab.sim.objects import VisualObject

            if isinstance(target, VisualObject):
                for idx, rec in enumerate(self._records):
                    if rec.visual is not target:
                        continue
                    if override.env_id is not None and rec.env_id != override.env_id:
                        continue
                    if override.element_id is not None and not self._matches_element(
                        rec, override.element_id
                    ):
                        continue
                    matches.append(idx)
                if not matches:
                    raise ValueError(
                        f"VisualObject {target.uid!r} is not bound in this capture binding."
                    )
            else:
                return target

        if len(matches) > 1:
            raise ValueError(
                f"GaussianAttributeOverride target {target!r} matched {len(matches)} "
                "bound entries; pass env_id and/or element_id to select one."
            )
        return self._target_key(matches[0])

    def _to_native_cameras(self, cameras: Any) -> Any:
        from embodichain.lab.sim.sensors import Camera

        if isinstance(cameras, Camera):
            cameras = GaussianCameras.from_camera(cameras)

        if not isinstance(cameras, GaussianCameras):
            return cameras

        from dexsim.render.gaussian import GaussianCameras as NativeGaussianCameras

        num_views = int(cameras.K.shape[0])
        if cameras.arenas is not None:
            arenas = tuple(cameras.arenas)
        else:
            arena_names = self._arena_names()
            if not arena_names:
                raise RuntimeError(
                    "GaussianCameras arena resolution requires a prepared SimulationManager."
                )
            if cameras.env_ids is None:
                env_ids = (0,) * num_views
            else:
                env_ids = tuple(int(i) for i in cameras.env_ids)
                if len(env_ids) == 1 and num_views > 1:
                    env_ids = env_ids * num_views
                elif len(env_ids) != num_views:
                    raise ValueError(
                        f"GaussianCameras.env_ids length ({len(env_ids)}) must match "
                        f"the number of camera views ({num_views}) or be 1."
                    )
            resolved_arenas: list[str] = []
            for env_id in env_ids:
                if env_id < 0 or env_id >= len(arena_names):
                    raise IndexError(
                        f"Environment index {env_id} is out of range for "
                        f"{len(arena_names)} arena(s)."
                    )
                resolved_arenas.append(arena_names[env_id])
            arenas = tuple(resolved_arenas)

        return NativeGaussianCameras(
            K=cameras.K,
            world_to_optical=cameras.world_to_optical,
            width=int(cameras.width),
            height=int(cameras.height),
            arenas=arenas,
            near=cameras.near,
            far=cameras.far,
            view_ids=cameras.view_ids,
        )

    def _to_native_override(self, override: Any) -> Any:
        if not isinstance(override, GaussianAttributeOverride):
            return override
        from dexsim.render.gaussian import (
            GaussianAttributeOverride as NativeGaussianAttributeOverride,
        )

        return NativeGaussianAttributeOverride(
            target=self._resolve_override_target(override),
            visual_index=int(override.visual_index),
            sh=override.sh,
            opacities=override.opacities,
            color_gain=override.color_gain,
            opacity_gain=override.opacity_gain,
            visual_to_object=override.visual_to_object,
        )

    def _to_native_inputs(self, inputs: GaussianCaptureInputs) -> Any:
        from dexsim.render.gaussian import (
            GaussianCaptureInputs as NativeGaussianCaptureInputs,
        )

        native_cameras = self._to_native_cameras(inputs.cameras)
        native_attrs = tuple(
            self._to_native_override(attr) for attr in inputs.attributes
        )
        return NativeGaussianCaptureInputs(
            cameras=native_cameras,
            object_to_world=inputs.object_to_world,
            attributes=native_attrs,
            object_scale=inputs.object_scale,
        )

    def capture(
        self,
        inputs: GaussianCaptureInputs | Any | None = None,
        *,
        cameras: GaussianCameras | Camera | Any | None = None,
        object_to_world: Any = None,
        attributes: Sequence[GaussianAttributeOverride | Any] = (),
        object_scale: Any = None,
    ) -> Any:
        """Render differentiable RGB/alpha images from the bound Gaussian scene.

        Callers may pass either keyword arguments directly (``cameras=...``,
        ``object_to_world=...``, ``attributes=...``, ``object_scale=...``), an
        EmbodiChain :class:`GaussianCaptureInputs`, or a native DexSim
        ``GaussianCaptureInputs`` instance.

        Args:
            inputs: Optional :class:`GaussianCaptureInputs` or native DexSim
                capture inputs. Mutually exclusive with keyword arguments.
            cameras: :class:`GaussianCameras`, prepared :class:`Camera` sensor,
                or native DexSim cameras when calling with keyword arguments.
            object_to_world: Optional ``(M, 4, 4)`` world poses in binding order.
            attributes: Optional sequence of :class:`GaussianAttributeOverride`
                entries.
            object_scale: Optional ``(M,)`` positive uniform object scale tensor.

        Returns:
            Differentiable capture images exposing ``rgb`` ``(V, H, W, 3)`` and
            ``alpha`` ``(V, H, W, 1)``.
        """
        if inputs is not None:
            if (
                cameras is not None
                or object_to_world is not None
                or attributes
                or object_scale is not None
            ):
                raise ValueError(
                    "Pass either a GaussianCaptureInputs object or keyword arguments, not both."
                )
            native_inputs = (
                self._to_native_inputs(inputs)
                if isinstance(inputs, GaussianCaptureInputs)
                else inputs
            )
        else:
            if cameras is None:
                raise ValueError(
                    "capture() requires either inputs or the cameras keyword argument."
                )
            native_inputs = self._to_native_inputs(
                GaussianCaptureInputs(
                    cameras=cameras,
                    object_to_world=object_to_world,
                    attributes=tuple(attributes),
                    object_scale=object_scale,
                )
            )
        return self._binding.capture(native_inputs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._binding, name)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._binding!r})"


class GaussianPoseBinding(GaussianCaptureBinding):
    """Managed wrapper around DexSim's pose binding that persists fitted poses.

    Inherits all EmbodiChain capture conveniences from
    :class:`GaussianCaptureBinding` while :meth:`apply_object_poses` writes
    detached fitted transforms back to the owning
    :class:`~embodichain.lab.sim.objects.VisualObject` instances and
    synchronizes native render state so subsequent renders preserve them.
    """

    def apply_object_poses(
        self,
        world_poses: Any,
        *,
        root_poses: Mapping[tuple[str, int], Any] | None = None,
    ) -> Any:
        """Apply detached native root matrices and reconcile managed owners.

        Args:
            world_poses: Rigid world matrices in this binding's native row order.
            root_poses: Optional logical VisualObject world poses keyed by UID
                and environment. All bound Gaussian elements must agree with
                these poses and their current offsets. This preserves element
                offsets while moving complete logical roots.

        Returns:
            The native publication receipt. Partial native failures retain their
            receipt and expose whether managed readback reconciliation succeeded.
        """
        from embodichain.compute.geometry.pose_checks import as_rigid_matrix

        if hasattr(world_poses, "requires_grad") and world_poses.requires_grad:
            raise ValueError("Detach fitted poses before applying them")
        raw = (
            world_poses.detach().cpu().numpy()
            if hasattr(world_poses, "detach")
            else world_poses
        )
        matrices = np.asarray(raw, dtype=np.float64)
        if matrices.ndim == 2:
            matrices = matrices[None]
        roots = {}
        if root_poses is not None:
            selected = {
                (rec.visual.uid, rec.env_id)
                for rec in self._records
                if rec.visual is not None
            }
            if (
                len(matrices) != len(self._records)
                or set(root_poses) != selected
                or any(rec.visual is None for rec in self._records)
            ):
                raise ValueError("Logical root updates must match the managed binding")
            for key, pose in root_poses.items():
                if hasattr(pose, "requires_grad") and pose.requires_grad:
                    raise ValueError("Detach logical root poses before applying them")
                roots[key] = as_rigid_matrix(pose)
            for index, rec in enumerate(self._records):
                expected = roots[(rec.visual.uid, rec.env_id)]
                if rec.element_index is not None:
                    expected = (
                        expected
                        @ rec.visual._visual_binding.get_gaussian_local_pose(
                            rec.element_index, rec.env_id
                        )
                    )
                    bound_indices = {
                        r.element_index
                        for r in self._records
                        if r.visual is rec.visual and r.env_id == rec.env_id
                    }
                    required_indices = {
                        i
                        for i, element in enumerate(rec.visual._visual_binding.elements)
                        if element.gaussian
                    }
                    if bound_indices != required_indices:
                        raise ValueError(
                            "Logical root writes must include every Gaussian element"
                        )
                if not np.allclose(matrices[index], expected, atol=1e-4, rtol=1e-5):
                    raise ValueError(
                        "Native matrices disagree with logical roots and element offsets"
                    )
        try:
            receipt = self._binding.apply_object_poses(world_poses)
        except Exception as error:
            if getattr(error, "receipt", None) is not None:
                try:
                    actual = np.stack(
                        [
                            _orthonormalize_rigid(rec.handle.get_world_pose())
                            for rec in self._records
                        ]
                    )
                    self._sync_managed_poses(actual, {})
                    error.managed_reconciled = True
                except Exception as reconciliation:
                    error.managed_reconciled = False
                    error.reconciliation_error = str(reconciliation)
            raise
        published = getattr(receipt, "world_poses", matrices)
        try:
            self._sync_managed_poses(np.asarray(published, dtype=np.float64), roots)
        except Exception as error:
            error.receipt = receipt
            error.managed_reconciled = False
            error.reconciliation_error = str(error)
            raise
        return receipt

    def _sync_managed_poses(
        self, matrices: np.ndarray, roots: Mapping[tuple[str, int], np.ndarray]
    ) -> None:
        scene = self._sim._spawn_scene.builder.result
        arena_names = self._arena_names()
        owner_updates: dict[int, tuple[VisualObject, list[tuple[int, np.ndarray]]]] = {}
        updated_managed = False

        def _queue_owner_update(
            visual: VisualObject, env_id: int, matrix: np.ndarray
        ) -> None:
            key = id(visual)
            if key not in owner_updates:
                owner_updates[key] = (visual, [])
            owner_updates[key][1].append((env_id, matrix))

        for idx, rec in enumerate(self._records):
            if rec.visual is None or rec.env_id is None:
                continue
            updated_managed = True
            if scene is not None and rec.env_id < len(arena_names):
                arena_root = np.asarray(
                    scene.get_arena(arena_names[rec.env_id])
                    .get_root_node()
                    .get_world_pose(),
                    dtype=np.float64,
                )
            else:
                arena_root = np.eye(4, dtype=np.float64)
            root_key = (rec.visual.uid, rec.env_id)
            if root_key in roots:
                entries = owner_updates.get(id(rec.visual), (rec.visual, []))[1]
                if not any(env == rec.env_id for env, _ in entries):
                    _queue_owner_update(
                        rec.visual,
                        rec.env_id,
                        _orthonormalize_rigid(
                            _invert_rigid_transform(arena_root) @ roots[root_key]
                        ),
                    )
                continue
            arena_local = _invert_rigid_transform(arena_root) @ matrices[idx]
            if rec.element_index is None:
                _queue_owner_update(
                    rec.visual, rec.env_id, _orthonormalize_rigid(arena_local)
                )
                continue
            visual_binding = getattr(rec.visual, "_visual_binding", None)
            if visual_binding is None:
                _queue_owner_update(
                    rec.visual, rec.env_id, _orthonormalize_rigid(arena_local)
                )
                continue
            if len(visual_binding.elements) == 1:
                elem_local = visual_binding.get_gaussian_local_pose(
                    rec.element_index, rec.env_id
                ).astype(np.float64)
                owner_local = arena_local @ _invert_rigid_transform(elem_local)
                _queue_owner_update(
                    rec.visual, rec.env_id, _orthonormalize_rigid(owner_local)
                )
            else:
                owner_local = (
                    rec.visual.get_local_pose(to_matrix=True, env_ids=[rec.env_id])[0]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                elem_local = _orthonormalize_rigid(
                    _invert_rigid_transform(owner_local) @ arena_local
                )
                visual_binding.set_gaussian_local_pose(
                    rec.element_index, rec.env_id, elem_local
                )

        for visual, entries in owner_updates.values():
            env_ids = [env for env, _ in entries]
            pose_tensor = torch.as_tensor(
                np.stack([mat for _, mat in entries], axis=0),
                dtype=torch.float32,
                device=visual.device,
            )
            visual.set_local_pose(pose_tensor, env_ids=env_ids)

        if updated_managed:
            self._sim.sync_render_state()
