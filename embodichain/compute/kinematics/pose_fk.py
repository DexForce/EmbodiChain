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

"""Scene-independent pose-only FK with explicit joint and frame ordering."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import math
from pathlib import Path
from threading import Lock
from typing import Any
from xml.etree import ElementTree as ET

import torch

__all__ = ["KinematicModel", "FrameSelection", "BatchedPoseFK", "FKWorkspace"]

_IDENTITY = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def _vector(value: str | None, default: tuple[float, ...]) -> tuple[float, ...]:
    result = default if value is None else tuple(float(v) for v in value.split())
    if len(result) != len(default) or not all(math.isfinite(v) for v in result):
        raise ValueError(
            "URDF geometry must have finite components of the expected size"
        )
    return result


def _rpy_quaternion(rpy: tuple[float, ...]) -> tuple[float, ...]:
    r, p, y = (angle * 0.5 for angle in rpy)
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


@dataclass(frozen=True)
class KinematicModel:
    """Immutable fixed-root geometry; no meshes, dynamics or backend objects.

    Construct with :meth:`from_urdf` or :meth:`from_urdf_file`. ``joint_names``
    defines input order and includes every independent movable joint exactly once.
    Link arrays are parent-before-child, with the root at index zero.
    """

    joint_names: tuple[str, ...]
    link_names: tuple[str, ...]
    parents: tuple[int, ...]
    joint_indices: tuple[int, ...]
    joint_types: tuple[int, ...]
    origins: tuple[tuple[float, ...], ...]
    axes: tuple[tuple[float, ...], ...]
    position_limits: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        for name in (
            "joint_names",
            "link_names",
            "parents",
            "joint_indices",
            "joint_types",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for name in ("origins", "axes", "position_limits"):
            object.__setattr__(self, name, tuple(tuple(x) for x in getattr(self, name)))
        count = len(self.link_names)
        if (
            not count
            or len(set(self.link_names)) != count
            or len(set(self.joint_names)) != len(self.joint_names)
        ):
            raise ValueError("Kinematic link and joint names must be unique")
        if any(
            len(getattr(self, name)) != count
            for name in ("parents", "joint_indices", "joint_types", "origins", "axes")
        ):
            raise ValueError("All link geometry arrays must have one entry per link")
        if (
            self.parents[0] != -1
            or self.joint_indices[0] != -1
            or self.joint_types[0] != 0
            or self.origins[0] != _IDENTITY
        ):
            raise ValueError("The first link must be an identity fixed root")
        if any(
            not 0 <= parent < link for link, parent in enumerate(self.parents[1:], 1)
        ):
            raise ValueError("Link topology must be parent-before-child")
        movable = []
        for index, kind in enumerate(self.joint_types):
            if kind not in (0, 1, 2):
                raise ValueError("Unsupported kinematic joint type")
            joint = self.joint_indices[index]
            if (kind == 0 and joint != -1) or (
                kind != 0 and not 0 <= joint < len(self.joint_names)
            ):
                raise ValueError("Invalid movable-joint index")
            if kind:
                movable.append(joint)
            axis, origin = self.axes[index], self.origins[index]
            if (
                len(axis) != 3
                or len(origin) != 7
                or not all(math.isfinite(v) for v in (*axis, *origin))
            ):
                raise ValueError(
                    "Kinematic geometry must be finite xyz/xyzw and axis values"
                )
            if not math.isclose(sum(v * v for v in origin[3:]), 1.0, abs_tol=1e-6):
                raise ValueError("Origin quaternions must have unit norm")
            if kind and not math.isclose(sum(v * v for v in axis), 1.0, abs_tol=1e-6):
                raise ValueError("Movable axes must have unit norm")
        if sorted(movable) != list(range(len(self.joint_names))):
            raise ValueError("Every movable joint must occur exactly once")
        if len(self.position_limits) != len(self.joint_names) or any(
            len(limits) != 2
            or any(math.isnan(v) for v in limits)
            or limits[0] > limits[1]
            for limits in self.position_limits
        ):
            raise ValueError("Position limits must match the joint order")

    @classmethod
    def from_urdf(
        cls, urdf: str, joint_names: Sequence[str] | None = None
    ) -> KinematicModel:
        """Parse URDF XML geometry without opening visual or collision assets.

        Args:
            urdf: XML text, not a path.
            joint_names: Explicit movable-joint input order; XML order if omitted.

        Returns:
            A fixed-root model supporting fixed, revolute, continuous and prismatic
            joints. Mimic and multi-coordinate joints are rejected.
        """
        xml = ET.fromstring(urdf)
        links = tuple(link.attrib["name"] for link in xml.findall("link"))
        joints = xml.findall("joint")
        if not links or len(set(links)) != len(links):
            raise ValueError("URDF link names must be nonempty and unique")
        names = tuple(joint.attrib["name"] for joint in joints)
        if len(set(names)) != len(names):
            raise ValueError("URDF joint names must be unique")
        movable = tuple(j.attrib["name"] for j in joints if j.attrib["type"] != "fixed")
        order = movable if joint_names is None else tuple(joint_names)
        if len(set(order)) != len(order) or set(order) != set(movable):
            raise ValueError("joint_names must name every movable joint exactly once")
        by_parent: dict[str, list[ET.Element]] = {}
        children: set[str] = set()
        limits: dict[str, tuple[float, float]] = {}
        for joint in joints:
            kind = joint.attrib["type"]
            if kind not in ("fixed", "revolute", "continuous", "prismatic"):
                raise ValueError(f"Unsupported joint type: {kind}")
            if joint.find("mimic") is not None:
                raise ValueError(
                    "Mimic joints require an explicit supported coordinate mapping"
                )
            parent, child = joint.find("parent"), joint.find("child")
            if parent is None or child is None:
                raise ValueError("Each URDF joint needs parent and child links")
            parent_name, child_name = parent.attrib["link"], child.attrib["link"]
            if (
                parent_name not in links
                or child_name not in links
                or child_name in children
            ):
                raise ValueError("URDF joints must form a tree of declared links")
            children.add(child_name)
            by_parent.setdefault(parent_name, []).append(joint)
            if kind == "continuous":
                limits[joint.attrib["name"]] = (-math.inf, math.inf)
            elif kind != "fixed":
                limit = joint.find("limit")
                if (
                    limit is None
                    or "lower" not in limit.attrib
                    or "upper" not in limit.attrib
                ):
                    raise ValueError(
                        "Bounded movable joints require lower/upper limits"
                    )
                lower, upper = float(limit.attrib["lower"]), float(
                    limit.attrib["upper"]
                )
                if (
                    not math.isfinite(lower)
                    or not math.isfinite(upper)
                    or lower > upper
                ):
                    raise ValueError("Joint limits must be finite and ordered")
                limits[joint.attrib["name"]] = (lower, upper)
        roots = set(links) - children
        if len(roots) != 1:
            raise ValueError("URDF must contain exactly one rooted tree")
        root = next(iter(roots))
        visited = [root]
        parents, indices, kinds = [-1], [-1], [0]
        origins, axes = [_IDENTITY], [(0.0, 0.0, 0.0)]
        cursor = 0
        while cursor < len(visited):
            for joint in by_parent.get(visited[cursor], ()):
                child = joint.find("child").attrib["link"]
                if child in visited:
                    raise ValueError("URDF has a cycle")
                origin = joint.find("origin")
                xyz = _vector(
                    None if origin is None else origin.get("xyz"), (0.0, 0.0, 0.0)
                )
                rpy = _vector(
                    None if origin is None else origin.get("rpy"), (0.0, 0.0, 0.0)
                )
                kind = joint.attrib["type"]
                axis_node = joint.find("axis")
                axis = _vector(
                    None if axis_node is None else axis_node.get("xyz"), (1.0, 0.0, 0.0)
                )
                norm = math.sqrt(sum(v * v for v in axis))
                if kind != "fixed" and norm == 0:
                    raise ValueError("Movable joint axes must be nonzero")
                visited.append(child)
                parents.append(cursor)
                indices.append(
                    -1 if kind == "fixed" else order.index(joint.attrib["name"])
                )
                kinds.append(0 if kind == "fixed" else 2 if kind == "prismatic" else 1)
                origins.append((*xyz, *_rpy_quaternion(rpy)))
                axes.append(
                    (0.0, 0.0, 0.0)
                    if kind == "fixed"
                    else tuple(v / norm for v in axis)
                )
            cursor += 1
        if len(visited) != len(links):
            raise ValueError("URDF contains disconnected links or a cycle")
        return cls(
            order,
            tuple(visited),
            tuple(parents),
            tuple(indices),
            tuple(kinds),
            tuple(origins),
            tuple(axes),
            tuple(limits[name] for name in order),
        )

    @classmethod
    def from_urdf_file(
        cls, path: str | Path, joint_names: Sequence[str] | None = None
    ) -> KinematicModel:
        """Read XML from ``path`` and parse it with the explicit joint order."""
        return cls.from_urdf(Path(path).read_text(encoding="utf-8"), joint_names)


@dataclass(frozen=True)
class FrameSelection:
    """Ordered output links and optional link-to-frame xyz/xyzw transforms.

    Repeated links are allowed for distinct attached frames. Empty ``offsets``
    selects link origins; otherwise one unit-quaternion transform is required
    per link. Output transforms are relative to the model root.
    """

    link_names: tuple[str, ...]
    offsets: tuple[tuple[float, ...], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "link_names", tuple(self.link_names))
        offsets = (
            tuple(tuple(x) for x in self.offsets)
            if self.offsets
            else (_IDENTITY,) * len(self.link_names)
        )
        if not self.link_names or len(offsets) != len(self.link_names):
            raise ValueError(
                "Select at least one link and provide one offset per frame"
            )
        for offset in offsets:
            if len(offset) != 7 or not all(math.isfinite(v) for v in offset):
                raise ValueError("Frame offsets must contain finite xyz/xyzw values")
            if not math.isclose(sum(v * v for v in offset[3:]), 1.0, abs_tol=1e-6):
                raise ValueError("Frame offset quaternions must have unit norm")
        object.__setattr__(self, "offsets", offsets)


def _quat_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    av, bv = torch.broadcast_tensors(a[..., :3], b[..., :3])
    aw, bw = a[..., 3:], b[..., 3:]
    return torch.cat(
        (
            aw * bv + bw * av + torch.linalg.cross(av, bv),
            aw * bw - (av * bv).sum(-1, keepdim=True),
        ),
        -1,
    )


def _compose(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    av, bv = torch.broadcast_tensors(a[..., 3:6], b[..., :3])
    cross = 2.0 * torch.linalg.cross(av, bv)
    position = a[..., :3] + bv + a[..., 6:] * cross + torch.linalg.cross(av, cross)
    return torch.cat((position, _quat_multiply(a[..., 3:], b[..., 3:])), -1)


class BatchedPoseFK:
    """Evaluate selected fixed-root frames without velocities or a scene.

    Args:
        model: Immutable topology and explicit full movable-joint order.
        frames: Output link order and fixed attachments.
        device: Input and output device.
        dtype: Torch backend supports float32/64; Warp supports float32.
        backend: ``auto`` selects Torch on CPU and Warp on CUDA.

    Calls accept ``q`` of shape ``(..., J)`` and return ``(..., F, 7)`` in
    xyz/xyzw order. Ordinary results own stable storage. First-order gradients
    with respect to q are supported; limits are not silently projected.
    """

    def __init__(
        self,
        model: KinematicModel,
        frames: FrameSelection,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        backend: str = "auto",
    ) -> None:
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("FK requires float32 or float64")
        self.model, self.frames = model, frames
        self.device = torch.empty(0, device=device).device
        self.dtype = dtype
        self.backend = (
            ("warp" if self.device.type == "cuda" else "torch")
            if backend == "auto"
            else backend
        )
        if self.backend not in ("torch", "warp"):
            raise ValueError("backend must be auto, torch or warp")
        if self.backend == "warp" and dtype != torch.float32:
            raise TypeError("Warp pose FK supports float32 only")
        try:
            self._frame_indices = tuple(
                model.link_names.index(name) for name in frames.link_names
            )
        except ValueError as error:
            raise ValueError("Requested frame link is absent from the model") from error
        self._origins = torch.tensor(model.origins, dtype=dtype, device=self.device)
        self._axes = torch.tensor(model.axes, dtype=dtype, device=self.device)
        self._offsets = torch.tensor(frames.offsets, dtype=dtype, device=self.device)
        self._warp: Any = None
        if self.backend == "warp":
            from ._warp.pose_fk import WarpPoseFK

            self._warp = WarpPoseFK(self)

    def __call__(
        self, q: torch.Tensor, *, workspace: FKWorkspace | None = None
    ) -> torch.Tensor:
        """Return root-relative poses; workspace results are borrowed until exit."""
        if q.ndim < 1 or q.shape[-1] != len(self.model.joint_names):
            raise ValueError("q must end in the model's full movable-joint dimension")
        if q.device != self.device or q.dtype != self.dtype:
            raise ValueError("q must share the FK device and dtype")
        slot = None if workspace is None else workspace._acquire(self, q)
        if not math.prod(q.shape[:-1]):
            return (
                q.new_empty((*q.shape[:-1], len(self.frames.link_names), 7))
                + q.sum(-1)[..., None, None] * 0
            )
        if self._warp is not None:
            return self._warp.evaluate(q, slot, workspace)
        poses = [self._origins[0].expand(*q.shape[:-1], 7)]
        for index in range(1, len(self.model.link_names)):
            kind = self.model.joint_types[index]
            relative = self._origins[index].expand(*q.shape[:-1], 7)
            if kind:
                value = q[..., self.model.joint_indices[index], None]
                if kind == 1:
                    motion = torch.cat(
                        (
                            torch.zeros_like(value).expand(*value.shape[:-1], 3),
                            (value * 0.5).sin() * self._axes[index],
                            (value * 0.5).cos(),
                        ),
                        -1,
                    )
                else:
                    motion = torch.cat(
                        (
                            value * self._axes[index],
                            torch.zeros_like(value).expand(*value.shape[:-1], 3),
                            torch.ones_like(value),
                        ),
                        -1,
                    )
                relative = _compose(relative, motion)
            poses.append(_compose(poses[self.model.parents[index]], relative))
        result = _compose(
            torch.stack([poses[i] for i in self._frame_indices], -2), self._offsets
        )
        if q.requires_grad and not result.requires_grad:
            result = result + q.sum(-1)[..., None, None] * 0
        if workspace is not None:
            workspace._track_torch(result)
        return result


class FKWorkspace:
    """Exclusive bounded rollout storage for one FK operator and batch shape.

    Warp buffers are allocated once per horizon slot; Torch retains ordinary
    autograd-owned results and uses this object only for capacity/lifecycle checks.
    Use ``with workspace.rollout(horizon):`` around forward and backward. Each
    differentiable transition has its own slot and supports one backward. An
    exception abandons the graph; backward after exit is invalid. Gradients
    returned by backward own storage and survive workspace reuse.

    Borrowed Warp results must be copied before keeping them outside the context.
    A non-differentiable workspace cycles through at most two slots, so copy any
    result needed after two subsequent calls, even within the same context.
    CUDA forward, backward and result consumers must use the context's one Torch
    stream. Later contexts can use different streams; reuse waits for prior work,
    including cleanup after exceptions. Concurrent rollouts need separate workspaces.
    """

    def __init__(
        self,
        fk: BatchedPoseFK,
        batch_shape: int | Sequence[int],
        max_horizon: int,
        *,
        differentiable: bool = True,
    ) -> None:
        self.fk = fk
        self.batch_shape = (
            (batch_shape,) if isinstance(batch_shape, int) else tuple(batch_shape)
        )
        if max_horizon < 1 or any(n < 1 for n in self.batch_shape):
            raise ValueError(
                "Workspace batch dimensions and max_horizon must be positive"
            )
        self.max_horizon, self.differentiable = max_horizon, differentiable
        self._active, self._generation, self._step, self._pending = False, 0, 0, 0
        self._lock = Lock()
        self._horizon = 0
        self._event: Any = None
        self._stream: Any = None
        count = max_horizon if differentiable else min(2, max_horizon)
        self._slots = (
            [
                fk._warp.allocate(math.prod(self.batch_shape), differentiable)
                for _ in range(count)
            ]
            if fk._warp is not None
            else []
        )
        if fk.device.type == "cuda":
            self._event = torch.cuda.Event()
            self._event.record(torch.cuda.current_stream(fk.device))

    @contextmanager
    def rollout(self, horizon: int) -> Iterator[FKWorkspace]:
        """Lease the workspace through backward; nested/incomplete graphs fail."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("FKWorkspace already owns a live rollout")
        try:
            if not 1 <= horizon <= self.max_horizon:
                raise ValueError("Rollout horizon exceeds workspace capacity")
            if self._event is not None:
                torch.cuda.current_stream(self.fk.device).wait_event(self._event)
            self._stream = (
                torch.cuda.current_stream(self.fk.device)
                if self.fk.device.type == "cuda"
                else None
            )
            self._active, self._horizon = True, horizon
            self._generation += 1
            self._step = self._pending = 0
            try:
                yield self
                if self._pending:
                    raise RuntimeError("Finish backward before releasing FKWorkspace")
            finally:
                scope = (
                    torch.cuda.stream(self._stream)
                    if self._stream is not None
                    else nullcontext()
                )
                with scope:
                    if self.fk._warp is not None:
                        for slot in self._slots[: min(self._step, len(self._slots))]:
                            self.fk._warp.release(slot)
                    if self._event is not None:
                        self._event.record(self._stream)
        finally:
            self._active = False
            self._lock.release()

    def _acquire(self, fk: BatchedPoseFK, q: torch.Tensor) -> Any:
        if fk is not self.fk or not self._active:
            raise RuntimeError(
                "Use this operator's FKWorkspace inside its rollout context"
            )
        self._check_stream()
        if tuple(q.shape[:-1]) != self.batch_shape:
            raise ValueError("Input batch shape differs from workspace capacity")
        if self._step >= self._horizon:
            raise RuntimeError("No remaining FK slots in this rollout")
        if not self.differentiable and torch.is_grad_enabled() and q.requires_grad:
            raise RuntimeError(
                "A no-grad workspace cannot retain a differentiable rollout"
            )
        slot = self._slots[self._step % len(self._slots)] if self._slots else None
        self._step += 1
        return slot

    def _check_backward(self, generation: int) -> None:
        if not self._active or generation != self._generation:
            raise RuntimeError("The FK graph outlived its workspace rollout")
        self._check_stream()

    def _check_stream(self) -> None:
        if (
            self._stream is not None
            and torch.cuda.current_stream(self.fk.device) != self._stream
        ):
            raise RuntimeError("A workspace rollout must use one Torch CUDA stream")

    def _track_torch(self, result: torch.Tensor) -> None:
        if not result.requires_grad:
            return
        self._pending += 1
        generation = self._generation
        consumed = False

        def complete(gradient: torch.Tensor) -> torch.Tensor:
            nonlocal consumed
            self._check_backward(generation)
            if consumed:
                raise RuntimeError(
                    "Workspace transitions support one backward per rollout"
                )
            consumed = True
            self._pending -= 1
            return gradient

        result.register_hook(complete)
