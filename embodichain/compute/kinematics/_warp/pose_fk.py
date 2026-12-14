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

"""Private pose-only Warp kernels and first-order Torch bridge."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import math
from threading import RLock
from typing import Any, Iterator, TYPE_CHECKING

import torch
from torch.autograd.function import once_differentiable
import warp as wp

if TYPE_CHECKING:
    from ..pose_fk import BatchedPoseFK, FKWorkspace

__all__: list[str] = []

# Warp's device stream and active Tape are shared across Python threads. Hold
# this only while dispatching host operations; CUDA work remains asynchronous
# on each caller's stream and independent workspace.
_DISPATCH_LOCK = RLock()


@wp.kernel
def _tree_pose(
    q: wp.array2d(dtype=float),
    parents: wp.array(dtype=int),
    joints: wp.array(dtype=int),
    kinds: wp.array(dtype=int),
    origins: wp.array(dtype=wp.transform),
    axes: wp.array(dtype=wp.vec3),
    bodies: wp.array2d(dtype=wp.transform),
):
    row = wp.tid()
    bodies[row, 0] = origins[0]
    for link in range(1, parents.shape[0]):
        relative = origins[link]
        if kinds[link] == 1:
            motion = wp.transform(
                wp.vec3(0.0), wp.quat_from_axis_angle(axes[link], q[row, joints[link]])
            )
            relative = wp.transform_multiply(relative, motion)
        elif kinds[link] == 2:
            motion = wp.transform(axes[link] * q[row, joints[link]], wp.quat_identity())
            relative = wp.transform_multiply(relative, motion)
        bodies[row, link] = wp.transform_multiply(bodies[row, parents[link]], relative)


@wp.kernel
def _select_frames(
    bodies: wp.array2d(dtype=wp.transform),
    selected: wp.array(dtype=int),
    offsets: wp.array(dtype=wp.transform),
    output: wp.array2d(dtype=wp.transform),
):
    row, frame = wp.tid()
    output[row, frame] = wp.transform_multiply(
        bodies[row, selected[frame]], offsets[frame]
    )


@contextmanager
def _stream_scope(device: torch.device) -> Iterator[None]:
    with _DISPATCH_LOCK:
        scope = (
            wp.ScopedStream(
                wp.stream_from_torch(torch.cuda.current_stream(device)),
                sync_enter=False,
                sync_exit=False,
            )
            if device.type == "cuda"
            else nullcontext()
        )
        with scope:
            yield


@dataclass
class _Buffers:
    q: Any
    bodies: Any
    output: Any
    tape: Any
    storage: tuple[torch.Tensor, ...] = ()

    def record_stream(self, device: torch.device) -> None:
        if device.type == "cuda":
            stream = torch.cuda.current_stream(device)
            for tensor in self.storage:
                tensor.record_stream(stream)


class WarpPoseFK:
    """Backend-owned constant geometry; no Newton or simulation dependencies."""

    def __init__(self, operator: BatchedPoseFK) -> None:
        with _DISPATCH_LOCK:
            wp.init()
            self.device = operator.device
            self.wp_device = wp.device_from_torch(self.device)
        self.joint_count = len(operator.model.joint_names)
        self.link_count = len(operator.model.link_names)
        self.frame_count = len(operator.frames.link_names)
        with _stream_scope(self.device):
            self.parents = wp.array(
                operator.model.parents, dtype=int, device=self.wp_device
            )
            self.joints = wp.array(
                operator.model.joint_indices, dtype=int, device=self.wp_device
            )
            self.kinds = wp.array(
                operator.model.joint_types, dtype=int, device=self.wp_device
            )
            self.origins = wp.from_torch(operator._origins, dtype=wp.transform)
            self.axes = wp.from_torch(operator._axes, dtype=wp.vec3)
            self.offsets = wp.from_torch(operator._offsets, dtype=wp.transform)
            self.selected = wp.array(
                operator._frame_indices, dtype=int, device=self.wp_device
            )
        self._ready: Any = None
        self._ready_streams: set[int] = set()
        if self.device.type == "cuda":
            stream = torch.cuda.current_stream(self.device)
            self._ready = torch.cuda.Event()
            self._ready.record(stream)
            self._ready_streams.add(stream.cuda_stream)

    def allocate(self, batch_size: int, differentiable: bool = True) -> _Buffers:
        with _stream_scope(self.device):
            q_t = torch.empty(
                (batch_size, self.joint_count), dtype=torch.float32, device=self.device
            )
            bodies_t = torch.empty(
                (batch_size, self.link_count, 7),
                dtype=torch.float32,
                device=self.device,
            )
            output_t = torch.empty(
                (batch_size, self.frame_count, 7),
                dtype=torch.float32,
                device=self.device,
            )
            if differentiable:
                q_g = torch.zeros_like(q_t)
                bodies_g = torch.zeros_like(bodies_t)
                output_g = torch.zeros_like(output_t)
                q_arr = wp.from_torch(
                    q_t,
                    dtype=wp.float32,
                    requires_grad=True,
                    grad=wp.from_torch(q_g, dtype=wp.float32),
                )
                bodies_arr = wp.from_torch(
                    bodies_t,
                    dtype=wp.transform,
                    requires_grad=True,
                    grad=wp.from_torch(bodies_g, dtype=wp.transform),
                )
                output_arr = wp.from_torch(
                    output_t,
                    dtype=wp.transform,
                    requires_grad=True,
                    grad=wp.from_torch(output_g, dtype=wp.transform),
                )
                storage: tuple[torch.Tensor, ...] = (
                    q_t,
                    bodies_t,
                    output_t,
                    q_g,
                    bodies_g,
                    output_g,
                )
            else:
                q_arr = wp.from_torch(q_t, dtype=wp.float32, requires_grad=False)
                bodies_arr = wp.from_torch(
                    bodies_t, dtype=wp.transform, requires_grad=False
                )
                output_arr = wp.from_torch(
                    output_t, dtype=wp.transform, requires_grad=False
                )
                storage = (q_t, bodies_t, output_t)
            return _Buffers(
                q_arr,
                bodies_arr,
                output_arr,
                wp.Tape() if differentiable else None,
                storage,
            )

    def release(self, buffers: _Buffers) -> None:
        """Drop captured launches and clear adjoints on the rollout's stream."""
        if buffers.tape is not None:
            with _stream_scope(self.device):
                buffers.tape.reset()
                buffers.tape.gradients.clear()

    def _run(self, q: torch.Tensor, buffers: _Buffers, record: bool) -> torch.Tensor:
        batch_size = buffers.q.shape[0]
        if self._ready is not None:
            stream = torch.cuda.current_stream(self.device)
            if stream.cuda_stream not in self._ready_streams:
                stream.wait_event(self._ready)
                self._ready_streams.add(stream.cuda_stream)
        with _stream_scope(self.device):
            buffers.record_stream(self.device)
            wp.copy(
                buffers.q,
                wp.from_torch(
                    q.detach().contiguous().reshape(batch_size, self.joint_count)
                ),
            )
            if record:
                buffers.tape.reset()
            with buffers.tape if record else nullcontext():
                wp.launch(
                    _tree_pose,
                    dim=batch_size,
                    inputs=[
                        buffers.q,
                        self.parents,
                        self.joints,
                        self.kinds,
                        self.origins,
                        self.axes,
                    ],
                    outputs=[buffers.bodies],
                    device=self.wp_device,
                )
                wp.launch(
                    _select_frames,
                    dim=(batch_size, self.frame_count),
                    inputs=[buffers.bodies, self.selected, self.offsets],
                    outputs=[buffers.output],
                    device=self.wp_device,
                )
            return wp.to_torch(buffers.output).reshape(
                *q.shape[:-1], self.frame_count, 7
            )

    def evaluate(
        self, q: torch.Tensor, slot: _Buffers | None, workspace: FKWorkspace | None
    ) -> torch.Tensor:
        with _stream_scope(self.device):
            differentiable = torch.is_grad_enabled() and q.requires_grad
            buffers = (
                slot
                if slot is not None
                else self.allocate(math.prod(q.shape[:-1]), differentiable)
            )
            if differentiable:
                return _PoseFK.apply(q, self, buffers, workspace)
            result = self._run(q, buffers, False)
            if workspace is not None:
                return result
            owned = result.clone()
            # Retire temporary views/storage before another Warp host dispatch.
            del result, buffers
            return owned


class _PoseFK(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        backend: WarpPoseFK,
        buffers: _Buffers,
        workspace: FKWorkspace | None,
    ) -> torch.Tensor:
        ctx.save_for_backward(q)
        ctx.backend, ctx.buffers, ctx.workspace = backend, buffers, workspace
        ctx.consumed = False
        ctx.generation = None if workspace is None else workspace._generation
        if workspace is not None:
            workspace._pending += 1
        result = backend._run(q, buffers, True)
        return result.clone() if workspace is None else result

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, gradient: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None]:
        (q,) = ctx.saved_tensors
        if ctx.workspace is not None:
            ctx.workspace._check_backward(ctx.generation)
            if ctx.consumed:
                raise RuntimeError(
                    "Workspace transitions support one backward per rollout"
                )
        backend, buffers = ctx.backend, ctx.buffers
        with _stream_scope(backend.device):
            buffers.record_stream(backend.device)
            buffers.tape.zero()
            upstream = wp.from_torch(
                gradient.contiguous().reshape(
                    buffers.output.shape[0], backend.frame_count, 7
                ),
                dtype=wp.transform,
            )
            buffers.tape.backward(grads={buffers.output: upstream})
            result = (
                wp.to_torch(buffers.q.grad).reshape_as(q).clone()
                if q.numel()
                else torch.zeros_like(q)
            )
        if ctx.workspace is not None:
            ctx.workspace._pending -= 1
            ctx.consumed = True
        return result, None, None, None
