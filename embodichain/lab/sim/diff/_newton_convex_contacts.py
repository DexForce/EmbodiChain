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

"""First-order Newton convex contact replay with the original gap adjoint."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch.autograd.function import once_differentiable
import warp as wp

from ._newton_fk import _stream_scope
from ._newton_contacts import _constant

if TYPE_CHECKING:
    import newton

__all__: list[str] = []

_SNAPSHOT_FIELDS = (
    "count",
    "shape0",
    "shape1",
    "point0",
    "point1",
    "normal",
    "margin0",
    "margin1",
)


class _ConvexContacts(NamedTuple):
    point_a: torch.Tensor
    point_b: torch.Tensor
    normal: torch.Tensor
    distance: torch.Tensor
    method: torch.Tensor


def _snapshot(contacts: newton.Contacts) -> SimpleNamespace:
    packet = SimpleNamespace(
        device=contacts.device, rigid_contact_max=contacts.rigid_contact_max
    )
    for suffix in _SNAPSHOT_FIELDS:
        name = "rigid_contact_" + suffix
        setattr(packet, name, wp.clone(getattr(contacts, name), requires_grad=False))
    return packet


class _EvaluateConvexContacts(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, body_q: torch.Tensor, model: newton.Model, contacts: newton.Contacts
    ) -> tuple[torch.Tensor, ...]:
        from newton import eval_rigid_contact_kinematics

        from ._newton_convex_features import (
            _Feature,
            _capture_features,
            _replay_features,
        )

        rows = contacts.rigid_contact_max
        needs_grad = ctx.needs_input_grad[0]
        with _stream_scope(body_q.device):
            snapshot = _snapshot(contacts)
            pose = wp.from_torch(
                body_q.detach().contiguous().clone(),
                dtype=wp.transform,
                requires_grad=needs_grad,
            )
            feature = _Feature()
            feature.vertices_a = wp.empty((rows, 3), dtype=wp.vec3, device=model.device)
            feature.vertices_b = wp.empty((rows, 3), dtype=wp.vec3, device=model.device)
            feature.rank = wp.zeros(rows, dtype=int, device=model.device)
            feature.method = wp.zeros_like(feature.rank)
            shape_a, shape_b = (
                snapshot.rigid_contact_shape0,
                snapshot.rigid_contact_shape1,
            )
            wp.launch(
                _capture_features,
                dim=rows,
                inputs=[
                    pose,
                    snapshot.rigid_contact_count,
                    shape_a,
                    shape_b,
                    snapshot.rigid_contact_point0,
                    snapshot.rigid_contact_point1,
                    snapshot.rigid_contact_normal,
                    model.shape_type,
                    model.shape_body,
                    model.shape_transform,
                    model.shape_scale,
                    model.shape_source_ptr,
                ],
                outputs=[feature],
                device=model.device,
                record_tape=False,
            )

            reference_a = wp.zeros(
                rows, dtype=wp.vec3, device=model.device, requires_grad=needs_grad
            )
            reference_b = wp.zeros_like(reference_a)
            gap = wp.zeros(
                rows, dtype=float, device=model.device, requires_grad=needs_grad
            )
            replay = tuple(wp.zeros_like(reference_a) for _ in range(3))
            state = SimpleNamespace(body_q=pose)
            tape = wp.Tape()
            with tape:
                eval_rigid_contact_kinematics(
                    model,
                    state,
                    snapshot,
                    out_distance=gap,
                    out_point0_world=reference_a,
                    out_point1_world=reference_b,
                )
                wp.launch(
                    _replay_features,
                    dim=rows,
                    inputs=[
                        pose,
                        shape_a,
                        shape_b,
                        model.shape_body,
                        _constant(model.shape_transform),
                        feature,
                    ],
                    outputs=list(replay),
                    device=model.device,
                    record_tape=needs_grad,
                )

            method = wp.to_torch(feature.method).clone()
            ctx.mark_non_differentiable(method)
            ctx.set_materialize_grads(False)
            ctx.device, ctx.pose, ctx.tape = body_q.device, pose, tape
            ctx.original, ctx.replay, ctx.gap = (reference_a, reference_b), replay, gap
            ctx.save_for_backward(method)
            return (
                wp.to_torch(reference_a).clone(),
                wp.to_torch(reference_b).clone(),
                wp.to_torch(snapshot.rigid_contact_normal).clone(),
                wp.to_torch(gap).clone(),
                method,
            )

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any,
        gradient_a: torch.Tensor | None,
        gradient_b: torch.Tensor | None,
        gradient_n: torch.Tensor | None,
        gradient_gap: torch.Tensor | None,
        _gradient_method: None,
    ) -> tuple[torch.Tensor, None, None]:
        (method,) = ctx.saved_tensors
        with _stream_scope(ctx.device):
            active = method[:, None] != 0
            seeds = {}
            for i, gradient in enumerate((gradient_a, gradient_b, gradient_n)):
                if gradient is not None:
                    seeds[ctx.replay[i]] = wp.from_torch(
                        torch.where(active, gradient, 0.0).contiguous(), dtype=wp.vec3
                    )
                    if i < 2:
                        seeds[ctx.original[i]] = wp.from_torch(
                            torch.where(active, 0.0, gradient).contiguous(),
                            dtype=wp.vec3,
                        )
            if gradient_gap is not None:
                seeds[ctx.gap] = wp.from_torch(
                    gradient_gap.contiguous(), dtype=wp.float32
                )
            ctx.tape.zero()
            ctx.tape.backward(grads=seeds)
            return wp.to_torch(ctx.pose.grad).clone(), None, None


def _newton_convex_contacts(
    model: newton.Model, body_q: torch.Tensor, contacts: newton.Contacts
) -> _ConvexContacts:
    """Attach first-order gradients to a populated Newton contact buffer.

    Args:
        model: Finalized Newton model with stable shape data.
        body_q: Float32 body poses (position and xyzw quaternion) at the query pose.
        contacts: Newton contacts from that pose. This call owns its snapshot.

    Returns:
        World anchors, normals, native signed gaps and the feature method per
        contact slot. Method 1 uses GJK, 2 uses an MPR portal, and 0 uses the
        native tangent-plane gradient. Feature derivatives cover selected
        convex-hull pairs whose replay matches the original contact row.
    """
    if body_q.shape != (model.body_count, 7) or body_q.dtype != torch.float32:
        raise ValueError("Expected float32 Newton body poses with shape (B, 7).")
    if body_q.device != torch.device(wp.device_to_torch(model.device)) or (
        contacts.device != model.device
    ):
        raise ValueError("Newton convex contacts, model and poses must share a device.")
    if not torch.is_grad_enabled():
        body_q = body_q.detach()
    return _ConvexContacts(*_EvaluateConvexContacts.apply(body_q, model, contacts))
