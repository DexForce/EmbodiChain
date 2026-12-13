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

"""First-order Newton convex contact replay with optional manifold gradients."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch.autograd.function import once_differentiable
import warp as wp

from ._contact_vjp import _array, _backend, _seed
from ._newton_contacts import _constant
from ._newton_fk import _stream_scope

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
        ctx: Any,
        body_q: torch.Tensor,
        model: newton.Model,
        contacts: newton.Contacts,
        include_manifold: bool,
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
            ctx.native = _backend(body_q.device, "convex_feature_vjp")
            replay = (
                ()
                if ctx.native is not None
                else tuple(wp.zeros_like(reference_a) for _ in range(3))
            )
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
                if ctx.native is None:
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
                else:
                    ctx.features = (
                        _array(pose),
                        _array(model.shape_body),
                        _array(model.shape_transform),
                        torch.stack((_array(shape_a), _array(shape_b)), dim=-1),
                        _array(feature.method),
                        _array(feature.rank),
                        _array(feature.vertices_a),
                        _array(feature.vertices_b),
                        _array(snapshot.rigid_contact_normal),
                    )

            method = wp.to_torch(feature.method).clone()
            ctx.manifold = None
            if include_manifold:
                if (
                    ctx.native is None
                    or _backend(body_q.device, "manifold_vjp") is None
                ):
                    raise RuntimeError(
                        "Manifold gradients require the DexSim CUDA convex_feature_vjp "
                        "and manifold_vjp bindings. Disable manifold replay for Warp."
                    )
                from ._newton_manifold import _capture_manifold, _multipoint_rows

                kind = wp.zeros_like(feature.method)
                owner = wp.zeros_like(feature.method)
                geometry = wp.zeros((rows, 15), dtype=wp.vec3, device=model.device)
                multiple = _multipoint_rows(
                    ctx.features[3], _array(snapshot.rigid_contact_count)
                )
                wp.launch(
                    _capture_manifold,
                    dim=rows,
                    inputs=[
                        pose,
                        snapshot.rigid_contact_count,
                        shape_a,
                        shape_b,
                        reference_a,
                        reference_b,
                        snapshot.rigid_contact_normal,
                        model.shape_type,
                        model.shape_body,
                        model.shape_transform,
                        model.shape_scale,
                        model.shape_source_ptr,
                        wp.from_torch(multiple),
                    ],
                    outputs=[feature.method, kind, owner, geometry],
                    device=model.device,
                    record_tape=False,
                )
                ctx.manifold = (_array(kind), _array(owner), _array(geometry))
                method = torch.maximum(method, ctx.manifold[0])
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
    ) -> tuple[torch.Tensor, None, None, None]:
        (method,) = ctx.saved_tensors
        with _stream_scope(ctx.device):
            active = method[:, None] != 0
            seeds = {}
            for i, gradient in enumerate((gradient_a, gradient_b, gradient_n)):
                if gradient is not None:
                    if ctx.native is None:
                        seeds[ctx.replay[i]] = wp.from_torch(
                            torch.where(active, gradient, 0.0).contiguous(),
                            dtype=wp.vec3,
                        )
                    if i < 2:
                        seeds[ctx.original[i]] = wp.from_torch(
                            torch.where(active, 0.0, gradient).contiguous(),
                            dtype=wp.vec3,
                        )
            if gradient_gap is not None:
                if ctx.manifold is not None:
                    gap_seed = torch.where(method < 3, gradient_gap, 0.0)
                else:
                    gap_seed = gradient_gap
                seeds[ctx.gap] = wp.from_torch(gap_seed.contiguous(), dtype=wp.float32)
            ctx.tape.zero()
            if seeds:
                ctx.tape.backward(grads=seeds)
            grad = wp.to_torch(ctx.pose.grad).clone()
            if ctx.native is not None:
                with torch.cuda.device(ctx.device):
                    fields = (_seed(gradient_a), _seed(gradient_b), _seed(gradient_n))
                    if any(g is not None for g in fields):
                        grad += ctx.native.convex_feature_vjp(*ctx.features, *fields)
                    if ctx.manifold is not None:
                        grad += ctx.native.manifold_vjp(
                            *ctx.features[:4],
                            *ctx.manifold,
                            *fields,
                            _seed(gradient_gap),
                        )
            return grad, None, None, None


def _newton_convex_contacts(
    model: newton.Model,
    body_q: torch.Tensor,
    contacts: newton.Contacts,
    *,
    include_manifold: bool | None = None,
) -> _ConvexContacts:
    """Attach first-order gradients to a populated Newton contact buffer.

    Args:
        model: Finalized Newton model with stable shape data.
        body_q: Float32 body poses (position and xyzw quaternion) at the query pose.
        contacts: Newton contacts from that pose. This call owns its snapshot.
        include_manifold: Enable CUDA replay for validated multi-point features.
            Overrides ``EMBODICHAIN_CONTACT_MANIFOLD`` (0 or 1, default 0).
            Explicit opt-in requires native CUDA support.

    Returns:
        World anchors, normals, signed gaps and the method per contact slot.
        Methods 1 and 2 use GJK and MPR respectively. CUDA methods 3 and 4
        project a vertex on A or B onto the opposing face, and 5 follows
        the intersection of two clipped edges. Method 0 uses Newton's
        tangent-plane gradient when a feature could not be validated.
    """
    if include_manifold is None:
        flag = os.environ.get("EMBODICHAIN_CONTACT_MANIFOLD", "0")
        if flag not in ("0", "1"):
            raise ValueError("EMBODICHAIN_CONTACT_MANIFOLD must be 0 or 1")
        include_manifold = flag == "1"
    elif not isinstance(include_manifold, bool):
        raise TypeError("include_manifold must be a bool or None")
    if body_q.shape != (model.body_count, 7) or body_q.dtype != torch.float32:
        raise ValueError("Expected float32 Newton body poses with shape (B, 7).")
    if body_q.device != torch.device(wp.device_to_torch(model.device)) or (
        contacts.device != model.device
    ):
        raise ValueError("Newton convex contacts, model and poses must share a device.")
    if not torch.is_grad_enabled():
        body_q = body_q.detach()
    return _ConvexContacts(
        *_EvaluateConvexContacts.apply(body_q, model, contacts, include_manifold)
    )
