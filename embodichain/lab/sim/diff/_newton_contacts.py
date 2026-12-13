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

"""First-order Newton primitive contact geometry for selected rigid pairs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import warp as wp
from torch.autograd.function import once_differentiable

from newton import GeoType
from newton.geometry import collide_sphere_box, collide_sphere_sphere

from ._contact_vjp import _array, _backend, _seed
from ._newton_fk import _stream_scope

if TYPE_CHECKING:
    import newton

__all__: list[str] = []

_SPHERE = wp.constant(int(GeoType.SPHERE))
_BOX = wp.constant(int(GeoType.BOX))
_HULL = wp.constant(int(GeoType.CONVEX_MESH))


class _ContactGeometry(NamedTuple):
    points: torch.Tensor
    offsets: torch.Tensor
    normal: torch.Tensor
    distance: torch.Tensor
    supported: torch.Tensor


@wp.func
def _body_pose(body_q: wp.array[wp.transform], body: int) -> wp.transform:
    if body >= 0:
        return body_q[body]
    return wp.transform_identity()


@wp.func
def _sphere_box(
    sphere: wp.transform, radius: float, box: wp.transform, half_size: wp.vec3
) -> tuple[float, wp.vec3, wp.vec3]:
    return collide_sphere_box(
        wp.transform_get_translation(sphere),
        radius,
        wp.transform_get_translation(box),
        wp.quat_to_matrix(wp.transform_get_rotation(box)),
        half_size,
    )


@wp.func
def _sphere_hull(
    sphere: wp.transform,
    radius: float,
    hull: wp.transform,
    origin: wp.vec3,
    tangent_a: wp.vec3,
    tangent_b: wp.vec3,
) -> tuple[float, wp.vec3, wp.vec3]:
    center = wp.transform_get_translation(sphere)
    local_center = wp.transform_point(wp.transform_inverse(hull), center)
    delta = local_center - origin
    witness = origin + wp.dot(delta, tangent_a) * tangent_a
    witness = witness + wp.dot(delta, tangent_b) * tangent_b
    toward_hull = witness - local_center
    distance = wp.length(toward_hull)
    normal = wp.transform_vector(hull, toward_hull / distance)
    midpoint = 0.5 * (center + radius * normal + wp.transform_point(hull, witness))
    return distance - radius, midpoint, normal


@wp.kernel
def _eval_pairs(
    body_q: wp.array[wp.transform],
    pairs: wp.array[wp.vec2i],
    shape_type: wp.array[int],
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_scale: wp.array[wp.vec3],
    shape_margin: wp.array[float],
    hull_features: wp.array2d[wp.vec3],
    hull_valid: wp.array[int],
    points: wp.array2d[wp.vec3],
    offsets: wp.array2d[wp.vec3],
    normals: wp.array[wp.vec3],
    distances: wp.array[float],
    supported: wp.array[int],
):
    row = wp.tid()
    a, b = pairs[row][0], pairs[row][1]
    if a < 0 or b < 0 or a >= shape_type.shape[0] or b >= shape_type.shape[0]:
        return
    type_a, type_b = shape_type[a], shape_type[b]
    body_a = _body_pose(body_q, shape_body[a])
    body_b = _body_pose(body_q, shape_body[b])
    pose_a = wp.transform_multiply(body_a, shape_transform[a])
    pose_b = wp.transform_multiply(body_b, shape_transform[b])
    scale_a, scale_b = shape_scale[a], shape_scale[b]
    radius_a = scale_a[0] if type_a == _SPHERE else 0.0
    radius_b = scale_b[0] if type_b == _SPHERE else 0.0
    if type_a == _SPHERE and type_b == _SPHERE:
        distance, midpoint, normal = collide_sphere_sphere(
            wp.transform_get_translation(pose_a),
            radius_a,
            wp.transform_get_translation(pose_b),
            radius_b,
        )
    elif type_a == _SPHERE and type_b == _BOX:
        distance, midpoint, normal = _sphere_box(pose_a, radius_a, pose_b, scale_b)
    elif type_a == _BOX and type_b == _SPHERE:
        distance, midpoint, normal = _sphere_box(pose_b, radius_b, pose_a, scale_a)
        normal = -normal
    elif row < hull_valid.shape[0] and hull_valid[row] != 0:
        if type_a == _SPHERE:
            distance, midpoint, normal = _sphere_hull(
                pose_a,
                radius_a,
                pose_b,
                hull_features[row, 0],
                hull_features[row, 1],
                hull_features[row, 2],
            )
        else:
            distance, midpoint, normal = _sphere_hull(
                pose_b,
                radius_b,
                pose_a,
                hull_features[row, 0],
                hull_features[row, 1],
                hull_features[row, 2],
            )
            normal = -normal
    else:
        return

    # Match Newton's rigid contact packet convention for primitive witnesses.
    normal = wp.normalize(normal)
    point_a = midpoint - (0.5 * distance + radius_a) * normal
    point_b = midpoint + (0.5 * distance + radius_b) * normal
    inverse_a = wp.transform_inverse(body_a)
    inverse_b = wp.transform_inverse(body_b)
    margin_a, margin_b = shape_margin[a], shape_margin[b]
    points[row, 0] = wp.transform_point(inverse_a, point_a)
    points[row, 1] = wp.transform_point(inverse_b, point_b)
    offsets[row, 0] = wp.transform_vector(inverse_a, (radius_a + margin_a) * normal)
    offsets[row, 1] = wp.transform_vector(inverse_b, -(radius_b + margin_b) * normal)
    normals[row] = normal
    distances[row] = distance - margin_a - margin_b
    supported[row] = 1


def _constant(array: wp.array) -> wp.array:
    """Read live model data without accumulating into its shared adjoints."""
    if not array.requires_grad:
        return array
    tensor = wp.to_torch(array, requires_grad=False)
    return wp.from_torch(tensor, dtype=array.dtype, requires_grad=False)


class _EvaluateContacts(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        body_q: torch.Tensor,
        pairs: torch.Tensor,
        model: newton.Model,
        include_convex_hull: bool,
    ) -> tuple[torch.Tensor, ...]:
        ctx.device = body_q.device
        ctx.native = (
            _backend(body_q.device, "newton_witness_vjp")
            if ctx.needs_input_grad[0]
            else None
        )
        requires_grad = ctx.needs_input_grad[0] and ctx.native is None
        count = len(pairs)
        with _stream_scope(body_q.device):
            pose_wp = wp.from_torch(
                body_q.detach().contiguous().clone(),
                dtype=wp.transform,
                requires_grad=requires_grad,
            )
            pair_wp = wp.from_torch(pairs.contiguous().clone(), dtype=wp.vec2i)
            if include_convex_hull:
                from ._newton_hull_features import _select_features

                hull_features, hull_valid = _select_features(model, pose_wp, pair_wp)
            else:
                hull_features = wp.empty((0, 3), dtype=wp.vec3, device=model.device)
                hull_valid = wp.empty(0, dtype=int, device=model.device)
            points = wp.zeros(
                (count, 2),
                dtype=wp.vec3,
                device=model.device,
                requires_grad=requires_grad,
            )
            offsets = wp.zeros_like(points)
            normals = wp.zeros(
                count, dtype=wp.vec3, device=model.device, requires_grad=requires_grad
            )
            distances = wp.zeros(
                count, dtype=float, device=model.device, requires_grad=requires_grad
            )
            supported = wp.zeros(count, dtype=int, device=model.device)
            outputs = (points, offsets, normals, distances)
            tape = wp.Tape()
            with tape:
                if count:
                    wp.launch(
                        _eval_pairs,
                        dim=count,
                        inputs=[
                            pose_wp,
                            pair_wp,
                            model.shape_type,
                            model.shape_body,
                            _constant(model.shape_transform),
                            _constant(model.shape_scale),
                            _constant(model.shape_margin),
                            hull_features,
                            hull_valid,
                        ],
                        outputs=[*outputs, supported],
                        device=model.device,
                        record_tape=requires_grad,
                    )
            mask = wp.to_torch(supported).bool()
            ctx.mark_non_differentiable(mask)
            ctx.set_materialize_grads(False)
            if ctx.native is not None:
                ctx.witness_inputs = (
                    _array(pose_wp),
                    _array(model.shape_body),
                    _array(model.shape_transform),
                    _array(pair_wp),
                    _array(model.shape_type),
                    int(GeoType.SPHERE),
                    int(GeoType.BOX),
                    int(GeoType.CONVEX_MESH),
                    _array(model.shape_scale),
                    _array(model.shape_margin),
                    _array(supported),
                    _array(hull_features) if include_convex_hull else None,
                    *(_array(value) for value in outputs),
                )
            else:
                ctx.tape, ctx.pose_wp, ctx.outputs = tape, pose_wp, outputs
            return *(wp.to_torch(array).clone() for array in outputs), mask

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any,
        points_grad: torch.Tensor | None,
        offsets_grad: torch.Tensor | None,
        normal_grad: torch.Tensor | None,
        distance_grad: torch.Tensor | None,
        _supported_grad: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None, None, None]:
        if ctx.native is not None:
            with torch.cuda.device(ctx.device):
                gradient = ctx.native.newton_witness_vjp(
                    *ctx.witness_inputs,
                    _seed(points_grad),
                    _seed(offsets_grad),
                    _seed(normal_grad),
                    _seed(distance_grad),
                )
            return gradient, None, None, None
        with _stream_scope(ctx.device):
            ctx.tape.zero()
            seeds = {
                output: wp.from_torch(grad.contiguous(), dtype=output.dtype)
                for output, grad in zip(
                    ctx.outputs,
                    (points_grad, offsets_grad, normal_grad, distance_grad),
                    strict=True,
                )
                if grad is not None
            }
            ctx.tape.backward(grads=seeds)
            return wp.to_torch(ctx.pose_wp.grad).clone(), None, None, None


def _newton_primitive_contacts(
    model: newton.Model,
    body_q: torch.Tensor,
    pairs: torch.Tensor,
    *,
    include_convex_hull: bool = False,
) -> _ContactGeometry:
    """Evaluate primitive geometry for selected pairs in their supplied order.

    Args:
        model: Finalized Newton model with stable shape topology and parameters.
        body_q: Float32 body transforms in Newton model order, shaped (B, 7).
        pairs: Int32 shape indices from the collision query, shaped (N, 2).
        include_convex_hull: Enable sphere–hull contact geometry from GJK
            support features while the sphere center is outside the hull.

    Returns:
        Body-local skeleton points and surface offsets, world normals pointing
        from shape A to B, and signed distances including the shape margins.
        The support mask selects sphere–sphere, sphere–box and, when enabled,
        valid sphere–hull rows. Geometry for other rows is zero.

    Pair selection comes from Newton's collision query. Derivatives are local
    to the current contact feature and pose.
    """
    if body_q.shape != (model.body_count, 7) or body_q.dtype != torch.float32:
        raise ValueError("Expected float32 Newton body poses with shape (B, 7).")
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != torch.int32:
        raise ValueError("Expected int32 Newton shape pairs with shape (N, 2).")
    if body_q.device != torch.device(wp.device_to_torch(model.device)) or (
        pairs.device != body_q.device
    ):
        raise ValueError("Newton contact inputs and model must share a device.")
    if not torch.is_grad_enabled():
        body_q = body_q.detach()
    return _ContactGeometry(
        *_EvaluateContacts.apply(body_q, pairs, model, include_convex_hull)
    )
