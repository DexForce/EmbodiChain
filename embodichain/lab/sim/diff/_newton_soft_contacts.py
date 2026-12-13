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

"""First-order Newton contact derivatives for particles against a fixed cylinder."""

from __future__ import annotations

import math
from functools import cache
from inspect import signature
from typing import Any

import newton
import torch
import warp as wp
from torch.autograd.function import once_differentiable

from ._contact_vjp import _array, _backend, _seed
from ._newton_contacts import _constant
from ._newton_fk import _stream_scope

__all__: list[str] = []


@cache
def _soft_contact_kernel() -> tuple[wp.Kernel, bool]:
    from newton._src.geometry.kernels import create_soft_contacts

    # Newton's two kernel layouts differ in broad-phase bounds and
    # heightfield support. These selected queries need neither.
    parameters = signature(create_soft_contacts.func).parameters
    has_bounds = "shape_aabb_lower" in parameters
    expected = 33 if has_bounds else 29
    if len(parameters) != expected:
        raise RuntimeError("Unsupported Newton particle contact kernel signature.")
    return create_soft_contacts, has_bounds


def _launch(
    model: newton.Model,
    particle_q: wp.array,
    pairs: torch.Tensor,
    gap: float,
    contacts: newton.Contacts,
) -> None:
    kernel, has_bounds = _soft_contact_kernel()
    inputs = [
        wp.from_torch(pairs, dtype=wp.vec2i),
        particle_q,
        _constant(model.particle_radius),
        model.particle_flags,
        model.particle_world,
        None,
        _constant(model.shape_transform),
        model.shape_body,
        model.shape_type,
        _constant(model.shape_scale),
        model.shape_source_ptr,
        model._shape_mesh_properties,
        model.shape_world,
    ]
    if has_bounds:
        inputs.extend((None, None, _constant(model.shape_gap)))
    inputs.extend(
        (
            gap,
            _constant(model.shape_margin),
            len(pairs),
            model.shape_flags,
            model.shape_heightfield_index,
            model.heightfield_data,
            model.heightfield_elevations,
        )
    )
    if has_bounds:
        inputs.append(False)
    wp.launch(
        kernel,
        dim=len(pairs),
        inputs=inputs,
        outputs=[
            contacts.soft_contact_count,
            contacts.soft_contact_particle,
            contacts.soft_contact_indices,
            contacts.soft_contact_barycentric,
            contacts.soft_contact_shape,
            contacts.soft_contact_body_pos,
            contacts.soft_contact_body_vel,
            contacts.soft_contact_normal,
            contacts.soft_contact_tids,
        ],
        device=model.device,
    )


class _ReplayCylinderContacts(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        particle_q: torch.Tensor,
        pairs: torch.Tensor,
        points: torch.Tensor,
        normals: torch.Tensor,
        model: newton.Model,
        gap: float,
        cylinder: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(particle_q.detach().clone(), pairs)
        ctx.model, ctx.gap = model, gap
        ctx.native = _backend(particle_q.device, "particle_cylinder_vjp")
        if ctx.native is not None:
            with _stream_scope(particle_q.device):
                ctx.pose = _array(model.shape_transform)[cylinder]
                ctx.scale = _array(model.shape_scale)[cylinder]
                # A nonzero third dimension describes a barrel profile.
                if ctx.scale[2].item() != 0.0:
                    ctx.native = None
        ctx.set_materialize_grads(False)
        return points, normals

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any,
        points_grad: torch.Tensor | None,
        normals_grad: torch.Tensor | None,
    ) -> tuple[torch.Tensor, None, None, None, None, None, None]:
        particle_q, pairs = ctx.saved_tensors
        if ctx.native is not None:
            with torch.cuda.device(particle_q.device):
                grad = ctx.native.particle_cylinder_vjp(
                    particle_q.float().contiguous(),
                    pairs[:, 0].contiguous(),
                    ctx.pose,
                    ctx.scale,
                    _seed(points_grad),
                    _seed(normals_grad),
                )
            return grad.to(particle_q), None, None, None, None, None, None
        with _stream_scope(particle_q.device):
            q = wp.from_torch(
                particle_q.to(dtype=torch.float32, copy=True).contiguous(),
                dtype=wp.vec3,
                requires_grad=True,
            )
            contacts = newton.Contacts(
                0, len(pairs), device=ctx.model.device, requires_grad=True
            )
            tape = wp.Tape()
            with tape:
                _launch(ctx.model, q, pairs, ctx.gap, contacts)
            slots = wp.to_torch(contacts.soft_contact_tids).long()
            if bool((slots < 0).any()):
                raise RuntimeError(
                    "Newton could not replay a selected cylinder contact."
                )
            seeds = {}
            for output, gradient in (
                (contacts.soft_contact_body_pos, points_grad),
                (contacts.soft_contact_normal, normals_grad),
            ):
                if gradient is not None:
                    packed = torch.zeros_like(gradient, dtype=torch.float32)
                    packed.index_copy_(0, slots, gradient.float())
                    seeds[output] = wp.from_torch(packed, dtype=wp.vec3)
            tape.backward(grads=seeds)
            return (
                wp.to_torch(q.grad).to(particle_q, copy=True),
                None,
                None,
                None,
                None,
                None,
                None,
            )


def _newton_particle_cylinder_contact_geometry(
    model: newton.Model,
    particle_q: torch.Tensor,
    particle_ids: torch.Tensor,
    cylinder: int,
    points: torch.Tensor,
    normals: torch.Tensor,
    *,
    gap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attach particle-position VJPs to sampled Newton point and normal values.

    Args:
        model: Finalized Newton model with fixed contact topology and parameters.
        particle_q: Float32 or float64 positions of all particles in model order.
        particle_ids: Particle indices of the selected soft contact rows.
        cylinder: Shape index of the static cylinder used by the selected rows.
        points: Native closest points in world space for those rows.
        normals: Native world normals in the same order.
        gap: Soft detection gap used by the original collision query.

    Returns:
        Original points and normals, with first-order derivatives for the
        recorded particle–cylinder pairs. Contact creation and feature changes
        are handled by the caller's forward query.
    """
    if particle_q.shape != (model.particle_count, 3) or particle_q.dtype not in (
        torch.float32,
        torch.float64,
    ):
        raise ValueError(
            "Expected float32 or float64 Newton particle positions (P, 3)."
        )
    if particle_ids.ndim != 1 or particle_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            "Expected a one-dimensional tensor of Newton particle indices."
        )
    if any(
        value.shape != (len(particle_ids), 3)
        or value.dtype not in (torch.float32, torch.float64)
        for value in (points, normals)
    ):
        raise ValueError(
            "Points and normals must have shape (N, 3) and be float32 or float64."
        )
    if particle_q.device != torch.device(wp.device_to_torch(model.device)) or any(
        value.device != particle_q.device for value in (particle_ids, points, normals)
    ):
        raise ValueError("Newton contact inputs and model must share a device.")
    if not 0 <= cylinder < model.shape_count or not math.isfinite(gap) or gap < 0.0:
        raise ValueError(
            "Expected a valid cylinder index and a finite nonnegative gap."
        )
    with _stream_scope(particle_q.device):
        if (
            int(wp.to_torch(model.shape_type)[cylinder]) != int(newton.GeoType.CYLINDER)
            or int(wp.to_torch(model.shape_body)[cylinder]) >= 0
        ):
            raise ValueError("Particle contact replay requires a static cylinder.")
    if (
        not particle_ids.numel()
        or not torch.is_grad_enabled()
        or not particle_q.requires_grad
    ):
        return points, normals
    if bool(((particle_ids < 0) | (particle_ids >= model.particle_count)).any()):
        raise ValueError("Particle contact indices are outside the Newton model.")
    indices = torch.stack(
        (particle_ids, torch.full_like(particle_ids, cylinder)), dim=-1
    )
    return _ReplayCylinderContacts.apply(
        particle_q, indices.to(dtype=torch.int32), points, normals, model, gap, cylinder
    )
