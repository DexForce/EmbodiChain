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

"""Pluggable differentiable contact force laws (Warp-tape & PyTorch)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
import warp as wp

from .collision import _transform_point
from .interfaces import DiffContactBatch

__all__ = [
    "ModularKelvinVoigtContactForce",
    "NativeNewtonContactForce",
    "SmoothSoftplusContactForce",
    "build_contact_force",
]


@wp.func
def _resolve_contact_world(
    body_a: int,
    body_b: int,
    body_world: wp.array(dtype=int),
    num_worlds: int,
) -> int:
    w = -1
    if body_a >= 0:
        w = body_world[body_a]
    if w < 0 and body_b >= 0:
        w = body_world[body_b]
    if w < 0:
        w = 0
    if w >= num_worlds:
        w = num_worlds - 1
    return w


@wp.kernel
def _modular_kelvin_voigt_contact_kernel(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    body_world: wp.array(dtype=int),
    shape_body: wp.array(dtype=int),
    contact_count: wp.array(dtype=int),
    contact_shape0: wp.array(dtype=int),
    contact_shape1: wp.array(dtype=int),
    contact_distance: wp.array(dtype=float),
    contact_point0_world: wp.array(dtype=wp.vec3),
    contact_point1_world: wp.array(dtype=wp.vec3),
    contact_normal: wp.array(dtype=wp.vec3),
    contact_margin0: wp.array(dtype=float),
    contact_margin1: wp.array(dtype=float),
    ke_per_world: wp.array(dtype=float),
    kd_per_world: wp.array(dtype=float),
    mu_per_world: wp.array(dtype=float),
    friction_eps: float,
    num_worlds: int,
    body_f: wp.array(dtype=wp.spatial_vector),
    normal_force_per_world: wp.array(dtype=float),
):
    """Differentiable Kelvin-Voigt normal + smooth tanh Coulomb friction kernel."""
    tid = wp.tid()
    if tid >= contact_count[0]:
        return

    d = contact_distance[tid]
    if d >= 0.0:
        return

    shape_a = contact_shape0[tid]
    shape_b = contact_shape1[tid]
    body_a = shape_body[shape_a] if shape_a >= 0 else -1
    body_b = shape_body[shape_b] if shape_b >= 0 else -1
    if body_a < 0 and body_b < 0:
        return

    w_idx = _resolve_contact_world(body_a, body_b, body_world, num_worlds)
    ke = ke_per_world[w_idx]
    kd = kd_per_world[w_idx]
    mu = mu_per_world[w_idx]

    n = contact_normal[tid]  # points from shape A -> shape B
    p_a = contact_point0_world[tid] + contact_margin0[tid] * n
    p_b = contact_point1_world[tid] - contact_margin1[tid] * n

    r_a = wp.vec3(0.0, 0.0, 0.0)
    v_a = wp.vec3(0.0, 0.0, 0.0)
    if body_a >= 0:
        X_a = body_q[body_a]
        r_a = p_a - wp.transform_point(X_a, body_com[body_a])
        qd_a = body_qd[body_a]
        v_a = wp.spatial_top(qd_a) + wp.cross(wp.spatial_bottom(qd_a), r_a)

    r_b = wp.vec3(0.0, 0.0, 0.0)
    v_b = wp.vec3(0.0, 0.0, 0.0)
    if body_b >= 0:
        X_b = body_q[body_b]
        r_b = p_b - wp.transform_point(X_b, body_com[body_b])
        qd_b = body_qd[body_b]
        v_b = wp.spatial_top(qd_b) + wp.cross(wp.spatial_bottom(qd_b), r_b)

    v_rel = v_b - v_a
    vn = wp.dot(n, v_rel)
    vt = v_rel - n * vn

    fn = ke * (-d) + kd * wp.max(-vn, 0.0)
    wp.atomic_add(normal_force_per_world, w_idx, fn)

    speed_sq = wp.dot(vt, vt)
    speed = wp.sqrt(speed_sq + 1.0e-12)
    t_dir = vt / speed
    ft_mag = mu * fn * wp.tanh(speed / wp.max(friction_eps, 1.0e-5))

    f_on_b = n * fn - t_dir * ft_mag
    if body_b >= 0:
        wp.atomic_add(body_f, body_b, wp.spatial_vector(f_on_b, wp.cross(r_b, f_on_b)))
    if body_a >= 0:
        f_on_a = -f_on_b
        wp.atomic_add(body_f, body_a, wp.spatial_vector(f_on_a, wp.cross(r_a, f_on_a)))


@wp.kernel
def _modular_softplus_contact_kernel(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    body_world: wp.array(dtype=int),
    shape_body: wp.array(dtype=int),
    contact_count: wp.array(dtype=int),
    contact_shape0: wp.array(dtype=int),
    contact_shape1: wp.array(dtype=int),
    contact_distance: wp.array(dtype=float),
    contact_point0_world: wp.array(dtype=wp.vec3),
    contact_point1_world: wp.array(dtype=wp.vec3),
    contact_normal: wp.array(dtype=wp.vec3),
    contact_margin0: wp.array(dtype=float),
    contact_margin1: wp.array(dtype=float),
    ke_per_world: wp.array(dtype=float),
    kd_per_world: wp.array(dtype=float),
    mu_per_world: wp.array(dtype=float),
    beta_per_world: wp.array(dtype=float),
    friction_eps: float,
    num_worlds: int,
    body_f: wp.array(dtype=wp.spatial_vector),
    normal_force_per_world: wp.array(dtype=float),
):
    """C-infinity Softplus normal barrier + sigmoid damping + smooth friction."""
    tid = wp.tid()
    if tid >= contact_count[0]:
        return

    shape_a = contact_shape0[tid]
    shape_b = contact_shape1[tid]
    body_a = shape_body[shape_a] if shape_a >= 0 else -1
    body_b = shape_body[shape_b] if shape_b >= 0 else -1
    if body_a < 0 and body_b < 0:
        return

    w_idx = _resolve_contact_world(body_a, body_b, body_world, num_worlds)
    ke = ke_per_world[w_idx]
    kd = kd_per_world[w_idx]
    mu = mu_per_world[w_idx]
    beta = wp.max(beta_per_world[w_idx], 1.0)

    d = contact_distance[tid]
    x = -beta * d
    if x < -35.0:
        return

    pen_soft = float(0.0)
    gate = float(0.0)
    if x > 20.0:
        pen_soft = -d
        gate = 1.0
    elif x > 0.0:
        ex = wp.exp(-x)
        pen_soft = (x + wp.log(1.0 + ex)) / beta
        gate = 1.0 / (1.0 + ex)
    else:
        ex = wp.exp(x)
        pen_soft = wp.log(1.0 + ex) / beta
        gate = ex / (1.0 + ex)

    n = contact_normal[tid]
    p_a = contact_point0_world[tid] + contact_margin0[tid] * n
    p_b = contact_point1_world[tid] - contact_margin1[tid] * n

    r_a = wp.vec3(0.0, 0.0, 0.0)
    v_a = wp.vec3(0.0, 0.0, 0.0)
    if body_a >= 0:
        X_a = body_q[body_a]
        r_a = p_a - wp.transform_point(X_a, body_com[body_a])
        qd_a = body_qd[body_a]
        v_a = wp.spatial_top(qd_a) + wp.cross(wp.spatial_bottom(qd_a), r_a)

    r_b = wp.vec3(0.0, 0.0, 0.0)
    v_b = wp.vec3(0.0, 0.0, 0.0)
    if body_b >= 0:
        X_b = body_q[body_b]
        r_b = p_b - wp.transform_point(X_b, body_com[body_b])
        qd_b = body_qd[body_b]
        v_b = wp.spatial_top(qd_b) + wp.cross(wp.spatial_bottom(qd_b), r_b)

    v_rel = v_b - v_a
    vn = wp.dot(n, v_rel)
    vt = v_rel - n * vn

    fn = ke * pen_soft + kd * gate * wp.max(-vn, 0.0)
    wp.atomic_add(normal_force_per_world, w_idx, fn)

    speed_sq = wp.dot(vt, vt)
    speed = wp.sqrt(speed_sq + 1.0e-12)
    t_dir = vt / speed
    ft_mag = mu * fn * wp.tanh(speed / wp.max(friction_eps, 1.0e-5))

    f_on_b = n * fn - t_dir * ft_mag
    if body_b >= 0:
        wp.atomic_add(body_f, body_b, wp.spatial_vector(f_on_b, wp.cross(r_b, f_on_b)))
    if body_a >= 0:
        f_on_a = -f_on_b
        wp.atomic_add(body_f, body_a, wp.spatial_vector(f_on_a, wp.cross(r_a, f_on_a)))


class NativeNewtonContactForce:
    """Delegates contact force computation to the integrator built-in Newton kernel."""

    uses_native_solver_contacts: bool = True

    def prepare(self, model: Any, device: Any, *, num_worlds: int) -> None:
        del model, device, num_worlds

    def compute_forces_warp(
        self,
        model: Any,
        state_in: Any,
        contacts: DiffContactBatch,
        param_wps: Mapping[str, Any],
        body_f_out: Any,
        normal_force_out: Any,
        *,
        dt: float,
    ) -> None:
        del model, state_in, contacts, param_wps, body_f_out, normal_force_out, dt

    def compute_forces_torch(
        self,
        body_q: torch.Tensor,
        body_qd: torch.Tensor,
        contacts: DiffContactBatch,
        params: Mapping[str, torch.Tensor],
        *,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError(
            "NativeNewtonContactForce uses native Newton Warp contacts."
        )


class ModularKelvinVoigtContactForce:
    """Differentiable Kelvin-Voigt spring-damper + smooth Coulomb friction.

    Supports both Warp-native (consuming :class:`NewtonTangentPlaneCollision`)
    and PyTorch-native (consuming :class:`SmoothAnalyticCollision`) batches.
    """

    uses_native_solver_contacts: bool = False

    def __init__(self, *, friction_eps: float = 0.05) -> None:
        self._friction_eps = float(friction_eps)
        self._num_worlds = 1

    def prepare(self, model: Any, device: Any, *, num_worlds: int) -> None:
        del model, device
        self._num_worlds = int(num_worlds)

    def compute_forces_warp(
        self,
        model: Any,
        state_in: Any,
        contacts: DiffContactBatch,
        param_wps: Mapping[str, Any],
        body_f_out: Any,
        normal_force_out: Any,
        *,
        dt: float,
    ) -> None:
        del dt
        nc = contacts.newton_contacts
        if nc is None or contacts.distance_wp is None or int(nc.rigid_contact_max) == 0:
            return
        wp.launch(
            kernel=_modular_kelvin_voigt_contact_kernel,
            dim=int(nc.rigid_contact_max),
            inputs=[
                state_in.body_q,
                state_in.body_qd,
                model.body_com,
                model.body_world,
                model.shape_body,
                nc.rigid_contact_count,
                nc.rigid_contact_shape0,
                nc.rigid_contact_shape1,
                contacts.distance_wp,
                contacts.point0_world_wp,
                contacts.point1_world_wp,
                nc.rigid_contact_normal,
                nc.rigid_contact_margin0,
                nc.rigid_contact_margin1,
                param_wps["contact_ke"],
                param_wps["contact_kd"],
                param_wps["contact_mu"],
                self._friction_eps,
                self._num_worlds,
            ],
            outputs=[body_f_out, normal_force_out],
            device=model.device,
        )

    def compute_forces_torch(
        self,
        body_q: torch.Tensor,
        body_qd: torch.Tensor,
        contacts: DiffContactBatch,
        params: Mapping[str, torch.Tensor],
        *,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _torch_contact_forces(
            body_q,
            body_qd,
            contacts,
            params,
            smooth=False,
            friction_eps=self._friction_eps,
            dt=dt,
        )


class SmoothSoftplusContactForce:
    """Smooth Softplus normal barrier + sigmoid damping + smooth Coulomb friction.

    Eliminates zero-gradient dead zones near contact onset and provides
    ``C^infinity`` gradients across contact activation/deactivation. Works with
    both ``NewtonTangentPlaneCollision`` (Warp) and ``SmoothAnalyticCollision`` (PyTorch).
    """

    uses_native_solver_contacts: bool = False

    def __init__(self, *, friction_eps: float = 0.05) -> None:
        self._friction_eps = float(friction_eps)
        self._num_worlds = 1

    def prepare(self, model: Any, device: Any, *, num_worlds: int) -> None:
        del model, device
        self._num_worlds = int(num_worlds)

    def compute_forces_warp(
        self,
        model: Any,
        state_in: Any,
        contacts: DiffContactBatch,
        param_wps: Mapping[str, Any],
        body_f_out: Any,
        normal_force_out: Any,
        *,
        dt: float,
    ) -> None:
        del dt
        nc = contacts.newton_contacts
        if nc is None or contacts.distance_wp is None or int(nc.rigid_contact_max) == 0:
            return
        wp.launch(
            kernel=_modular_softplus_contact_kernel,
            dim=int(nc.rigid_contact_max),
            inputs=[
                state_in.body_q,
                state_in.body_qd,
                model.body_com,
                model.body_world,
                model.shape_body,
                nc.rigid_contact_count,
                nc.rigid_contact_shape0,
                nc.rigid_contact_shape1,
                contacts.distance_wp,
                contacts.point0_world_wp,
                contacts.point1_world_wp,
                nc.rigid_contact_normal,
                nc.rigid_contact_margin0,
                nc.rigid_contact_margin1,
                param_wps["contact_ke"],
                param_wps["contact_kd"],
                param_wps["contact_mu"],
                param_wps["contact_beta"],
                self._friction_eps,
                self._num_worlds,
            ],
            outputs=[body_f_out, normal_force_out],
            device=model.device,
        )

    def compute_forces_torch(
        self,
        body_q: torch.Tensor,
        body_qd: torch.Tensor,
        contacts: DiffContactBatch,
        params: Mapping[str, torch.Tensor],
        *,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _torch_contact_forces(
            body_q,
            body_qd,
            contacts,
            params,
            smooth=True,
            friction_eps=self._friction_eps,
            dt=dt,
        )


def _torch_contact_forces(
    body_q: torch.Tensor,
    body_qd: torch.Tensor,
    contacts: DiffContactBatch,
    params: Mapping[str, torch.Tensor],
    *,
    smooth: bool,
    friction_eps: float,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    del dt
    tc = contacts.torch_contacts
    if not tc:
        n_bodies = body_q.shape[0]
        n_worlds = int(params["contact_ke"].shape[0])
        return (
            torch.zeros((n_bodies, 6), dtype=body_q.dtype, device=body_q.device),
            torch.zeros((n_worlds, 1), dtype=body_q.dtype, device=body_q.device),
        )

    body_a: torch.Tensor = tc["body_a"]
    body_b: torch.Tensor = tc["body_b"]
    world: torch.Tensor = tc["world"].clamp(0, int(tc["num_worlds"]) - 1)
    d: torch.Tensor = tc["distance"]
    n: torch.Tensor = tc["normal"]
    p_a: torch.Tensor = tc["point_a"]
    p_b: torch.Tensor = tc["point_b"]
    body_com: torch.Tensor = tc["body_com"]
    body_count = int(tc["body_count"])
    num_worlds = int(tc["num_worlds"])

    ke = params["contact_ke"][world]
    kd = params["contact_kd"][world]
    mu = params["contact_mu"][world]

    has_a = body_a >= 0
    has_b = body_b >= 0
    safe_a = body_a.clamp_min(0)
    safe_b = body_b.clamp_min(0)

    com_a = _transform_point(body_q[safe_a], body_com[safe_a])
    r_a = torch.where(has_a.unsqueeze(-1), p_a - com_a, torch.zeros_like(p_a))
    v_a_raw = body_qd[safe_a, :3] + torch.cross(body_qd[safe_a, 3:6], r_a, dim=-1)
    v_a = torch.where(has_a.unsqueeze(-1), v_a_raw, torch.zeros_like(v_a_raw))

    com_b = _transform_point(body_q[safe_b], body_com[safe_b])
    r_b = torch.where(has_b.unsqueeze(-1), p_b - com_b, torch.zeros_like(p_b))
    v_b_raw = body_qd[safe_b, :3] + torch.cross(body_qd[safe_b, 3:6], r_b, dim=-1)
    v_b = torch.where(has_b.unsqueeze(-1), v_b_raw, torch.zeros_like(v_b_raw))

    v_rel = v_b - v_a
    vn = (n * v_rel).sum(dim=-1)
    vt = v_rel - vn.unsqueeze(-1) * n

    if smooth:
        beta = params["contact_beta"][world].clamp_min(1.0)
        x = (-beta * d).clamp(-35.0, 50.0)
        pen_soft = F.softplus(x) / beta
        gate = torch.sigmoid(x)
        fn = ke * pen_soft + kd * gate * F.relu(-vn)
    else:
        active = (d < 0.0).to(d.dtype)
        fn = active * (ke * F.relu(-d) + kd * F.relu(-vn))

    speed = torch.sqrt((vt * vt).sum(dim=-1) + 1.0e-12)
    t_dir = vt / speed.unsqueeze(-1)
    ft_mag = mu * fn * torch.tanh(speed / max(friction_eps, 1.0e-5))
    f_on_b = fn.unsqueeze(-1) * n - ft_mag.unsqueeze(-1) * t_dir

    wrench_b = torch.cat((f_on_b, torch.cross(r_b, f_on_b, dim=-1)), dim=-1)
    wrench_a = torch.cat((-f_on_b, torch.cross(r_a, -f_on_b, dim=-1)), dim=-1)

    body_f = torch.zeros((body_count, 6), dtype=body_q.dtype, device=body_q.device)
    if bool(has_b.any()):
        body_f = body_f.index_add(0, body_b[has_b], wrench_b[has_b])
    if bool(has_a.any()):
        body_f = body_f.index_add(0, body_a[has_a], wrench_a[has_a])

    normal_force = torch.zeros((num_worlds,), dtype=body_q.dtype, device=body_q.device)
    normal_force = normal_force.index_add(0, world, fn)
    return body_f, normal_force.unsqueeze(-1)


def build_contact_force(spec: Any, options: dict[str, Any]) -> Any:
    """Resolve a contact force module name or instance."""
    if not isinstance(spec, str):
        return spec
    name = spec.strip().lower()
    if name in ("native", "newton", "native_newton"):
        return NativeNewtonContactForce()
    if name in ("kelvin_voigt", "kv", "penalty", "modular_kv"):
        return ModularKelvinVoigtContactForce(
            friction_eps=float(options.get("friction_eps", 0.05)),
        )
    if name in ("softplus", "smooth", "smooth_softplus"):
        return SmoothSoftplusContactForce(
            friction_eps=float(options.get("friction_eps", 0.05)),
        )
    raise ValueError(
        f"Unknown composable contact_force {spec!r}; expected 'native', "
        "'kelvin_voigt', 'softplus', or a DiffContactForceModule instance."
    )
