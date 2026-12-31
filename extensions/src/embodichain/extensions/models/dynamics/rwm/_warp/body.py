# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""First-order pullbacks for the structured model's body-frame step."""

from __future__ import annotations

from typing import Any

import torch
import warp as wp

from embodichain.compute.kinematics._warp.tree import (
    _apply,
    _product,
    _nt_product,
    _tn_product,
    _mac,
    _reduce,
)
from embodichain.utils.device_utils import current_warp_stream

__all__: list[str] = []

wp.set_module_options({"enable_backward": False, "fuse_fp": False})
_PROXIMITY = wp.constant(-1.0 / 0.03)


@wp.func
def _three(x: wp.array2d(dtype=float), row: int, col: int) -> wp.vec3:
    return wp.vec3(x[row, col], x[row, col + 1], x[row, col + 2])


@wp.func
def _rotation(x: wp.array2d(dtype=float), row: int) -> wp.mat33:
    return wp.mat33(
        x[row, 3],
        x[row, 4],
        x[row, 5],
        x[row, 6],
        x[row, 7],
        x[row, 8],
        x[row, 9],
        x[row, 10],
        x[row, 11],
    )


@wp.func
def _local(r: wp.mat33, v: wp.vec3) -> wp.vec3:
    # Transposed matrix-vector bmm adds lanes 0 and 2 with a contracted
    # multiply before adding the middle term. Matrix-matrix TN differs.
    y = wp.vec3()
    for i in range(3):
        y[i] = _mac(r[2, i], v[2], r[0, i] * v[0]) + r[1, i] * v[1]
    return y


@wp.func
def _angle(d: wp.vec3):
    # Keep the polynomial, clamped trigonometric branch and operation order
    # of rotation_exp, including the scalar divisors rounded in float32.
    q = _reduce(d[0] * d[0], d[1] * d[1], d[2] * d[2])
    s = wp.max(q, 1.0e-8)
    t = wp.sqrt(s)
    a = wp.sin(t) / t
    b = (1.0 - wp.cos(t)) / s
    if q < 1.0e-8:
        a = (1.0 - q * (1.0 / 6.0)) + (q * q) * (1.0 / 120.0)
        b = (0.5 - q * (1.0 / 24.0)) + (q * q) * (1.0 / 720.0)
    k = wp.mat33(0.0, -d[2], d[1], d[2], 0.0, -d[0], -d[1], d[0], 0.0)
    k2 = _product(k, k)
    return k, k2, q, s, t, a, b


@wp.func
def _sum9(x: wp.mat33) -> float:
    # CUDA sum over the nine matrix entries, in the original shuffle order.
    return (((x[0, 0] + x[2, 2]) + x[1, 1]) + (x[0, 2] + x[2, 0])) + (
        (x[0, 1] + x[1, 2]) + (x[1, 0] + x[2, 1])
    )


@wp.func
def _angle_vjp(
    d: wp.vec3,
    g: wp.mat33,
    k: wp.mat33,
    k2: wp.mat33,
    q: float,
    s: float,
    t: float,
    a: float,
    b: float,
) -> wp.vec3:
    da = _sum9(wp.cw_mul(g, k))
    db = _sum9(wp.cw_mul(g, k2))
    ds = 0.0
    if q < 1.0e-8:
        ds = (db * (1.0 / 720.0)) * (2.0 * q) - db * (1.0 / 24.0)
        ds = ds + (da * (1.0 / 120.0)) * (2.0 * q) - da * (1.0 / 6.0)
    else:
        dt = (db / s) * wp.sin(t) - da * (a / t)
        dt = dt + (da / t) * wp.cos(t)
        ds = (-db) * (b / s) + dt / (2.0 * t)
    dk2 = g * b
    dk = (_nt_product(dk2, wp.transpose(k)) + _tn_product(wp.transpose(k), dk2)) + g * a
    return (
        wp.vec3(dk[2, 1] - dk[1, 2], dk[0, 2] - dk[2, 0], dk[1, 0] - dk[0, 1])
        + (d * 2.0) * ds
    )


@wp.kernel
def _step(
    state: wp.array2d(dtype=float),
    delta: wp.array2d(dtype=float),
    dt: float,
    alpha: float,
    result: wp.array2d(dtype=float),
):
    row, lane = wp.tid()
    n = (state.shape[1] - 18) // 2
    if lane == 0:
        r = _rotation(state, row)
        v = _three(state, row, 12)
        w = _three(state, row, 15)
        dv = _three(delta, row, 6)
        dw = _three(delta, row, 9)
        dp = _three(delta, row, 0) + (_local(r, v) + dv * alpha) * dt
        dr = _three(delta, row, 3) + (_local(r, w) + dw * alpha) * dt
        k, k2, q, s, t, a, b = _angle(dr)
        turn = wp.identity(n=3, dtype=float) + k * a + k2 * b
        out = _product(r, turn)
        pos = _three(state, row, 0) + _apply(r, dp)
        lin = v + _apply(r, dv)
        ang = w + _apply(r, dw)
        for j in range(3):
            result[row, j] = pos[j]
            result[row, 12 + j] = lin[j]
            result[row, 15 + j] = ang[j]
            for m in range(3):
                result[row, 3 + 3 * j + m] = out[j, m]
    else:
        j = lane - 1
        speed = state[row, 18 + n + j]
        dspeed = delta[row, 12 + n + j]
        disp = delta[row, 12 + j] + dt * (speed + alpha * dspeed)
        result[row, 18 + j] = state[row, 18 + j] + disp
        result[row, 18 + n + j] = speed + dspeed


@wp.kernel
def _step_vjp(
    state: wp.array2d(dtype=float),
    delta: wp.array2d(dtype=float),
    dt: float,
    alpha: float,
    grad: wp.array2d(dtype=float),
    gs: wp.array2d(dtype=float),
    gd: wp.array2d(dtype=float),
    drift: wp.array2d(dtype=float),
):
    row, lane = wp.tid()
    n = (state.shape[1] - 18) // 2
    if lane == 0:
        r = _rotation(state, row)
        v = _three(state, row, 12)
        w = _three(state, row, 15)
        dv = _three(delta, row, 6)
        dw = _three(delta, row, 9)
        dp = _three(delta, row, 0) + (_local(r, v) + dv * alpha) * dt
        dr = _three(delta, row, 3) + (_local(r, w) + dw * alpha) * dt
        gp = _three(grad, row, 0)
        gr = _rotation(grad, row)
        gv = _three(grad, row, 12)
        gw = _three(grad, row, 15)
        k, k2, q, s, t, a, b = _angle(dr)
        turn = wp.identity(n=3, dtype=float) + k * a + k2 * b
        gturn = _tn_product(wp.transpose(r), gr)
        gdr = _angle_vjp(dr, gturn, k, k2, q, s, t, a, b)
        gdp = _local(r, gp)
        gdv = _local(r, gv) + (gdp * dt) * alpha
        gdw = _local(r, gw) + (gdr * dt) * alpha
        # The direct rotation adjoints arrive in reverse creation order.
        # Both drift terms meet at the earlier state split.
        grot = wp.outer(gw, dw) + wp.outer(gv, dv)
        grot = grot + _nt_product(gr, wp.transpose(turn)) + wp.outer(gp, dp)
        extra = wp.outer(w, gdr * dt) + wp.outer(v, gdp * dt)
        glin = _apply(r, gdp * dt)
        gang = _apply(r, gdr * dt)
        for j in range(3):
            gs[row, j] = gp[j]
            gs[row, 12 + j] = gv[j]
            gs[row, 15 + j] = gw[j]
            drift[row, j] = 0.0
            drift[row, 12 + j] = glin[j]
            drift[row, 15 + j] = gang[j]
            for m in range(3):
                gs[row, 3 + j * 3 + m] = grot[j, m]
                drift[row, 3 + j * 3 + m] = extra[j, m]
            gd[row, j] = gdp[j]
            gd[row, 3 + j] = gdr[j]
            gd[row, 6 + j] = gdv[j]
            gd[row, 9 + j] = gdw[j]
    else:
        j = lane - 1
        gq = grad[row, 18 + j]
        gqd = grad[row, 18 + n + j]
        gs[row, 18 + j] = gq
        gs[row, 18 + n + j] = gqd
        drift[row, 18 + j] = 0.0
        drift[row, 18 + n + j] = gq * dt
        gd[row, 12 + j] = gq
        gd[row, 12 + n + j] = gqd + (gq * dt) * alpha


def _launch(kernel: Any, state: torch.Tensor, *args: Any) -> None:
    wp.init()
    wp.launch(
        kernel,
        dim=(len(state), 1 + (state.shape[1] - 18) // 2),
        inputs=[
            (
                wp.from_torch(
                    t.detach().resolve_neg(), dtype=wp.float32, requires_grad=False
                )
                if isinstance(t, torch.Tensor)
                else t
            )
            for t in (state, *args)
        ],
        device=str(state.device),
        stream=current_warp_stream(state.device),
        record_tape=False,
    )


class Step(torch.autograd.Function):
    """Fuse semi-implicit drift, SO(3) exponential and right integration."""

    @staticmethod
    def forward(
        ctx: Any,
        state: torch.Tensor,
        delta: torch.Tensor,
        model: Any,
        drift_state: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(state, delta)
        ctx.coeffs = (model.cfg.step_dt, model.semi_implicit)
        out = torch.empty_like(state, memory_format=torch.contiguous_format)
        _launch(_step, state, delta, *ctx.coeffs, out)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple:
        state, delta = ctx.saved_tensors
        gs = torch.empty_like(state)
        gd = torch.empty_like(delta)
        drift = torch.empty_like(state)
        _launch(_step_vjp, state, delta, *ctx.coeffs, grad, gs, gd, drift)
        return gs, gd, None, drift


@wp.func
def _contact_values(
    i: int,
    j: int,
    z: wp.array2d(dtype=float),
    up: wp.array2d(dtype=float),
    x: wp.array3d(dtype=float),
    q: wp.array2d(dtype=float),
    qd: wp.array2d(dtype=float),
    action: wp.array2d(dtype=float),
    bias: wp.array2d(dtype=float),
    rest: wp.array(dtype=float),
    drive: wp.array2d(dtype=float),
):
    height = z[i, 0] + _reduce(
        up[i, 0] * x[i, j, 0], up[i, 1] * x[i, j, 1], up[i, 2] * x[i, j, 2]
    )
    near = wp.exp(wp.where(height < -0.02, -0.02, height) * _PROXIMITY)
    torque = (
        drive[1, j] * (rest[j] + drive[0, j] * action[i, j] - bias[i, j] - q[i, j])
        - drive[2, j] * qd[i, j]
    )
    return height, near, torque


@wp.kernel
def _contacts(
    state: wp.array2d(dtype=float),
    z: wp.array2d(dtype=float),
    up: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    x: wp.array3d(dtype=float),
    u: wp.array3d(dtype=float),
    q: wp.array2d(dtype=float),
    qd: wp.array2d(dtype=float),
    action: wp.array2d(dtype=float),
    bias: wp.array2d(dtype=float),
    rest: wp.array(dtype=float),
    drive: wp.array2d(dtype=float),
    out: wp.array2d(dtype=float),
):
    i, j = wp.tid()
    n = q.shape[1]
    if j == n:
        r = _rotation(state, i)
        lin = _local(r, _three(state, i, 12))
        ang = _local(r, _three(state, i, 15))
        out[i, 0] = state[i, 2]
        for k in range(3):
            out[i, 1 + k] = -r[2, k]
            out[i, 4 + k] = lin[k]
            out[i, 7 + k] = ang[k]
    else:
        height, near, torque = _contact_values(
            i, j, z, up, x, q, qd, action, bias, rest, drive
        )
        offset = 10 + 2 * n
        out[i, 10 + j] = q[i, j]
        out[i, 10 + n + j] = qd[i, j]
        out[i, offset + j] = wp.where(
            wp.isnan(height), height, wp.clamp(height, -0.05, 1.5)
        )
        out[i, offset + 7 * n + j] = near
        out[i, offset + 11 * n + j] = wp.where(
            wp.isnan(torque), torque, wp.clamp(torque, -1.0, 1.0)
        )
        for k in range(3):
            out[i, offset + n + 3 * j + k] = x[i, j, k]
            out[i, offset + 4 * n + 3 * j + k] = u[i, j, k]
            out[i, offset + 8 * n + 3 * j + k] = near * (u[i, j, k] + v[i, k])


@wp.kernel
def _contacts_vjp(
    state: wp.array2d(dtype=float),
    z: wp.array2d(dtype=float),
    up: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    x: wp.array3d(dtype=float),
    u: wp.array3d(dtype=float),
    q: wp.array2d(dtype=float),
    qd: wp.array2d(dtype=float),
    action: wp.array2d(dtype=float),
    bias: wp.array2d(dtype=float),
    rest: wp.array(dtype=float),
    drive: wp.array2d(dtype=float),
    grad: wp.array2d(dtype=float),
    gs: wp.array2d(dtype=float),
    gz: wp.array2d(dtype=float),
    gup: wp.array3d(dtype=float),
    gv: wp.array3d(dtype=float),
    gx: wp.array3d(dtype=float),
    gu: wp.array3d(dtype=float),
    gq: wp.array2d(dtype=float),
    gqd: wp.array2d(dtype=float),
    ga: wp.array2d(dtype=float),
    gb: wp.array2d(dtype=float),
):
    i, j = wp.tid()
    n = q.shape[1]
    if j == n:
        r = _rotation(state, i)
        lin = _three(grad, i, 4)
        ang = _three(grad, i, 7)
        rot = wp.outer(_three(state, i, 15), ang) + wp.outer(_three(state, i, 12), lin)
        vel = _apply(r, lin)
        omega = _apply(r, ang)
        gs[i, 0] = 0.0
        gs[i, 1] = 0.0
        gs[i, 2] = grad[i, 0]
        for k in range(3):
            gs[i, 3 + k] = rot[0, k]
            gs[i, 6 + k] = rot[1, k]
            gs[i, 9 + k] = rot[2, k] - grad[i, 1 + k]
            gs[i, 12 + k] = vel[k]
            gs[i, 15 + k] = omega[k]
    else:
        height, near, torque = _contact_values(
            i, j, z, up, x, q, qd, action, bias, rest, drive
        )
        offset = 10 + 2 * n
        gs[i, 18 + j] = grad[i, 10 + j]
        gs[i, 18 + n + j] = grad[i, 10 + n + j]
        gt = 0.0
        if torque >= -1.0 and torque <= 1.0:
            gt = grad[i, offset + 11 * n + j]
        gb[i, j] = -gt * drive[1, j]
        gq[i, j] = -gt * drive[1, j]
        gqd[i, j] = -gt * drive[2, j]
        ga[i, j] = gt * drive[1, j] * drive[0, j]
        reduced = wp.vec3()
        for k in range(3):
            gain = grad[i, offset + 8 * n + 3 * j + k]
            reduced[k] = gain * (u[i, j, k] + v[i, k])
            gv[i, j, k] = gain * near
            gu[i, j, k] = grad[i, offset + 4 * n + 3 * j + k] + gain * near
        dn = grad[i, offset + 7 * n + j] + _reduce(reduced[0], reduced[1], reduced[2])
        dh = 0.0
        if height >= -0.02:
            dh = dn * near * _PROXIMITY
        if height >= -0.05 and height <= 1.5:
            dh = dh + grad[i, offset + j]
        gz[i, j] = dh
        for k in range(3):
            gup[i, j, k] = dh * x[i, j, k]
            gx[i, j, k] = grad[i, offset + n + 3 * j + k] + dh * up[i, k]


class Contacts(torch.autograd.Function):
    """Pack the root, drive and relative link features in one traversal."""

    @staticmethod
    def forward(ctx: Any, *values: torch.Tensor) -> torch.Tensor:
        state = values[0]
        ctx.save_for_backward(*values)
        out = state.new_empty((len(state), 10 + 7 * (state.shape[1] - 18)))
        _launch(_contacts, *values, out)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple:
        values = ctx.saved_tensors
        state, _, _, _, x, u, q, *_ = values
        gz = torch.empty_like(q)
        gs = torch.empty_like(state)
        gup, gv, gx, gu = (
            torch.empty_like(x, memory_format=torch.contiguous_format) for _ in range(4)
        )
        gq, gqd, ga, gb = (torch.empty_like(q) for _ in range(4))
        _launch(_contacts_vjp, *values, grad, gs, gz, gup, gv, gx, gu, gq, gqd, ga, gb)
        # Keep the exact reduction tree of broadcast root data. The joint
        # count can change the parallel reduction chosen by Torch.
        return (
            gs,
            gz.sum(1, True),
            gup.sum(1),
            gv.sum(1),
            gx,
            gu,
            gq,
            gqd,
            ga,
            gb,
            None,
            None,
        )
