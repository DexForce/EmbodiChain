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

"""CUDA-Graph-captured Truncated BPTT (SHAC) strategy plugin for PR #1378.

Captures:
1. The entire ``H``-step differentiable rollout, static observation
   normalization, actor policy forward pass, optional row-wise action-adjoint
   clipping, fused single-launch Warp forward/backward kinematics (when
   applicable), frozen-critic terminal bootstrapping, and full PyTorch/Warp
   ``backward()`` into a single ``torch.cuda.CUDAGraph`` on the environment's
   dedicated capture stream.
2. The critic TD(lambda) target computation and ``critic_epochs x
   critic_minibatches`` Adam regression loop into a second
   ``torch.cuda.CUDAGraph`` (with live 0-D CUDA tensor LR syncing for LR
   schedulers and in-graph non-finite gradient guarding).

Eliminates per-step Python / autograd / FK / critic-minibatch dispatch overhead
while preserving exact mathematical gradient parity with eager
``TruncatedBPTTStrategy`` + ``APGActorCritic`` (and ``APG``).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import math
import time
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch.overrides import TorchFunctionMode
from tensordict import TensorDict

from embodichain.learning.rl.algo import APG, APGActorCritic
from embodichain.learning.rl.algo.apg_actor_critic import (
    differentiable_lambda_returns,
)
from embodichain.learning.rl.bptt import (
    BPTTStrategy,
    TruncatedBPTTStrategy,
    register_bptt_strategy,
)
from embodichain.learning.rl.env import DifferentiableEnvProtocol
from embodichain.learning.rl.gradients import (
    BatchedGradientNormStats,
    clip_batched_gradient_norm,
)

try:
    import mujoco
    import warp as wp

    _HAS_WARP_FK = True
    _J_FREE = int(mujoco.mjtJoint.mjJNT_FREE)
    _J_SLIDE = int(mujoco.mjtJoint.mjJNT_SLIDE)
    _J_HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)
except Exception:  # pragma: no cover - optional acceleration
    _HAS_WARP_FK = False
    _J_FREE = 0
    _J_SLIDE = 2
    _J_HINGE = 3

if TYPE_CHECKING:
    from embodichain.learning.rl.differentiable_trainer import (
        DifferentiableTrainer,
        DifferentiableTrainerCfg,
    )

__all__ = ["CUDAGraphTruncatedBPTTStrategy"]

_LOG_SQRT_2PI_PLUS_HALF = 0.5 + 0.5 * math.log(2.0 * math.pi)
_INT_INDEX_DTYPES = (
    torch.int64,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
)


# --------------------------------------------------------------------------- #
# Optional fused single-launch Warp FK forward/backward kernels
# --------------------------------------------------------------------------- #
if _HAS_WARP_FK:

    @wp.func
    def _fk_quat_wxyz_to_mat(w: float, x: float, y: float, z: float) -> wp.mat33:
        xx = x * x
        yy = y * y
        zz = z * z
        xy = x * y
        xz = x * z
        yz = y * z
        wx = w * x
        wy = w * y
        wz = w * z
        return wp.mat33(
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy - wz),
            2.0 * (xz + wy),
            2.0 * (xy + wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (yz - wx),
            2.0 * (xz - wy),
            2.0 * (yz + wx),
            1.0 - 2.0 * (xx + yy),
        )

    @wp.func
    def _fk_axis_angle_to_mat(axis: wp.vec3, angle: float) -> wp.mat33:
        c = wp.cos(angle)
        s = wp.sin(angle)
        omc = 1.0 - c
        ux = axis[0]
        uy = axis[1]
        uz = axis[2]
        return wp.mat33(
            c + ux * ux * omc,
            ux * uy * omc - uz * s,
            ux * uz * omc + uy * s,
            uy * ux * omc + uz * s,
            c + uy * uy * omc,
            uy * uz * omc - ux * s,
            uz * ux * omc - uy * s,
            uz * uy * omc + ux * s,
            c + uz * uz * omc,
        )

    @wp.func
    def _fk_outer3(a: wp.vec3, b: wp.vec3) -> wp.mat33:
        return wp.mat33(
            a[0] * b[0],
            a[0] * b[1],
            a[0] * b[2],
            a[1] * b[0],
            a[1] * b[1],
            a[1] * b[2],
            a[2] * b[0],
            a[2] * b[1],
            a[2] * b[2],
        )

    @wp.func
    def _fk_mat33_dot(a: wp.mat33, b: wp.mat33) -> float:
        return (
            a[0, 0] * b[0, 0]
            + a[0, 1] * b[0, 1]
            + a[0, 2] * b[0, 2]
            + a[1, 0] * b[1, 0]
            + a[1, 1] * b[1, 1]
            + a[1, 2] * b[1, 2]
            + a[2, 0] * b[2, 0]
            + a[2, 1] * b[2, 1]
            + a[2, 2] * b[2, 2]
        )

    @wp.kernel
    def _fk_fwd_kernel(
        qpos: wp.array2d(dtype=float),
        parent_id: wp.array(dtype=int),
        jtype: wp.array(dtype=int),
        qadr: wp.array(dtype=int),
        bpos: wp.array(dtype=wp.vec3),
        bmat: wp.array(dtype=wp.mat33),
        jpos: wp.array(dtype=wp.vec3),
        jaxis: wp.array(dtype=wp.vec3),
        qref: wp.array(dtype=float),
        nbody: int,
        xpos: wp.array2d(dtype=wp.vec3),
        xmat: wp.array2d(dtype=wp.mat33),
    ):
        w = wp.tid()
        xpos[w, 0] = wp.vec3(0.0, 0.0, 0.0)
        xmat[w, 0] = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        for b in range(1, nbody):
            jt = jtype[b]
            if jt == 0:
                qa = qadr[b]
                pos = wp.vec3(qpos[w, qa], qpos[w, qa + 1], qpos[w, qa + 2])
                qw = qpos[w, qa + 3]
                qx = qpos[w, qa + 4]
                qy = qpos[w, qa + 5]
                qz = qpos[w, qa + 6]
                n = wp.max(wp.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1.0e-12)
                mat = _fk_quat_wxyz_to_mat(qw / n, qx / n, qy / n, qz / n)
            else:
                p = parent_id[b]
                p_pos = xpos[w, p]
                p_mat = xmat[w, p]
                base_pos = p_pos + p_mat * bpos[b]
                base_mat = p_mat * bmat[b]
                if jt == -1:
                    pos = base_pos
                    mat = base_mat
                elif jt == 2:
                    dq = qpos[w, qadr[b]] - qref[b]
                    axis_w = base_mat * jaxis[b]
                    pos = base_pos + dq * axis_w
                    mat = base_mat
                else:
                    dq = qpos[w, qadr[b]] - qref[b]
                    anchor_w = base_pos + base_mat * jpos[b]
                    r_loc = _fk_axis_angle_to_mat(jaxis[b], dq)
                    mat = base_mat * r_loc
                    pos = anchor_w - mat * jpos[b]
            xpos[w, b] = pos
            xmat[w, b] = mat

    @wp.kernel
    def _fk_bwd_kernel(
        qpos: wp.array2d(dtype=float),
        xmat: wp.array2d(dtype=wp.mat33),
        parent_id: wp.array(dtype=int),
        jtype: wp.array(dtype=int),
        qadr: wp.array(dtype=int),
        bpos: wp.array(dtype=wp.vec3),
        bmat: wp.array(dtype=wp.mat33),
        jpos: wp.array(dtype=wp.vec3),
        jaxis: wp.array(dtype=wp.vec3),
        qref: wp.array(dtype=float),
        nbody: int,
        g_xpos: wp.array2d(dtype=wp.vec3),
        g_xmat: wp.array2d(dtype=wp.mat33),
        grad_qpos: wp.array2d(dtype=float),
    ):
        w = wp.tid()
        for rev in range(nbody - 1):
            b = nbody - 1 - rev
            gp = g_xpos[w, b]
            gm = g_xmat[w, b]
            jt = jtype[b]
            if jt == 0:
                qa = qadr[b]
                grad_qpos[w, qa] = grad_qpos[w, qa] + gp[0]
                grad_qpos[w, qa + 1] = grad_qpos[w, qa + 1] + gp[1]
                grad_qpos[w, qa + 2] = grad_qpos[w, qa + 2] + gp[2]
                qw = qpos[w, qa + 3]
                qx = qpos[w, qa + 4]
                qy = qpos[w, qa + 5]
                qz = qpos[w, qa + 6]
                n_raw = wp.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
                n = wp.max(n_raw, 1.0e-12)
                w0 = qw / n
                x0 = qx / n
                y0 = qy / n
                z0 = qz / n
                gw0 = 2.0 * (
                    -z0 * gm[0, 1]
                    + y0 * gm[0, 2]
                    + z0 * gm[1, 0]
                    - x0 * gm[1, 2]
                    - y0 * gm[2, 0]
                    + x0 * gm[2, 1]
                )
                gx0 = 2.0 * (
                    y0 * gm[0, 1]
                    + z0 * gm[0, 2]
                    + y0 * gm[1, 0]
                    - 2.0 * x0 * gm[1, 1]
                    - w0 * gm[1, 2]
                    + z0 * gm[2, 0]
                    + w0 * gm[2, 1]
                    - 2.0 * x0 * gm[2, 2]
                )
                gy0 = 2.0 * (
                    -2.0 * y0 * gm[0, 0]
                    + x0 * gm[0, 1]
                    + w0 * gm[0, 2]
                    + x0 * gm[1, 0]
                    + z0 * gm[1, 2]
                    - w0 * gm[2, 0]
                    + z0 * gm[2, 1]
                    - 2.0 * y0 * gm[2, 2]
                )
                gz0 = 2.0 * (
                    -2.0 * z0 * gm[0, 0]
                    - w0 * gm[0, 1]
                    + x0 * gm[0, 2]
                    + w0 * gm[1, 0]
                    - 2.0 * z0 * gm[1, 1]
                    + y0 * gm[1, 2]
                    + x0 * gm[2, 0]
                    + y0 * gm[2, 1]
                )
                if n_raw > 1.0e-12:
                    dot = gw0 * w0 + gx0 * x0 + gy0 * y0 + gz0 * z0
                    inv_n = 1.0 / n_raw
                    grad_qpos[w, qa + 3] = (
                        grad_qpos[w, qa + 3] + (gw0 - dot * w0) * inv_n
                    )
                    grad_qpos[w, qa + 4] = (
                        grad_qpos[w, qa + 4] + (gx0 - dot * x0) * inv_n
                    )
                    grad_qpos[w, qa + 5] = (
                        grad_qpos[w, qa + 5] + (gy0 - dot * y0) * inv_n
                    )
                    grad_qpos[w, qa + 6] = (
                        grad_qpos[w, qa + 6] + (gz0 - dot * z0) * inv_n
                    )
                else:
                    inv_n = 1.0 / 1.0e-12
                    grad_qpos[w, qa + 3] = grad_qpos[w, qa + 3] + gw0 * inv_n
                    grad_qpos[w, qa + 4] = grad_qpos[w, qa + 4] + gx0 * inv_n
                    grad_qpos[w, qa + 5] = grad_qpos[w, qa + 5] + gy0 * inv_n
                    grad_qpos[w, qa + 6] = grad_qpos[w, qa + 6] + gz0 * inv_n
            else:
                p = parent_id[b]
                p_mat = xmat[w, p]
                base_mat = p_mat * bmat[b]
                if jt == -1:
                    g_base_pos = gp
                    g_base_mat = gm
                elif jt == 2:
                    qa = qadr[b]
                    dq = qpos[w, qa] - qref[b]
                    axis_w = base_mat * jaxis[b]
                    grad_qpos[w, qa] = grad_qpos[w, qa] + wp.dot(gp, axis_w)
                    g_base_pos = gp
                    g_base_mat = gm + _fk_outer3(dq * gp, jaxis[b])
                else:
                    qa = qadr[b]
                    dq = qpos[w, qa] - qref[b]
                    r_loc = _fk_axis_angle_to_mat(jaxis[b], dq)
                    g_mat_tot = gm - _fk_outer3(gp, jpos[b])
                    g_base_mat = g_mat_tot * wp.transpose(r_loc)
                    g_r_loc = wp.transpose(base_mat) * g_mat_tot
                    u = jaxis[b]
                    skew_u = wp.mat33(
                        0.0,
                        -u[2],
                        u[1],
                        u[2],
                        0.0,
                        -u[0],
                        -u[1],
                        u[0],
                        0.0,
                    )
                    dR = skew_u * r_loc
                    grad_qpos[w, qa] = grad_qpos[w, qa] + _fk_mat33_dot(g_r_loc, dR)
                    g_base_pos = gp
                    g_base_mat = g_base_mat + _fk_outer3(gp, jpos[b])

                g_xpos[w, p] = g_xpos[w, p] + g_base_pos
                g_xmat[w, p] = (
                    g_xmat[w, p]
                    + _fk_outer3(g_base_pos, bpos[b])
                    + g_base_mat * wp.transpose(bmat[b])
                )

    class _WarpFKFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, qpos: torch.Tensor, meta: dict[str, Any]):
            qpos_c = qpos.contiguous()
            B = qpos_c.shape[0]
            nbody = meta["nbody"]
            xpos = torch.empty((B, nbody, 3), dtype=torch.float32, device=qpos_c.device)
            xmat = torch.empty(
                (B, nbody, 3, 3), dtype=torch.float32, device=qpos_c.device
            )
            caller = torch.cuda.current_stream(qpos_c.device)
            stream = (
                meta["warp_stream"]
                if caller == meta["torch_stream"]
                else wp.stream_from_torch(caller)
            )
            wp.launch(
                _fk_fwd_kernel,
                dim=B,
                inputs=[
                    wp.from_torch(qpos_c, requires_grad=False),
                    meta["parent_id"],
                    meta["jtype"],
                    meta["qadr"],
                    meta["bpos"],
                    meta["bmat"],
                    meta["jpos"],
                    meta["jaxis"],
                    meta["qref"],
                    nbody,
                    wp.from_torch(xpos, dtype=wp.vec3, requires_grad=False),
                    wp.from_torch(xmat, dtype=wp.mat33, requires_grad=False),
                ],
                stream=stream,
            )
            ctx.meta = meta
            ctx.save_for_backward(qpos_c, xmat)
            return xpos, xmat

        @staticmethod
        def backward(
            ctx: Any,
            grad_xpos: torch.Tensor | None,
            grad_xmat: torch.Tensor | None,
        ):
            qpos_c, xmat = ctx.saved_tensors
            meta = ctx.meta
            B, nq = qpos_c.shape
            nbody = meta["nbody"]
            g_xpos = (
                grad_xpos.contiguous().clone()
                if grad_xpos is not None
                else torch.zeros(
                    (B, nbody, 3), dtype=torch.float32, device=qpos_c.device
                )
            )
            g_xmat = (
                grad_xmat.contiguous().clone()
                if grad_xmat is not None
                else torch.zeros(
                    (B, nbody, 3, 3), dtype=torch.float32, device=qpos_c.device
                )
            )
            grad_qpos = torch.zeros((B, nq), dtype=torch.float32, device=qpos_c.device)
            caller = torch.cuda.current_stream(qpos_c.device)
            stream = (
                meta["warp_stream"]
                if caller == meta["torch_stream"]
                else wp.stream_from_torch(caller)
            )
            wp.launch(
                _fk_bwd_kernel,
                dim=B,
                inputs=[
                    wp.from_torch(qpos_c, requires_grad=False),
                    wp.from_torch(xmat, dtype=wp.mat33, requires_grad=False),
                    meta["parent_id"],
                    meta["jtype"],
                    meta["qadr"],
                    meta["bpos"],
                    meta["bmat"],
                    meta["jpos"],
                    meta["jaxis"],
                    meta["qref"],
                    nbody,
                    wp.from_torch(g_xpos, dtype=wp.vec3, requires_grad=False),
                    wp.from_torch(g_xmat, dtype=wp.mat33, requires_grad=False),
                    wp.from_torch(grad_qpos, requires_grad=False),
                ],
                stream=stream,
            )
            return grad_qpos, None


def _build_warp_fk_meta(
    fk: Any,
    torch_stream: torch.cuda.Stream,
    warp_stream: Any,
) -> dict[str, Any] | None:
    """Build GPU metadata arrays for fused single-launch Warp FK if compatible."""
    if not _HAS_WARP_FK:
        return None
    specs = getattr(fk, "_specs", None)
    nbody = getattr(fk, "nbody", None)
    dev = getattr(fk, "device", None)
    if not isinstance(specs, list) or not isinstance(nbody, int) or nbody <= 1:
        return None
    if dev is None or torch.device(dev).type != "cuda":
        return None

    parent_id = torch.zeros(nbody, dtype=torch.int32, device=dev)
    jtype = torch.full((nbody,), -1, dtype=torch.int32, device=dev)
    qadr = torch.zeros(nbody, dtype=torch.int32, device=dev)
    bpos = torch.zeros((nbody, 3), dtype=torch.float32, device=dev)
    bmat = (
        torch.eye(3, dtype=torch.float32, device=dev).unsqueeze(0).repeat(nbody, 1, 1)
    )
    jpos = torch.zeros((nbody, 3), dtype=torch.float32, device=dev)
    jaxis = torch.zeros((nbody, 3), dtype=torch.float32, device=dev)
    qref = torch.zeros(nbody, dtype=torch.float32, device=dev)

    for sp in specs:
        b = int(sp["b"])
        jt = int(sp["jtype"])
        parent_id[b] = int(sp["p"])
        if jt == _J_FREE:
            jtype[b] = 0
            qadr[b] = int(sp["qadr"])
        elif jt == -1:
            jtype[b] = -1
            bpos[b] = sp["bpos"]
            bmat[b] = sp["bmat"]
        elif jt == _J_SLIDE:
            jtype[b] = 2
            qadr[b] = int(sp["qadr"])
            bpos[b] = sp["bpos"]
            bmat[b] = sp["bmat"]
            jaxis[b] = sp["jaxis"]
            qref[b] = float(sp["qref"])
        elif jt == _J_HINGE:
            jtype[b] = 3
            qadr[b] = int(sp["qadr"])
            bpos[b] = sp["bpos"]
            bmat[b] = sp["bmat"]
            jpos[b] = sp["jpos"]
            jaxis[b] = sp["jaxis"]
            qref[b] = float(sp["qref"])
        else:
            return None

    return {
        "nbody": nbody,
        "torch_stream": torch_stream,
        "warp_stream": warp_stream,
        "_tensors": (parent_id, jtype, qadr, bpos, bmat, jpos, jaxis, qref),
        "parent_id": wp.from_torch(parent_id, requires_grad=False),
        "jtype": wp.from_torch(jtype, requires_grad=False),
        "qadr": wp.from_torch(qadr, requires_grad=False),
        "bpos": wp.from_torch(bpos, dtype=wp.vec3, requires_grad=False),
        "bmat": wp.from_torch(bmat, dtype=wp.mat33, requires_grad=False),
        "jpos": wp.from_torch(jpos, dtype=wp.vec3, requires_grad=False),
        "jaxis": wp.from_torch(jaxis, dtype=wp.vec3, requires_grad=False),
        "qref": wp.from_torch(qref, requires_grad=False),
    }


# --------------------------------------------------------------------------- #
# Capture-time graph-safety guards (zero runtime overhead during graph.replay)
# --------------------------------------------------------------------------- #
def _to_hashable_const(data: Any, *, max_elems: int = 64) -> Any | None:
    """Convert small Python numeric literals/sequences into a hashable key."""
    if isinstance(data, (bool, int, float)):
        return (type(data).__name__, data)
    if isinstance(data, (list, tuple)) and len(data) <= max_elems:
        items = []
        for elem in data:
            converted = _to_hashable_const(elem, max_elems=max_elems)
            if converted is None:
                return None
            items.append(converted)
        return tuple(items)
    return None


def _build_const_on_device(
    data: Any,
    *,
    dtype: torch.dtype | None,
    device: torch.device,
) -> torch.Tensor:
    """Construct a small constant tensor on GPU using fill/stack (no H2D copy)."""
    if isinstance(data, (bool, int, float)):
        target_dtype = dtype
        if target_dtype is None:
            if isinstance(data, bool):
                target_dtype = torch.bool
            elif isinstance(data, int):
                target_dtype = torch.int64
            else:
                target_dtype = torch.float32
        return torch.full((), data, dtype=target_dtype, device=device)
    assert isinstance(data, (list, tuple))
    return torch.stack(
        [_build_const_on_device(elem, dtype=dtype, device=device) for elem in data],
        dim=0,
    )


@contextmanager
def _constant_tensor_cache_guard(
    cache: dict[tuple[Any, ...], torch.Tensor],
) -> Iterator[None]:
    """Hoist small constant CUDA ``torch.tensor(...)`` literals to GPU buffers."""
    orig_tensor = torch.tensor

    def _safe_tensor(
        data: Any,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | int | None = None,
        requires_grad: bool = False,
        pin_memory: bool = False,
    ) -> torch.Tensor:
        if (
            not requires_grad
            and not pin_memory
            and device is not None
            and not isinstance(data, torch.Tensor)
        ):
            dev = torch.device(device)
            if dev.type == "cuda":
                hashable = _to_hashable_const(data)
                if hashable is not None:
                    dev_idx = (
                        dev.index
                        if dev.index is not None
                        else torch.cuda.current_device()
                    )
                    key = (hashable, dtype, dev_idx)
                    cached = cache.get(key)
                    if cached is not None:
                        return cached.clone()
                    with torch.cuda.device(dev_idx):
                        capturing = torch.cuda.is_current_stream_capturing()
                    if not capturing:
                        created = orig_tensor(data, dtype=dtype, device=dev)
                        cache[key] = created
                        return created.clone()
                    return _build_const_on_device(data, dtype=dtype, device=dev)
        return orig_tensor(
            data,
            dtype=dtype,
            device=device,
            requires_grad=requires_grad,
            pin_memory=pin_memory,
        )

    torch.tensor = _safe_tensor  # type: ignore[assignment]
    try:
        yield
    finally:
        torch.tensor = orig_tensor  # type: ignore[assignment]


def _is_cuda_0d_int(obj: Any) -> bool:
    return (
        isinstance(obj, torch.Tensor)
        and obj.ndim == 0
        and obj.is_cuda
        and obj.dtype in _INT_INDEX_DTYPES
    )


class _GraphSafeIndexMode(TorchFunctionMode):
    """Avoid D2H syncs on 0-D CUDA integer tensor indexing during graph capture."""

    def __torch_function__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        if func is torch.Tensor.__setitem__ and len(args) == 3:
            self_t, idx, val = args
            if _is_cuda_0d_int(idx):
                new_idx = idx.unsqueeze(0)
                if isinstance(val, torch.Tensor) and val.ndim == self_t.ndim - 1:
                    val = val.unsqueeze(0)
                return func(self_t, new_idx, val)
            if isinstance(idx, tuple) and any(_is_cuda_0d_int(i) for i in idx):
                first_0d = next(k for k, i in enumerate(idx) if _is_cuda_0d_int(i))
                new_idx = tuple(
                    i.unsqueeze(0) if _is_cuda_0d_int(i) else i for i in idx
                )
                if isinstance(val, torch.Tensor) and val.ndim < self_t.ndim:
                    axis = sum(
                        1 for prev in idx[:first_0d] if not isinstance(prev, int)
                    )
                    if axis <= val.ndim:
                        val = val.unsqueeze(axis)
                return func(self_t, new_idx, val)
        return func(*args, **kwargs)


def _collect_cuda_generators(
    env: Any,
    device: torch.device,
) -> list[torch.Generator]:
    """Collect the default CUDA generator and any CUDA ``torch.Generator`` on ``env``."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    generators: list[torch.Generator] = []
    seen: set[int] = set()

    def _maybe_add(obj: Any) -> None:
        if (
            isinstance(obj, torch.Generator)
            and obj.device.type == "cuda"
            and (obj.device.index is None or obj.device.index == dev_idx)
            and id(obj) not in seen
        ):
            seen.add(id(obj))
            generators.append(obj)

    _maybe_add(torch.cuda.default_generators[dev_idx])
    env_dict = getattr(env, "__dict__", None)
    if isinstance(env_dict, dict):
        for val in env_dict.values():
            _maybe_add(val)
    return generators


def _eval_critic_value(policy: nn.Module, obs: torch.Tensor) -> torch.Tensor:
    """Evaluate critic value without per-call TensorDict allocation."""
    critic = getattr(policy, "critic", None)
    if critic is not None:
        critic_norm = getattr(policy, "critic_obs_normalizer", None)
        critic_in = critic_norm(obs) if critic_norm is not None else obs
        return critic(critic_in).squeeze(-1)
    fields = TensorDict(
        {"obs": obs, "critic_obs": obs},
        batch_size=obs.shape[:-1],
        device=obs.device,
    )
    return policy.get_value(fields)["value"]


def _eval_bootstrap_value(
    algo: Any, policy: nn.Module, obs: torch.Tensor
) -> torch.Tensor:
    """Evaluate successor values with the algorithm's target critic when enabled."""
    target = getattr(algo, "_target_critic", None)
    if target is None:
        return _eval_critic_value(policy, obs)
    critic_norm = getattr(policy, "critic_obs_normalizer", None)
    critic_in = critic_norm(obs) if critic_norm is not None else obs
    return target(critic_in).squeeze(-1)


def _actor_action_and_entropy(
    policy: nn.Module,
    obs_in: torch.Tensor,
    *,
    deterministic: bool,
    compute_entropy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Graph-safe actor forward pass matching ``ActorCritic`` / ``ActorOnly``."""
    actor_norm = getattr(policy, "actor_obs_normalizer", None)
    actor_in = actor_norm(obs_in) if actor_norm is not None else obs_in
    mean = policy.actor(actor_in)

    if hasattr(policy, "action_std"):
        std = policy.action_std.expand(mean.shape[0], -1)
    elif hasattr(policy, "log_std"):
        lo = float(getattr(policy, "log_std_min", -5.0))
        hi = float(getattr(policy, "log_std_max", 2.0))
        std = policy.log_std.clamp(lo, hi).exp().expand(mean.shape[0], -1)
    else:
        std = None

    if deterministic or std is None:
        action = mean
    else:
        action = mean + std * torch.randn_like(mean)

    entropy: torch.Tensor | None = None
    if compute_entropy and std is not None:
        entropy = (_LOG_SQRT_2PI_PLUS_HALF + torch.log(std)).sum(dim=-1)
    return action, entropy


def _tensor_split_slices(total: int, chunks: int) -> tuple[slice, ...]:
    """Return exact index slices matching ``torch.tensor_split(total, chunks)``."""
    base, rem = divmod(total, chunks)
    slices: list[slice] = []
    start = 0
    for idx in range(chunks):
        end = start + base + (1 if idx < rem else 0)
        slices.append(slice(start, end))
        start = end
    return tuple(slices)


# --------------------------------------------------------------------------- #
# PR #1378 CUDA-Graph Truncated BPTT Strategy Plugin
# --------------------------------------------------------------------------- #
class CUDAGraphTruncatedBPTTStrategy(BPTTStrategy):
    """CUDA-Graph-captured truncated BPTT strategy (CUDA-Graph SHAC / APG).

    Captures the complete ``H``-step differentiable rollout, fused Warp FK (if
    supported), frozen-critic terminal bootstrapping, and full PyTorch/Warp
    ``loss.backward()`` into a single ``torch.cuda.CUDAGraph``, and optionally
    captures the critic TD(lambda) regression loop into a second
    ``torch.cuda.CUDAGraph``.
    """

    canonical_mode = "cuda_graph_shac"
    prefers_update_budget = False

    def __init__(
        self,
        *,
        warmup_steps: int = 2,
        capture_critic_update: bool = True,
        use_fused_warp_fk: bool = True,
        track_episode_stats: bool = False,
    ) -> None:
        if warmup_steps < 1:
            raise ValueError("warmup_steps must be at least 1.")
        self.warmup_steps = int(warmup_steps)
        self.capture_critic_update = bool(capture_critic_update)
        self.use_fused_warp_fk = bool(use_fused_warp_fk)
        self.track_episode_stats = bool(track_episode_stats)

        self._captured_key: tuple[Any, ...] | None = None
        self._stream: torch.cuda.Stream | None = None
        self._warp_stream: Any = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._const_tensor_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self._warp_fk_meta: dict[str, Any] | None = None

        # Static state I/O buffers
        self._in_state: tuple[torch.Tensor, ...] = ()
        self._out_state: tuple[torch.Tensor, ...] = ()
        self._in_step_count: torch.Tensor | None = None
        self._out_step_count: torch.Tensor | None = None
        self._out_obs: torch.Tensor | None = None

        # Static obs normalizer buffers
        self._g_obs_mean: torch.Tensor | None = None
        self._g_obs_denom: torch.Tensor | None = None
        self._g_obs_mask: torch.Tensor | None = None

        # Static action space clipping bounds
        self._g_action_low: torch.Tensor | None = None
        self._g_action_high: torch.Tensor | None = None

        # Static rollout transition buffers (filled inside actor CUDA graph)
        self._g_obs_raw_buf: torch.Tensor | None = None
        self._g_critic_in_buf: torch.Tensor | None = None
        self._g_critic_succ_buf: torch.Tensor | None = None
        self._g_rew_buf: torch.Tensor | None = None
        self._g_cont_buf: torch.Tensor | None = None
        self._g_done_buf: torch.Tensor | None = None
        self._g_critic_w_buf: torch.Tensor | None = None
        self._has_valid_mask: bool = False

        # Static scalar metric buffers (filled inside actor CUDA graph)
        self._g_loss: torch.Tensor | None = None
        self._g_obj: torch.Tensor | None = None
        self._g_ent: torch.Tensor | None = None
        self._g_metrics_pack: torch.Tensor | None = None

        # Captured actor parameter / static grad buffer bindings
        self._actor_params: tuple[nn.Parameter, ...] = ()
        self._captured_grad_params: tuple[nn.Parameter, ...] = ()
        self._captured_grad_bufs: tuple[torch.Tensor, ...] = ()
        self._grad_stats: BatchedGradientNormStats | None = None

        # Optional captured critic CUDA graph state
        self._critic_graph: torch.cuda.CUDAGraph | None = None
        self._critic_grad_params: tuple[nn.Parameter, ...] = ()
        self._critic_grad_bufs: tuple[torch.Tensor, ...] = ()
        self._critic_zero_bufs: tuple[torch.Tensor, ...] = ()
        self._g_critic_lrs: tuple[torch.Tensor, ...] = ()
        self._g_critic_metrics_pack: torch.Tensor | None = None

        self._eager_fallback = TruncatedBPTTStrategy()

    def validate_config(
        self,
        cfg: DifferentiableTrainerCfg,
        update_horizon: int,
    ) -> None:
        if cfg.segment_length <= 0:
            raise ValueError("segment_length must be positive.")
        if update_horizon < cfg.segment_length:
            raise ValueError("update_horizon must be at least segment_length.")
        if update_horizon % cfg.segment_length != 0:
            raise ValueError("update_horizon must be divisible by segment_length.")
        super().validate_config(cfg, update_horizon)

    def validate_env(self, env: DifferentiableEnvProtocol) -> None:
        if torch.device(env.device).type != "cuda":
            raise ValueError(
                "CUDAGraphTruncatedBPTTStrategy requires a CUDA environment."
            )
        if not (
            callable(getattr(env, "capture_checkpoint_state", None))
            and callable(getattr(env, "restore_checkpoint_state", None))
        ):
            raise TypeError(
                "CUDAGraphTruncatedBPTTStrategy requires an environment "
                "implementing capture_checkpoint_state / restore_checkpoint_state."
            )

    def steps_per_update(
        self,
        cfg: DifferentiableTrainerCfg,
        env: DifferentiableEnvProtocol,
        update_horizon: int,
    ) -> int:
        del cfg
        return update_horizon * env.num_envs

    def checkpoint_trainer_config(
        self,
        cfg: DifferentiableTrainerCfg,
        env: DifferentiableEnvProtocol,
        update_horizon: int,
    ) -> dict[str, Any]:
        del env
        return {
            "rollout_mode": self.canonical_mode,
            "deterministic_actions": cfg.deterministic_actions,
            "clip_actions_to_space": cfg.clip_actions_to_space,
            "action_adjoint_max_norm": cfg.action_adjoint_max_norm,
            "segment_length": cfg.segment_length,
            "update_horizon": update_horizon,
        }

    def reset_graph(self) -> None:
        """Release any captured CUDA graphs and static buffers."""
        self._captured_key = None
        self._graph = None
        self._critic_graph = None
        self._const_tensor_cache.clear()
        self._warp_fk_meta = None
        self._in_state = ()
        self._out_state = ()
        self._in_step_count = None
        self._out_step_count = None
        self._out_obs = None
        self._captured_grad_params = ()
        self._captured_grad_bufs = ()
        self._critic_grad_params = ()
        self._critic_grad_bufs = ()
        self._critic_zero_bufs = ()
        self._g_critic_lrs = ()
        self._grad_stats = None

    def _resolve_stream(self, env: Any, device: torch.device) -> torch.cuda.Stream:
        adjoint = getattr(env, "adjoint", None)
        capture_stream = getattr(adjoint, "capture_stream", None)
        if isinstance(capture_stream, torch.cuda.Stream):
            self._warp_stream = getattr(adjoint, "_warp_stream", None)
            return capture_stream
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=device)
        if _HAS_WARP_FK and self._warp_stream is None:
            self._warp_stream = wp.stream_from_torch(self._stream)
        return self._stream

    def _capture_key(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
    ) -> tuple[Any, ...]:
        return (
            id(trainer.env),
            id(trainer.policy),
            id(trainer.algorithm),
            int(horizon),
            int(trainer.env.num_envs),
            bool(trainer.cfg.deterministic_actions),
            bool(trainer.cfg.clip_actions_to_space),
            float(trainer.cfg.action_adjoint_max_norm),
            float(trainer.cfg.action_adjoint_clip_quantile),
            trainer.observation_normalizer is not None,
            isinstance(trainer.algorithm, APGActorCritic),
            float(trainer.algorithm.cfg.gamma),
            float(trainer.algorithm.cfg.ent_coef),
            bool(getattr(trainer.algorithm.cfg, "normalize_return", False)),
            bool(self.capture_critic_update),
            bool(self.use_fused_warp_fk),
        )

    def _normalize_obs_static(self, obs: torch.Tensor) -> torch.Tensor:
        if self._g_obs_mean is None:
            return obs
        assert self._g_obs_denom is not None and self._g_obs_mask is not None
        normalized = (obs - self._g_obs_mean) / self._g_obs_denom
        return torch.where(self._g_obs_mask, normalized, obs)

    def _refresh_normalizer_buffers(self, trainer: DifferentiableTrainer) -> None:
        norm = trainer.observation_normalizer
        if norm is None or self._g_obs_mean is None:
            return
        assert self._g_obs_denom is not None and self._g_obs_mask is not None
        self._g_obs_mean.copy_(norm.mean)
        self._g_obs_denom.copy_(norm.var.sqrt() + 1.0e-8)
        self._g_obs_mask.copy_(norm.normalize_mask)

    def _sync_env_into_input_buffers(self, env: Any) -> None:
        """Copy live env state into static input buffers if externally modified."""
        if not self._in_state or self._in_step_count is None:
            return
        phys = getattr(env, "_phys_state", None)
        if (
            isinstance(phys, torch.Tensor)
            and phys.data_ptr() == self._in_state[0].data_ptr()
            and getattr(env, "_step_count", None) is self._in_step_count
        ):
            return
        cur_tensors, cur_meta = env.capture_checkpoint_state()
        for dst, src in zip(self._in_state, cur_tensors, strict=True):
            if dst.data_ptr() != src.data_ptr():
                dst.copy_(src.detach())
        src_step = cur_meta["step_count"]
        if self._in_step_count.data_ptr() != src_step.data_ptr():
            self._in_step_count.copy_(src_step)

    def _bind_env_to_static_state(self, env: Any) -> None:
        """Bind ``env`` live tensors directly to static input buffers (zero-FK)."""
        assert self._in_step_count is not None
        if (
            hasattr(env, "_phys_state")
            and hasattr(env, "_prev_action")
            and hasattr(env, "_last_con_out")
            and hasattr(env, "_step_count")
        ):
            env._phys_state = self._in_state[0]
            env._prev_action = self._in_state[1]
            env._last_con_out = self._in_state[2]
            if len(self._in_state) > 3 and hasattr(
                env, "_restore_extra_checkpoint_tensors"
            ):
                env._restore_extra_checkpoint_tensors(self._in_state[3:])
            env._step_count = self._in_step_count
        else:
            env.restore_checkpoint_state(
                self._in_state, {"step_count": self._in_step_count}
            )

    def _allocate_static_buffers(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
    ) -> None:
        env: Any = trainer.env
        device = trainer.algorithm.device
        B = int(env.num_envs)
        obs_dim = int(env.single_observation_space.shape[-1])

        raw_tensors, raw_meta = env.capture_checkpoint_state()
        self._in_state = tuple(t.detach().clone() for t in raw_tensors)
        self._out_state = tuple(t.detach().clone() for t in raw_tensors)
        self._in_step_count = raw_meta["step_count"].detach().clone()
        self._out_step_count = raw_meta["step_count"].detach().clone()
        self._out_obs = torch.empty((B, obs_dim), dtype=torch.float32, device=device)

        if trainer.observation_normalizer is not None:
            self._g_obs_mean = torch.zeros(obs_dim, dtype=torch.float32, device=device)
            self._g_obs_denom = torch.ones(obs_dim, dtype=torch.float32, device=device)
            self._g_obs_mask = torch.ones(obs_dim, dtype=torch.bool, device=device)
            self._refresh_normalizer_buffers(trainer)
        else:
            self._g_obs_mean = None
            self._g_obs_denom = None
            self._g_obs_mask = None

        if trainer.cfg.clip_actions_to_space:
            action_space = env.single_action_space
            self._g_action_low = torch.as_tensor(
                action_space.low, dtype=torch.float32, device=device
            )
            self._g_action_high = torch.as_tensor(
                action_space.high, dtype=torch.float32, device=device
            )
        else:
            self._g_action_low = None
            self._g_action_high = None

        self._g_obs_raw_buf = torch.empty(
            (horizon, B, obs_dim), dtype=torch.float32, device=device
        )
        self._g_critic_in_buf = torch.empty(
            (horizon, B, obs_dim), dtype=torch.float32, device=device
        )
        self._g_critic_succ_buf = torch.empty(
            (horizon, B, obs_dim), dtype=torch.float32, device=device
        )
        self._g_rew_buf = torch.empty((horizon, B), dtype=torch.float32, device=device)
        self._g_cont_buf = torch.empty((horizon, B), dtype=torch.float32, device=device)
        self._g_done_buf = torch.empty((horizon, B), dtype=torch.bool, device=device)
        self._g_critic_w_buf = torch.empty(
            (horizon, B), dtype=torch.float32, device=device
        )

        self._g_loss = torch.zeros((), dtype=torch.float32, device=device)
        self._g_obj = torch.zeros((), dtype=torch.float32, device=device)
        self._g_ent = torch.zeros((), dtype=torch.float32, device=device)
        self._g_metrics_pack = torch.zeros(10, dtype=torch.float32, device=device)
        self._g_critic_metrics_pack = torch.zeros(5, dtype=torch.float32, device=device)

        self._grad_stats = (
            BatchedGradientNormStats(device)
            if trainer.cfg.action_adjoint_max_norm > 0.0
            or trainer.cfg.action_adjoint_clip_quantile > 0.0
            else None
        )
        self._has_valid_mask = False

    def _zero_captured_grads_inplace(self) -> None:
        if self._captured_grad_bufs:
            torch._foreach_zero_(self._captured_grad_bufs)

    def _zero_grad_stats_inplace(self) -> None:
        stats = self._grad_stats
        if stats is None:
            return
        stats.norm_sum.zero_()
        stats.norm_max.zero_()
        stats.finite_rows.zero_()
        stats.rows.zero_()
        stats.clipped_rows.zero_()
        stats.nonfinite_rows.zero_()

    def _rollout_and_backward(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
        *,
        zero_grads_inplace: bool,
    ) -> None:
        """Graph-capturable ``H``-step SHAC/APG forward + frozen bootstrap + backward."""
        env: Any = trainer.env
        policy = trainer.policy
        algo = trainer.algorithm
        is_ac = isinstance(algo, APGActorCritic)
        gamma = float(algo.cfg.gamma)
        ent_coef = float(algo.cfg.ent_coef)
        deterministic = bool(trainer.cfg.deterministic_actions)
        clip_actions = bool(trainer.cfg.clip_actions_to_space)
        adjoint_max_norm = float(trainer.cfg.action_adjoint_max_norm)
        adjoint_quantile = float(trainer.cfg.action_adjoint_clip_quantile)
        use_separate_critic_obs = bool(
            getattr(policy, "uses_separate_critic_obs", False)
        )

        assert self._in_step_count is not None
        assert self._out_step_count is not None
        assert self._out_obs is not None
        assert self._g_obs_raw_buf is not None
        assert self._g_critic_in_buf is not None
        assert self._g_critic_succ_buf is not None
        assert self._g_rew_buf is not None
        assert self._g_cont_buf is not None
        assert self._g_done_buf is not None
        assert self._g_critic_w_buf is not None
        assert self._g_loss is not None
        assert self._g_obj is not None
        assert self._g_ent is not None

        if zero_grads_inplace:
            self._zero_captured_grads_inplace()
        self._zero_grad_stats_inplace()

        state_in = tuple(t.clone() for t in self._in_state)
        obs = env.restore_checkpoint_state(
            state_in, {"step_count": self._in_step_count}
        )

        B = int(env.num_envs)
        device = algo.device
        ones = torch.ones(B, dtype=torch.float32, device=device)
        zeros = torch.zeros(B, dtype=torch.float32, device=device)

        rewards_list: list[torch.Tensor] = []
        cont_list: list[torch.Tensor] = []
        done_list: list[torch.Tensor] = []
        valid_list: list[torch.Tensor | None] = []
        succ_norm_list: list[torch.Tensor] = []
        ent_list: list[torch.Tensor | None] = []

        stats = self._grad_stats
        for t in range(horizon):
            obs_raw = obs
            obs_norm = self._normalize_obs_static(obs_raw)
            self._g_obs_raw_buf[t].copy_(obs_raw.detach())
            self._g_critic_in_buf[t].copy_(
                obs_raw.detach() if use_separate_critic_obs else obs_norm.detach()
            )

            action, step_ent = _actor_action_and_entropy(
                policy,
                obs_norm,
                deterministic=deterministic,
                compute_entropy=True,
            )
            if clip_actions:
                assert (
                    self._g_action_low is not None and self._g_action_high is not None
                )
                action = torch.maximum(
                    torch.minimum(action, self._g_action_high),
                    self._g_action_low,
                )
            if (
                adjoint_max_norm > 0.0 or adjoint_quantile > 0.0
            ) and action.requires_grad:
                action.register_hook(
                    lambda grad, max_n=adjoint_max_norm, st=stats, q=adjoint_quantile: clip_batched_gradient_norm(
                        grad, max_n, st, quantile=q
                    )
                )

            next_obs, rew, term, trunc, info = env.step(action)
            done = term | trunc

            term_obs = info.get("terminal_observation")
            if term_obs is not None:
                succ_raw = torch.where(done.unsqueeze(-1), term_obs, next_obs)
            else:
                succ_raw = next_obs
            succ_critic = (
                succ_raw
                if use_separate_critic_obs
                else self._normalize_obs_static(succ_raw)
            )

            soft = info.get("continuation")
            valid_t = info.get("valid")
            next_valid_t = info.get("next_valid")
            if valid_t is not None:
                self._has_valid_mask = True

            not_term = (~term).to(rew.dtype)
            cont_t = not_term if soft is None else soft.to(rew.dtype) * not_term
            if next_valid_t is not None:
                nv_f = next_valid_t.to(rew.dtype).detach()
                cont_t = cont_t * nv_f
                rew_eff = rew * nv_f
            else:
                rew_eff = rew

            self._g_critic_succ_buf[t].copy_(succ_critic.detach())
            self._g_rew_buf[t].copy_(rew_eff.detach())
            self._g_cont_buf[t].copy_(cont_t.detach())
            self._g_done_buf[t].copy_(done.detach())

            rewards_list.append(rew_eff)
            cont_list.append(cont_t)
            done_list.append(done)
            valid_list.append(
                None if valid_t is None else valid_t.to(rew.dtype).detach()
            )
            succ_norm_list.append(succ_critic)
            ent_list.append(step_ent)
            obs = next_obs

        # Evaluate frozen critic values in ONE batched forward pass (zero dynamic indexing).
        if is_ac:
            succ_stacked = torch.stack(succ_norm_list, dim=0)
            all_vals = _eval_bootstrap_value(
                algo, policy, succ_stacked.reshape(horizon * B, -1)
            ).reshape(horizon, B)
        else:
            all_vals = None

        returns = torch.zeros_like(ones)
        entropy_accum = torch.zeros_like(ones)
        weight = ones
        discount = ones

        for t in range(horizon):
            vt = valid_list[t]
            if vt is not None:
                weight = weight * vt
            self._g_critic_w_buf[t].copy_(weight.detach())

            returns = returns + discount * weight * rewards_list[t]
            step_ent = ent_list[t]
            if step_ent is not None:
                if ent_coef != 0.0:
                    entropy_accum = entropy_accum + discount * weight * step_ent
                else:
                    entropy_accum = (
                        entropy_accum + discount * weight * step_ent.detach()
                    )

            if is_ac:
                assert all_vals is not None
                if t + 1 < horizon:
                    boot_val = torch.where(done_list[t], all_vals[t], zeros)
                else:
                    boot_val = all_vals[t]
                returns = returns + discount * gamma * weight * cont_list[t] * boot_val
                weight = weight * cont_list[t]
                discount = discount * gamma
                weight = torch.where(done_list[t], ones, weight)
                discount = torch.where(done_list[t], ones, discount)
            else:
                discount = torch.where(done_list[t], ones, discount * gamma)

        divisor = float(horizon) if (is_ac and bool(algo.cfg.normalize_return)) else 1.0
        objective = returns.mean() / divisor
        entropy_mean = entropy_accum.mean() / divisor
        if ent_coef != 0.0:
            loss = -objective - ent_coef * entropy_mean
        else:
            loss = -objective

        self._g_loss.copy_(loss.detach())
        self._g_obj.copy_(objective.detach())
        self._g_ent.copy_(entropy_mean.detach())

        loss.backward()

        end_tensors, end_meta = env.capture_checkpoint_state()
        for dst, src in zip(self._out_state, end_tensors, strict=True):
            dst.copy_(src.detach())
        self._out_step_count.copy_(end_meta["step_count"])
        self._out_obs.copy_(obs.detach())

    def _capture_critic_graph(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
        stream: torch.cuda.Stream,
    ) -> None:
        """Capture TD(lambda) targets + critic epoch/minibatch Adam loop into a CUDA Graph."""
        self._critic_graph = None
        algo = trainer.algorithm
        if not (
            self.capture_critic_update
            and isinstance(algo, APGActorCritic)
            and not self._has_valid_mask
            and not algo.cfg.update_critic_normalization
            and isinstance(algo.critic_optimizer, torch.optim.Adam)
        ):
            return

        policy = trainer.policy
        device = algo.device
        B = int(trainer.env.num_envs)
        N = horizon * B
        n_mb = min(int(algo.cfg.critic_minibatches), max(N, 1))
        n_epochs = int(algo.cfg.critic_epochs)
        if N < n_mb or n_epochs <= 0:
            return

        assert self._g_critic_in_buf is not None
        assert self._g_critic_succ_buf is not None
        assert self._g_rew_buf is not None
        assert self._g_cont_buf is not None
        assert self._g_done_buf is not None
        assert self._g_critic_metrics_pack is not None

        obs_dim = int(self._g_critic_in_buf.shape[-1])
        slices = _tensor_split_slices(N, n_mb)
        critic_params = algo._critic_parameters
        max_gn = float(algo.cfg.critic_max_grad_norm)
        gamma = float(algo.cfg.gamma)
        gae_lambda = float(algo.cfg.gae_lambda)
        opt = algo.critic_optimizer

        # Back up critic parameters so warmup does not perturb initial weights.
        param_backups = tuple(p.detach().clone() for p in critic_params)
        had_opt_state = len(opt.state) > 0
        state_backups: dict[nn.Parameter, dict[str, torch.Tensor]] = {}
        if had_opt_state:
            for p, st in opt.state.items():
                state_backups[p] = {
                    k: v.detach().clone()
                    for k, v in st.items()
                    if isinstance(v, torch.Tensor)
                }

        # Convert critic optimizer param groups to capturable mode with 0-D CUDA lr tensors.
        lr_tensors: list[torch.Tensor] = []
        for group in opt.param_groups:
            cur_lr = group["lr"]
            if isinstance(cur_lr, torch.Tensor) and cur_lr.is_cuda and cur_lr.ndim == 0:
                lr_t = cur_lr.to(dtype=torch.float32)
            else:
                lr_t = torch.tensor(float(cur_lr), dtype=torch.float32, device=device)
            group["capturable"] = True
            group["lr"] = lr_t
            lr_tensors.append(lr_t)
        for st in opt.state.values():
            if (
                "step" in st
                and isinstance(st["step"], torch.Tensor)
                and not st["step"].is_cuda
            ):
                st["step"] = st["step"].to(device)
        self._g_critic_lrs = tuple(lr_tensors)

        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        default_gen = torch.cuda.default_generators[dev_idx]
        saved_gen_state = default_gen.get_state().clone()

        zero_scalar = torch.zeros((), dtype=torch.float32, device=device)
        inputs_flat = self._g_critic_in_buf.reshape(N, obs_dim)
        succ_flat = self._g_critic_succ_buf.reshape(N, obs_dim)
        rew_hb = self._g_rew_buf
        cont_hb = self._g_cont_buf
        done_hb = self._g_done_buf
        pack = self._g_critic_metrics_pack

        def _critic_body(
            grad_bufs: tuple[torch.Tensor, ...] | None,
            zero_bufs: tuple[torch.Tensor, ...] | None,
        ) -> None:
            with torch.no_grad():
                # Frozen-critic target computation (matches APGActorCritic.finish_update).
                next_vals = _eval_bootstrap_value(algo, policy, succ_flat).reshape(
                    horizon, B
                )
                targets_flat = differentiable_lambda_returns(
                    rew_hb,
                    next_vals,
                    cont_hb,
                    done_hb,
                    gamma=gamma,
                    gae_lambda=gae_lambda,
                ).reshape(-1)
                targets_finite = torch.isfinite(targets_flat).all()
                safe_targets = torch.where(
                    targets_finite, targets_flat, torch.zeros_like(targets_flat)
                )

            loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            norm_sum = torch.zeros((), dtype=torch.float32, device=device)
            upd_cnt = torch.zeros((), dtype=torch.float32, device=device)
            skip_cnt = torch.zeros((), dtype=torch.float32, device=device)

            for _ in range(n_epochs):
                perm = torch.randperm(N, device=device)
                for sl in slices:
                    b_idx = perm[sl]
                    preds = _eval_critic_value(policy, inputs_flat[b_idx])
                    loss = (preds - safe_targets[b_idx]).square().mean()
                    if grad_bufs is not None:
                        torch._foreach_zero_(grad_bufs)
                    else:
                        for p in critic_params:
                            if p.grad is not None:
                                p.grad.zero_()
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(critic_params, max_gn)
                    valid = targets_finite & torch.isfinite(loss) & torch.isfinite(norm)
                    if grad_bufs is not None and zero_bufs is not None:
                        for gbuf, zbuf in zip(grad_bufs, zero_bufs, strict=True):
                            torch.where(valid, gbuf, zbuf, out=gbuf)
                    else:
                        for p in critic_params:
                            if p.grad is not None:
                                torch.where(
                                    valid,
                                    p.grad,
                                    torch.zeros_like(p.grad),
                                    out=p.grad,
                                )
                    opt.step()
                    loss_sum = loss_sum + torch.where(valid, loss.detach(), zero_scalar)
                    norm_sum = norm_sum + torch.where(valid, norm.detach(), zero_scalar)
                    upd_cnt = upd_cnt + valid.to(torch.float32)
                    skip_cnt = skip_cnt + (~valid).to(torch.float32)

            pack[0].copy_(loss_sum)
            pack[1].copy_(norm_sum)
            pack[2].copy_(upd_cnt)
            pack[3].copy_(skip_cnt)
            pack[4].copy_(targets_flat.mean())

        # Warmup pass: materialize critic p.grad buffers and Adam CUDA state tensors.
        opt.zero_grad(set_to_none=True)
        _critic_body(None, None)

        self._critic_grad_params = tuple(p for p in critic_params if p.grad is not None)
        self._critic_grad_bufs = tuple(
            p.grad for p in self._critic_grad_params  # type: ignore[misc]
        )
        self._critic_zero_bufs = tuple(
            torch.zeros_like(buf) for buf in self._critic_grad_bufs
        )
        if self._critic_grad_bufs:
            torch._foreach_zero_(self._critic_grad_bufs)

        # Restore exact pre-warmup critic weights and optimizer states IN-PLACE.
        with torch.no_grad():
            for p, bkp in zip(critic_params, param_backups, strict=True):
                p.copy_(bkp)
            for p, st in opt.state.items():
                if p in state_backups:
                    for k, bkp_t in state_backups[p].items():
                        if k in st and isinstance(st[k], torch.Tensor):
                            st[k].copy_(bkp_t)
                else:
                    for v in st.values():
                        if isinstance(v, torch.Tensor):
                            v.zero_()

        stream.synchronize()
        default_gen.set_state(saved_gen_state)

        cgraph = torch.cuda.CUDAGraph()
        if hasattr(cgraph, "register_generator_state"):
            cgraph.register_generator_state(default_gen)
        with torch.cuda.graph(cgraph, stream=stream):
            _critic_body(self._critic_grad_bufs, self._critic_zero_bufs)
        self._critic_graph = cgraph

    def _capture_graph(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
    ) -> None:
        env: Any = trainer.env
        algo = trainer.algorithm
        device = algo.device
        stream = self._resolve_stream(env, device)
        self._stream = stream

        self._actor_params = tuple(algo._optimization_parameters())
        self._allocate_static_buffers(trainer, horizon)
        self._const_tensor_cache.clear()

        generators = _collect_cuda_generators(env, device)
        saved_rng_states = [(g, g.get_state().clone()) for g in generators]

        prev_graph_mode = getattr(env, "graph_capture_mode", False)
        has_graph_mode_attr = hasattr(env, "graph_capture_mode")

        # Optional fused single-launch Warp FK active ONLY during warmup + capture
        # (env.fk.forward is restored in finally:, while the captured graph keeps
        # the fused Warp FK kernel nodes permanently).
        orig_fk_forward = None
        fk_obj = getattr(env, "fk", None)
        self._warp_fk_meta = None
        if (
            self.use_fused_warp_fk
            and fk_obj is not None
            and self._warp_stream is not None
        ):
            meta = _build_warp_fk_meta(fk_obj, stream, self._warp_stream)
            if meta is not None:
                self._warp_fk_meta = meta
                orig_fk_forward = fk_obj.forward

                def _warp_fk_forward(
                    qpos: torch.Tensor,
                    _meta: dict[str, Any] = meta,
                    _orig: Any = orig_fk_forward,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    if qpos.is_cuda and qpos.dtype == torch.float32:
                        return _WarpFKFn.apply(qpos, _meta)
                    return _orig(qpos)

                fk_obj.forward = _warp_fk_forward

        caller_stream = torch.cuda.current_stream(device)
        if caller_stream != stream:
            stream.wait_stream(caller_stream)

        try:
            if has_graph_mode_attr:
                env.graph_capture_mode = True
            trainer.policy.train()

            with (
                torch.cuda.stream(stream),
                algo.rollout_context(),
                _constant_tensor_cache_guard(self._const_tensor_cache),
                _GraphSafeIndexMode(),
            ):
                # Warmup passes: JIT-compile Warp forward/backward/FK kernels,
                # set adjoint._warmed_up=True, populate caching allocator,
                # and materialize all active actor p.grad buffers.
                algo.optimizer.zero_grad(set_to_none=True)
                for w_idx in range(self.warmup_steps):
                    if w_idx > 0:
                        for p in self._actor_params:
                            if p.grad is not None:
                                p.grad.zero_()
                    self._rollout_and_backward(
                        trainer,
                        horizon,
                        zero_grads_inplace=False,
                    )

                self._captured_grad_params = tuple(
                    p for p in self._actor_params if p.grad is not None
                )
                self._captured_grad_bufs = tuple(
                    p.grad for p in self._captured_grad_params  # type: ignore[misc]
                )
                self._zero_captured_grads_inplace()

                # Restore pre-warmup RNG states before graph capture.
                stream.synchronize()
                for g, st in saved_rng_states:
                    g.set_state(st)

                graph = torch.cuda.CUDAGraph()
                if hasattr(graph, "register_generator_state"):
                    for g in generators:
                        graph.register_generator_state(g)

                with torch.cuda.graph(graph, stream=stream):
                    self._rollout_and_backward(
                        trainer,
                        horizon,
                        zero_grads_inplace=True,
                    )
                self._graph = graph

            # Capture critic TD(lambda) + Adam regression graph while critic params
            # have requires_grad=True (outside algo.rollout_context()).
            with torch.cuda.stream(stream):
                self._capture_critic_graph(trainer, horizon, stream)
                # Rebind env to untouched pre-update _in_state so update #1 replays from S_0.
                self._bind_env_to_static_state(env)
        finally:
            if orig_fk_forward is not None and fk_obj is not None:
                fk_obj.forward = orig_fk_forward
            if has_graph_mode_attr:
                env.graph_capture_mode = prev_graph_mode
            if caller_stream != stream:
                caller_stream.wait_stream(stream)

        self._captured_key = self._capture_key(trainer, horizon)

    def _ensure_grad_bindings(self) -> None:
        """Guarantee every captured actor parameter points to its static grad buffer."""
        for p, buf in zip(
            self._captured_grad_params, self._captured_grad_bufs, strict=True
        ):
            if p.grad is not buf:
                p.grad = buf

    def _ensure_critic_graph_bindings(self, algo: APGActorCritic) -> None:
        """Keep critic static grad buffers and live 0-D CUDA lr tensors synchronized."""
        for p, buf in zip(
            self._critic_grad_params, self._critic_grad_bufs, strict=True
        ):
            if p.grad is not buf:
                p.grad = buf
        for group, lr_t in zip(
            algo.critic_optimizer.param_groups, self._g_critic_lrs, strict=True
        ):
            cur_lr = group["lr"]
            if cur_lr is not lr_t:
                lr_t.fill_(float(cur_lr))
                group["lr"] = lr_t

    def _run_critic_update(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
    ) -> dict[str, float]:
        """Run critic regression via captured CUDA Graph (or exact eager fallback)."""
        algo = trainer.algorithm
        assert isinstance(algo, APGActorCritic)
        if self._critic_graph is None or self._g_critic_metrics_pack is None:
            algo.sync_critic_learning_rate()
            metrics = self._run_critic_update_eager(trainer, horizon)
            algo.update_target_critic()
            return metrics
        if self._critic_graph is not None and self._g_critic_metrics_pack is not None:
            critic_started = time.perf_counter()
            self._ensure_critic_graph_bindings(algo)
            algo.sync_critic_learning_rate()
            self._critic_graph.replay()
            algo.update_target_critic()
            loss_sum, norm_sum, upd_cnt, skip_cnt, target_mean = (
                self._g_critic_metrics_pack.tolist()
            )
            if skip_cnt > 0.0 and not algo.cfg.skip_nonfinite_updates:
                raise FloatingPointError(
                    "APGActorCritic produced non-finite critic gradients."
                )
            updates = max(int(round(upd_cnt)), 1)
            return {
                "critic_loss": float(loss_sum) / updates,
                "critic_grad_norm": float(norm_sum) / updates,
                "critic_updates": float(upd_cnt),
                "critic_skipped_updates": float(skip_cnt),
                "critic_target_mean": float(target_mean),
                "critic_weight_mean": 1.0,
                "critic_seconds": time.perf_counter() - critic_started,
            }

        return self._run_critic_update_eager(trainer, horizon)

    def _run_critic_update_eager(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
    ) -> dict[str, float]:
        """Exact eager APGActorCritic TD(lambda) critic regression fallback."""
        algo = trainer.algorithm
        assert isinstance(algo, APGActorCritic)
        policy = trainer.policy
        device = algo.device
        critic_started = time.perf_counter()

        assert self._g_critic_in_buf is not None
        assert self._g_critic_succ_buf is not None
        assert self._g_rew_buf is not None
        assert self._g_cont_buf is not None
        assert self._g_done_buf is not None
        assert self._g_critic_w_buf is not None

        B = int(trainer.env.num_envs)
        N = horizon * B
        obs_dim = int(self._g_critic_in_buf.shape[-1])
        inputs_hb = self._g_critic_in_buf
        succ_hb = self._g_critic_succ_buf
        rew_hb = self._g_rew_buf
        cont_hb = self._g_cont_buf
        done_hb = self._g_done_buf
        weights_hb = self._g_critic_w_buf

        if algo.cfg.update_critic_normalization:
            active_hb = weights_hb > 0
            missing = torch.ones_like(done_hb)
            missing[:-1] = done_hb[:-1] | ~active_hb[1:]
            bootstrap = active_hb & (cont_hb > 0) & missing
            samples = torch.cat((inputs_hb[active_hb], succ_hb[bootstrap]), dim=0)
            if samples.shape[0] > 0:
                policy.update_critic_normalization(samples)

        with torch.no_grad(), algo._frozen_critic():
            next_values = _eval_bootstrap_value(
                algo, policy, succ_hb.reshape(N, obs_dim)
            ).reshape(horizon, B)
            targets_flat = differentiable_lambda_returns(
                rew_hb,
                next_values,
                cont_hb,
                done_hb,
                gamma=algo.cfg.gamma,
                gae_lambda=algo.cfg.gae_lambda,
            ).reshape(-1)

        inputs_flat = inputs_hb.reshape(N, obs_dim)
        weights_flat = weights_hb.reshape(-1)
        target_mean_t = targets_flat.mean()
        weight_mean_t = weights_flat.mean()

        if self._has_valid_mask:
            active = weights_flat > 0
            inputs_flat = inputs_flat[active]
            targets_flat = targets_flat[active]
            weights_flat = weights_flat[active]
            n_active = int(inputs_flat.shape[0])
        else:
            n_active = N

        totals = inputs_flat.new_zeros(3)
        updates = 0
        critic_params = algo._critic_parameters
        max_gn = float(algo.cfg.critic_max_grad_norm)
        n_epochs = algo.cfg.critic_epochs if n_active > 0 else 0
        n_mb = min(algo.cfg.critic_minibatches, max(n_active, 1))

        if n_epochs > 0 and bool(torch.isfinite(targets_flat).all()):
            for _ in range(n_epochs):
                indices = torch.randperm(n_active, device=device)
                for batch in indices.tensor_split(n_mb):
                    preds = _eval_critic_value(policy, inputs_flat[batch])
                    diff_sq = (preds - targets_flat[batch]).square()
                    if self._has_valid_mask:
                        wb = weights_flat[batch]
                        loss = (diff_sq * wb).sum() / wb.sum().clamp_min(1.0)
                    else:
                        loss = diff_sq.mean()
                    algo.critic_optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(critic_params, max_gn)
                    if bool(torch.isfinite(loss) & torch.isfinite(norm)):
                        algo.critic_optimizer.step()
                        totals[0] += loss.detach()
                        totals[1] += norm.detach()
                        updates += 1
                    else:
                        algo.critic_optimizer.zero_grad(set_to_none=True)
                        totals[2] += 1
                        if not algo.cfg.skip_nonfinite_updates:
                            raise FloatingPointError(
                                "APGActorCritic produced non-finite critic gradients."
                            )

        t_vals = torch.stack(
            (totals[0], totals[1], totals[2], target_mean_t, weight_mean_t)
        ).tolist()
        return {
            "critic_loss": float(t_vals[0]) / max(updates, 1),
            "critic_grad_norm": float(t_vals[1]) / max(updates, 1),
            "critic_updates": float(updates),
            "critic_skipped_updates": float(t_vals[2]),
            "critic_target_mean": float(t_vals[3]),
            "critic_weight_mean": float(t_vals[4]),
            "critic_seconds": time.perf_counter() - critic_started,
        }

    def _update_episode_trackers(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
    ) -> None:
        assert self._g_rew_buf is not None and self._g_done_buf is not None
        for t in range(horizon):
            trainer._episode_return += self._g_rew_buf[t]
            trainer._episode_length += 1
            done_indices = torch.nonzero(self._g_done_buf[t], as_tuple=False).squeeze(
                -1
            )
            if done_indices.numel() == 0:
                continue
            trainer.ret_window.extend(
                float(v) for v in trainer._episode_return[done_indices].cpu().tolist()
            )
            trainer.len_window.extend(
                float(v) for v in trainer._episode_length[done_indices].cpu().tolist()
            )
            trainer._episode_return[done_indices] = 0.0
            trainer._episode_length[done_indices] = 0

    def run_update(
        self,
        trainer: DifferentiableTrainer,
        *,
        update_steps: int | None = None,
    ) -> tuple[int, dict[str, float]]:
        steps = trainer.update_horizon if update_steps is None else int(update_steps)
        if steps <= 0:
            raise ValueError("num_steps must be positive.")

        segment_length = int(trainer.cfg.segment_length)
        if steps != segment_length:
            return self._eager_fallback.run_update(trainer, update_steps=steps)

        if trainer.collector._observation is None:
            trainer.collector.reset(seed=trainer.cfg.rollout_seed)

        env: Any = trainer.env
        algo = trainer.algorithm
        device = algo.device
        if isinstance(algo, APGActorCritic):
            algo.sync_target_critic()
        key = self._capture_key(trainer, segment_length)

        prev_graph_mode = getattr(env, "graph_capture_mode", False)
        has_graph_mode_attr = hasattr(env, "graph_capture_mode")

        try:
            if self._captured_key != key or self._graph is None:
                self._capture_graph(trainer, segment_length)

            assert self._stream is not None
            assert self._graph is not None
            assert self._in_step_count is not None
            assert self._out_step_count is not None
            assert self._out_obs is not None
            assert self._g_obs_raw_buf is not None
            assert self._g_loss is not None
            assert self._g_obj is not None
            assert self._g_ent is not None
            assert self._g_metrics_pack is not None

            stream = self._stream
            caller_stream = torch.cuda.current_stream(device)
            if caller_stream != stream:
                stream.wait_stream(caller_stream)

            with torch.cuda.stream(stream):
                # 1. Refresh static normalizer stats and ensure input state + grad bindings.
                self._refresh_normalizer_buffers(trainer)
                self._sync_env_into_input_buffers(env)
                self._ensure_grad_bindings()

                # 2. Replay the entire H-step forward + bootstrap + backward CUDA Graph!
                self._graph.replay()

                # 3. Advance static state buffers (_out -> _in) and rebind env.
                for dst, src in zip(self._in_state, self._out_state, strict=True):
                    dst.copy_(src)
                self._in_step_count.copy_(self._out_step_count)
                self._bind_env_to_static_state(env)
                trainer.collector._observation = self._out_obs

                # 4. Clip actor gradients & perform single packed finite check.
                if self._captured_grad_params:
                    grad_norm_t = torch.nn.utils.clip_grad_norm_(
                        self._captured_grad_params, algo.cfg.max_grad_norm
                    )
                else:
                    grad_norm_t = torch.zeros((), dtype=torch.float32, device=device)

                self._g_metrics_pack[0].copy_(self._g_loss)
                self._g_metrics_pack[1].copy_(self._g_obj)
                self._g_metrics_pack[2].copy_(self._g_ent)
                self._g_metrics_pack[3].copy_(grad_norm_t)
                if self._grad_stats is not None:
                    self._g_metrics_pack[4].copy_(self._grad_stats.norm_sum)
                    self._g_metrics_pack[5].copy_(self._grad_stats.norm_max)
                    self._g_metrics_pack[6].copy_(self._grad_stats.finite_rows)
                    self._g_metrics_pack[7].copy_(self._grad_stats.rows)
                    self._g_metrics_pack[8].copy_(self._grad_stats.clipped_rows)
                    self._g_metrics_pack[9].copy_(self._grad_stats.nonfinite_rows)
                    packed_vals = self._g_metrics_pack.tolist()
                    loss_val, obj_val, ent_val, grad_norm_val = packed_vals[:4]
                    (
                        gs_norm_sum,
                        gs_norm_max,
                        gs_finite_rows,
                        gs_rows,
                        gs_clipped_rows,
                        gs_nonfinite_rows,
                    ) = packed_vals[4:10]
                else:
                    loss_val, obj_val, ent_val, grad_norm_val = self._g_metrics_pack[
                        :4
                    ].tolist()

                loss_finite = math.isfinite(loss_val)
                grad_finite = math.isfinite(grad_norm_val)
                max_before = float(algo.cfg.max_grad_norm_before_clip)
                excessive_grad = (not grad_finite) or (
                    max_before > 0.0 and grad_norm_val > max_before
                )

                skipped_update = 0.0
                skipped_excessive = 0.0
                if not loss_finite:
                    self._zero_captured_grads_inplace()
                    skipped_update = 1.0
                    if not algo.cfg.skip_nonfinite_updates:
                        raise FloatingPointError(
                            "CUDAGraphTruncatedBPTTStrategy produced a non-finite loss."
                        )
                elif excessive_grad:
                    self._zero_captured_grads_inplace()
                    skipped_update = 1.0
                    skipped_excessive = 1.0
                    if not algo.cfg.skip_nonfinite_updates:
                        raise FloatingPointError(
                            "CUDAGraphTruncatedBPTTStrategy produced non-finite or excessive actor gradients."
                        )
                else:
                    algo._after_gradient_clip()
                    algo.optimizer.step()
                    algo._step_scheduler()

                # 5. Update observation normalizer on detached raw rollout observations.
                if trainer.observation_normalizer is not None and skipped_update == 0.0:
                    obs_flat = self._g_obs_raw_buf.reshape(
                        -1, self._g_obs_raw_buf.shape[-1]
                    )
                    if bool(torch.isfinite(obs_flat).all()):
                        trainer.observation_normalizer.update(obs_flat)

                if self.track_episode_stats:
                    self._update_episode_trackers(trainer, segment_length)

                # 6. Build metrics & run critic regression (for APGActorCritic).
                metrics: dict[str, float] = {
                    "loss": float(loss_val),
                    "objective": float(obj_val),
                    "entropy": float(ent_val),
                    "grad_norm": float(grad_norm_val),
                    "skipped_update": float(skipped_update),
                    "skipped_excessive_gradient": float(skipped_excessive),
                    "learning_rate": float(algo.current_learning_rate()),
                    "bptt_current_segment_length": float(segment_length),
                    "cuda_graph_replayed": 1.0,
                }
                if self._grad_stats is not None:
                    metrics.update(
                        {
                            "action_adjoint_preclip_mean_norm": (
                                gs_norm_sum / gs_finite_rows
                                if gs_finite_rows > 0.0
                                else 0.0
                            ),
                            "action_adjoint_preclip_max_norm": float(gs_norm_max),
                            "action_adjoint_clipped_fraction": (
                                gs_clipped_rows / gs_rows if gs_rows > 0.0 else 0.0
                            ),
                            "action_adjoint_nonfinite_fraction": (
                                gs_nonfinite_rows / gs_rows if gs_rows > 0.0 else 0.0
                            ),
                        }
                    )

                if isinstance(algo, APGActorCritic):
                    if skipped_update == 0.0:
                        metrics.update(self._run_critic_update(trainer, segment_length))
                    else:
                        metrics["critic_seconds"] = 0.0

            if caller_stream != stream:
                caller_stream.wait_stream(stream)
            return segment_length, metrics
        finally:
            if has_graph_mode_attr:
                env.graph_capture_mode = prev_graph_mode


register_bptt_strategy(
    "cuda_graph_shac",
    CUDAGraphTruncatedBPTTStrategy,
    aliases=("cg_shac",),
    override=True,
)
