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

"""Fused, link-major propagation and analytical pullback for revolute trees.

Each depth is a separate launch on Torch's current stream. One thread owns
each (parent, batch) pair in reverse, gathering consecutive child adjoints
without atomics. CUDA also packs joint rotations and rates in link order.
"""

from __future__ import annotations

from itertools import accumulate
from typing import Any

import torch
import warp as wp

from ..tree import _MIN_FUSED_BATCH, LinkKinematics, TreeKinematics

__all__ = ["WarpTree"]

# CUDA's small batched GEMMs can switch rounding for a short final group.
# A prefix aligned to the grid limit has no remainder at any link width.
_GEMM_GROUP = (1 << 16) - 1

# Keep rounding boundaries between eager Torch ops. Small CUDA bmm contracts
# the middle term for NN, both additions for TN and neither for NT. Preserve
# those distinctions in the forward product and its two pullbacks. The
# three-element CUDA reduction for the speed gradient sums lanes 0, 2, 1.
wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.func_native(snippet="""
#ifdef __CUDA_ARCH__
    return __fmaf_rn(a, b, c);
#else
    return a*b + c;
#endif
""")
def _mac(a: float, b: float, c: float) -> float: ...


@wp.func_native(snippet="return fmaf(a,b,c);")
def _cmac(a: float, b: float, c: float) -> float: ...


@wp.func
def _cross(x: wp.vec3, y: wp.vec3) -> wp.vec3:
    return wp.vec3(
        _cmac(x[1], y[2], -x[2] * y[1]),
        _cmac(x[2], y[0], -x[0] * y[2]),
        _cmac(x[0], y[1], -x[1] * y[0]),
    )


@wp.func
def _apply(a: wp.mat33, b: wp.vec3) -> wp.vec3:
    out = wp.vec3()
    for i in range(3):
        out[i] = _mac(a[i, 1], b[1], a[i, 0] * b[0]) + a[i, 2] * b[2]
    return out


@wp.func
def _product(a: wp.mat33, b: wp.mat33) -> wp.mat33:
    out = wp.mat33()
    for i in range(3):
        for j in range(3):
            out[i, j] = _mac(a[i, 1], b[1, j], a[i, 0] * b[0, j]) + a[i, 2] * b[2, j]
    return out


@wp.func
def _tn_product(a: wp.mat33, b: wp.mat33) -> wp.mat33:
    out = wp.mat33()
    for i in range(3):
        for j in range(3):
            out[i, j] = _mac(
                a[i, 2], b[2, j], _mac(a[i, 1], b[1, j], a[i, 0] * b[0, j])
            )
    return out


@wp.func
def _nt_product(a: wp.mat33, b: wp.mat33) -> wp.mat33:
    out = wp.mat33()
    for i in range(3):
        for j in range(3):
            out[i, j] = (a[i, 0] * b[0, j] + a[i, 1] * b[1, j]) + a[i, 2] * b[2, j]
    return out


@wp.func_native(snippet="""
#ifdef __CUDA_ARCH__
    return (a+c)+b;
#else
    return (a+b)+c;
#endif
""")
def _reduce(a: float, b: float, c: float) -> float: ...


@wp.kernel
def _forward(
    start: int,
    parents: wp.array(dtype=int),
    offsets: wp.array(dtype=wp.vec3),
    axes: wp.array(dtype=wp.vec3),
    local: wp.array2d(dtype=wp.mat33),
    speed: wp.array2d(dtype=float),
    gyro: wp.array(dtype=wp.vec3),
    root_p: wp.array(dtype=wp.vec3),
    root_r: wp.array(dtype=wp.mat33),
    root_v: wp.array(dtype=wp.vec3),
    p: wp.array2d(dtype=wp.vec3),
    v: wp.array2d(dtype=wp.vec3),
    r: wp.array2d(dtype=wp.mat33),
    w: wp.array2d(dtype=wp.vec3),
):
    i, b = wp.tid()
    link = start + i
    parent = parents[link]
    rate = gyro[b]
    delta = offsets[link]
    axis = axes[link]
    pos = wp.vec3()
    vel = wp.vec3()
    if parent >= 0:
        rate = w[parent, b]
        delta = _apply(r[parent, b], delta)
        axis = _apply(r[parent, b], axis)
        pos = p[parent, b]
        vel = v[parent, b]
    elif root_r:
        pos = root_p[b]
        vel = root_v[b]
        delta = _apply(root_r[b], delta)
        axis = _apply(root_r[b], axis)
    p[link, b] = pos + delta
    v[link, b] = vel + _cross(rate, delta)
    if link < local.shape[0]:
        rot = local[link, b]
        if parent >= 0:
            rot = _product(r[parent, b], rot)
        elif root_r:
            rot = _product(root_r[b], rot)
        r[link, b] = rot
        w[link, b] = rate + axis * speed[link, b]


# The original CUDA index_select backward uses global FP32 atomic adds.
# Match their subnormal handling only at those scatter boundaries, even
# when a parent has one child. Products and the inner sums keep IEEE FP32.
@wp.func_native(snippet="""
#ifdef __CUDA_ARCH__
    float r;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a+b;
#endif
""")
def _scatter_sum(a: float, b: float) -> float: ...


@wp.kernel
def _joints(
    ids: wp.array(dtype=int),
    fixed: wp.array(dtype=wp.mat33),
    skew: wp.array(dtype=wp.mat33),
    squared: wp.array(dtype=wp.mat33),
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    local: wp.array2d(dtype=wp.mat33),
    speed: wp.array2d(dtype=float),
):
    i, b = wp.tid()
    j = ids[i]
    rot = fixed[i]
    dq = float(0.0)
    if j < qpos.shape[1]:
        q = qpos[b, j]
        half_sin = wp.sin(q * 0.5)
        relative = (
            wp.identity(n=3, dtype=float)
            + wp.sin(q) * skew[i]
            + (2.0 * (half_sin * half_sin)) * squared[i]
        )
        rot = _product(rot, relative)
        dq = qvel[b, j]
    local[i, b] = rot
    speed[i, b] = dq


@wp.func
def _sum9(x: wp.mat33) -> float:
    # Torch CUDA reduces a contiguous 3x3 block with eight lanes. The
    # first owns both ends, followed by shuffle offsets 4, 2, 1.
    a = ((x[0, 0] + x[2, 2]) + x[1, 1]) + (x[0, 2] + x[2, 0])
    b = (x[0, 1] + x[1, 2]) + (x[1, 0] + x[2, 1])
    return a + b


@wp.kernel
def _joint_vjp(
    ids: wp.array(dtype=int),
    fixed: wp.array(dtype=wp.mat33),
    skew: wp.array(dtype=wp.mat33),
    squared: wp.array(dtype=wp.mat33),
    qpos: wp.array2d(dtype=float),
    glocal: wp.array2d(dtype=wp.mat33),
    gspeed: wp.array2d(dtype=float),
    gq: wp.array2d(dtype=float),
    gdq: wp.array2d(dtype=float),
):
    i, b = wp.tid()
    j = ids[i]
    if j < qpos.shape[1]:
        if gq:
            q = qpos[b, j]
            grad = _tn_product(wp.transpose(fixed[i]), glocal[i, b])
            ds = _sum9(wp.cw_mul(grad, skew[i]))
            dh = _sum9(wp.cw_mul(grad, squared[i]))
            # Differentiate 2*sin(q/2)^2 in the original FP32 order.
            dq = ((dh * 2.0) * (2.0 * wp.sin(q * 0.5))) * wp.cos(q * 0.5)
            gq[b, j] = _scatter_sum(0.0, ds * wp.cos(q) + dq * 0.5)
        if gdq:
            gdq[b, j] = _scatter_sum(0.0, gspeed[i, b])


@wp.func
def _add3(a: wp.vec3, b: wp.vec3) -> wp.vec3:
    return wp.vec3(
        _scatter_sum(a[0], b[0]), _scatter_sum(a[1], b[1]), _scatter_sum(a[2], b[2])
    )


@wp.func
def _add33(a: wp.mat33, b: wp.mat33) -> wp.mat33:
    out = wp.mat33()
    for i in range(3):
        for j in range(3):
            out[i, j] = _scatter_sum(a[i, j], b[i, j])
    return out


@wp.kernel
def _backward(
    start: int,
    child_ranges: wp.array(dtype=int),
    offsets: wp.array(dtype=wp.vec3),
    axes: wp.array(dtype=wp.vec3),
    local: wp.array2d(dtype=wp.mat33),
    speed: wp.array2d(dtype=float),
    gyro: wp.array(dtype=wp.vec3),
    root_r: wp.array(dtype=wp.mat33),
    r: wp.array2d(dtype=wp.mat33),
    w: wp.array2d(dtype=wp.vec3),
    dp: wp.array2d(dtype=wp.vec3),
    dv: wp.array2d(dtype=wp.vec3),
    gp: wp.array2d(dtype=wp.vec3),
    gv: wp.array2d(dtype=wp.vec3),
    gr: wp.array2d(dtype=wp.mat33),
    gw: wp.array2d(dtype=wp.vec3),
    glocal: wp.array2d(dtype=wp.mat33),
    gspeed: wp.array2d(dtype=float),
    ggyro: wp.array(dtype=wp.vec3),
    droot_p: wp.array(dtype=wp.vec3),
    droot_r: wp.array(dtype=wp.mat33),
    droot_v: wp.array(dtype=wp.vec3),
    dr: wp.array2d(dtype=wp.mat33),
    dw: wp.array2d(dtype=wp.vec3),
    first_terminal: int,
):
    i, b = wp.tid()
    link = start + i
    rate = gyro[b]
    if link >= 0:
        rate = w[link, b]
    sum_p = wp.vec3()
    sum_v = wp.vec3()
    sum_r = wp.mat33()
    sum_w = wp.vec3()
    # All children of one parent are consecutive in breadth-first order.
    for c in range(child_ranges[link + 1], child_ranges[link + 2]):
        cp = wp.vec3()
        cv = wp.vec3()
        if dp:
            cp = dp[c, b]
        if dv:
            cv = dv[c, b]
        cr = wp.mat33()
        cw = wp.vec3()
        if c < first_terminal:
            cp += gp[c, b]
            cv += gv[c, b]
            cr = gr[c, b]
            cw = gw[c, b]
        if dr:
            cr += dr[c, b]
        if dw:
            cw += dw[c, b]
        sum_p = _add3(sum_p, cp)
        sum_v = _add3(sum_v, cv)
        delta = offsets[c]
        axis = axes[c]
        if link >= 0:
            delta = _apply(r[link, b], delta)
            axis = _apply(r[link, b], axis)
        elif root_r:
            delta = _apply(root_r[b], delta)
            axis = _apply(root_r[b], axis)
        sum_w = _add3(sum_w, cw + _cross(delta, cv))
        child_r = wp.mat33()
        if c < local.shape[0]:
            dlocal = cr
            if link >= 0:
                dlocal = _tn_product(wp.transpose(r[link, b]), cr)
            elif root_r:
                dlocal = _tn_product(wp.transpose(root_r[b]), cr)
            # World rotations are gathered by child index. Local ones use split.
            if root_r:
                dlocal = _add33(wp.mat33(), dlocal)
            glocal[c, b] = dlocal
            gspeed[c, b] = _reduce(cw[0] * axis[0], cw[1] * axis[1], cw[2] * axis[2])
            child_r = _nt_product(cr, wp.transpose(local[c, b])) + wp.outer(
                cw * speed[c, b], axes[c]
            )
        sum_r = _add33(sum_r, child_r + wp.outer(cp + _cross(cv, rate), offsets[c]))
    if link < 0:
        ggyro[b] = sum_w
        if root_r:
            droot_p[b] = sum_p
            droot_r[b] = sum_r
            droot_v[b] = sum_v
    else:
        gp[link, b] = sum_p
        gv[link, b] = sum_v
        gr[link, b] = sum_r
        gw[link, b] = sum_w


def _array(t: torch.Tensor | None, dtype: Any = wp.vec3) -> wp.array | None:
    if t is None:
        return None
    # Warp reads storage directly, including for strided joint views.
    return wp.from_torch(t.detach().resolve_neg(), dtype=dtype, requires_grad=False)


def _stream(device: torch.device) -> wp.Stream | None:
    return (
        wp.stream_from_torch(torch.cuda.current_stream(device))
        if device.type == "cuda"
        else None
    )


class _Levels(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        plan: WarpTree,
        local: torch.Tensor | None,
        speed: torch.Tensor | None,
        gyro: torch.Tensor,
        root_p: torch.Tensor | None,
        root_r: torch.Tensor | None,
        root_v: torch.Tensor | None,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        stream = _stream(gyro.device)
        if local is None:
            shape = len(plan.joints), len(qpos)
            local = qpos.new_empty((*shape, 3, 3))
            speed = qpos.new_empty(shape)
            wp.launch(
                _joints,
                dim=shape,
                inputs=[
                    *plan._joint_args(qpos),
                    _array(qvel, wp.float32),
                    _array(local, wp.mat33),
                    _array(speed, wp.float32),
                ],
                device=str(gyro.device),
                stream=stream,
                record_tape=False,
            )
        n, batch = speed.shape
        p = gyro.new_empty((plan.links, batch, 3))
        v = torch.empty_like(p)
        r = torch.empty_like(local)
        w = gyro.new_empty((n, batch, 3))
        args = [
            _array(plan.parents, wp.int32),
            _array(plan.offsets),
            _array(plan.axes),
            _array(local, wp.mat33),
            _array(speed, wp.float32),
            _array(gyro),
            _array(root_p),
            _array(root_r, wp.mat33),
            _array(root_v),
            _array(p),
            _array(v),
            _array(r, wp.mat33),
            _array(w),
        ]
        for start, count in plan.levels:
            wp.launch(
                _forward,
                dim=(count, batch),
                inputs=[start, *args],
                device=str(gyro.device),
                stream=stream,
                record_tape=False,
            )
        ctx.plan = plan
        ctx.set_materialize_grads(False)
        # Custom functions otherwise mark every output as differentiable,
        # even a fixed pose when learning only velocities.
        if not qpos.requires_grad and (root_r is None or not root_r.requires_grad):
            fixed = [r]
            if root_p is None or not root_p.requires_grad:
                fixed.append(p)
            if not (qvel.requires_grad or gyro.requires_grad):
                fixed.append(w)
                if root_v is None or not root_v.requires_grad:
                    fixed.append(v)
            ctx.mark_non_differentiable(*fixed)
        ctx.save_for_backward(
            local, speed, gyro, root_p, root_r, root_v, r, w, qpos, qvel
        )
        return p, v, r, w

    @staticmethod
    def backward(
        ctx: Any,
        dp: torch.Tensor | None,
        dv: torch.Tensor | None,
        dr: torch.Tensor | None,
        dw: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        plan = ctx.plan
        local, speed, gyro, root_p, root_r, root_v, r, w, qpos, qvel = ctx.saved_tensors
        create_graph = torch.is_grad_enabled()
        upstream = (dp, dv, dr, dw)
        # Batched VJPs may enter vmap only in backward. is_grads_batched
        # uses the legacy wrapper, which has no storage for a Warp launch.
        if (
            create_graph
            or torch._C._are_functorch_transforms_active()
            or any(
                torch._C._functorch.is_legacy_batchedtensor(g)
                for g in upstream
                if g is not None
            )
        ):
            return (
                None,
                None,
                None,
                *plan._torch_vjp(
                    (gyro, root_p, root_r, root_v, qpos, qvel), upstream, create_graph
                ),
            )
        _, batch = speed.shape
        gp = torch.empty_like(w)
        gv = torch.empty_like(w)
        gr = torch.empty_like(r)
        gw = torch.empty_like(w)
        glocal = torch.empty_like(local)
        gspeed = torch.empty_like(speed)
        ggyro = torch.empty_like(gyro)
        droot_p, droot_r, droot_v = (
            torch.empty_like(x) if x is not None else None
            for x in (root_p, root_r, root_v)
        )

        def grad(x, dtype=wp.vec3):
            return _array(x.contiguous(), dtype) if x is not None else None

        args = [
            _array(plan.child_ranges, wp.int32),
            _array(plan.offsets),
            _array(plan.axes),
            _array(local, wp.mat33),
            _array(speed, wp.float32),
            _array(gyro),
            _array(root_r, wp.mat33),
            _array(r, wp.mat33),
            _array(w),
            grad(dp),
            grad(dv),
            _array(gp),
            _array(gv),
            _array(gr, wp.mat33),
            _array(gw),
            _array(glocal, wp.mat33),
            _array(gspeed, wp.float32),
            _array(ggyro),
            _array(droot_p),
            _array(droot_r, wp.mat33),
            _array(droot_v),
            grad(dr, wp.mat33),
            grad(dw),
            plan.levels[-1][0],
        ]
        stream = _stream(gyro.device)
        for start, count in plan.reverse:
            wp.launch(
                _backward,
                dim=(count, batch),
                inputs=[start, *args],
                device=str(gyro.device),
                stream=stream,
                record_tape=False,
            )
        # Preserve disconnected inputs as None. Optimizers may apply weight
        # decay or momentum to a zero gradient but skip an unused parameter.
        if dv is None and dw is None:
            gspeed = ggyro = None
        if dp is None:
            droot_p = None
        if dv is None:
            droot_v = None
        gq = gdq = None
        if gyro.is_cuda:
            # Movable joint ids are unique. The skipped terminal joints
            # receive zero gradients, while disconnected inputs stay None.
            gq = torch.zeros_like(qpos) if qpos.requires_grad else None
            gdq = (
                torch.zeros_like(qvel)
                if qvel.requires_grad and gspeed is not None
                else None
            )
            if gq is not None or gdq is not None:
                wp.launch(
                    _joint_vjp,
                    dim=tuple(speed.shape),
                    inputs=[
                        *plan._joint_args(qpos),
                        _array(glocal, wp.mat33),
                        _array(gspeed, wp.float32),
                        _array(gq, wp.float32),
                        _array(gdq, wp.float32),
                    ],
                    device=str(gyro.device),
                    stream=stream,
                    record_tape=False,
                )
            glocal = gspeed = None
        return None, glocal, gspeed, ggyro, droot_p, droot_r, droot_v, gq, gdq


class WarpTree:
    """Prepare the minimal subtree whose outputs include all moving joints."""

    # An inference-only warmup must leave ordinary tensors for later training.
    @torch.inference_mode(False)
    def __init__(self, tree: TreeKinematics, *, world: bool) -> None:
        wp.init()
        self.tree = tree
        widths = [len(x[0]) for x in tree._levels]
        starts = [0, *accumulate(widths)]
        parents = torch.cat([level[1] for level in tree._levels]).tolist()
        parent = [
            p + (starts[i - 1] if i else -1)
            for i, width in enumerate(widths)
            for p in parents[starts[i] : starts[i] + width]
        ]
        # TreeKinematics visits siblings together. Grouping by depth preserves
        # that order even after dropping fixed subtrees without moving links.
        moving = [x - 1 for x in tree._moving_order.tolist()]
        keep = set(range(len(parent))) if world else set(moving)
        for idx in reversed(range(len(parent))):
            if idx in keep and parent[idx] >= 0:
                keep.add(parent[idx])
        kept = sorted(keep)
        remap = {src: dst for dst, src in enumerate(kept)}
        dst = [remap.get(parent[i], -1) for i in kept]
        counts = [0] * (len(kept) + 1)
        for i in dst:
            counts[i + 1] += 1

        def indices(src, dtype=torch.long):
            return torch.tensor(src, dtype=dtype, device=tree.device)

        self.parents = indices(dst, torch.int32)
        self.child_ranges = indices([0, *accumulate(counts)], torch.int32)
        self.kept = indices(kept)
        self.offsets, self.axes = (
            torch.cat([x[k] for x in tree._levels])[self.kept] for k in (3, 4)
        )
        self.links = len(kept)
        widths = [
            sum(i in keep for i in range(lo, hi)) for lo, hi in zip(starts, starts[1:])
        ]
        self.levels = [
            (lo, size) for lo, size in zip([0, *accumulate(widths)], widths) if size
        ]
        self.reverse = [*reversed(self.levels[:-1]), (-1, 1)]
        # A joint only affects its descendants' origins. Local supervision
        # therefore skips rotations and rates on the last retained level.
        stop = self.links if world else self.levels[-1][0]
        # Match the CUDA bmm shapes used by the Torch reference. Our
        # link-major rotation pack uses explicit products, so its shorter
        # width no longer imposes a second bmm rounding constraint.
        torch_links = len(tree.link_names) if world else sum(tree._origin_widths)
        self._widths = {len(level[0]) for level in tree._levels} | {torch_links}
        order = torch.cat([level[0] for level in tree._levels])[self.kept[:stop]]
        self.joints = tree._joint_ids[order].int()
        self.rotation = tuple(
            x[order, None]
            for x in (tree._rotations, tree._axis_skew, tree._axis_skew_squared)
        )
        if world:
            self.world_order = tree._link_order
        else:
            self.moving = indices([remap[i] for i in moving])

    def _joint_args(self, qpos: torch.Tensor) -> list[Any]:
        """Share the geometry and input order across both CUDA directions."""
        return [
            _array(self.joints, wp.int32),
            *(_array(x[:, 0], wp.mat33) for x in self.rotation),
            _array(qpos, wp.float32),
        ]

    def supports(self, batch: int) -> bool:
        """Reject short matrix tails that do not align with a short sample tail."""
        if batch % _GEMM_GROUP < _MIN_FUSED_BATCH:
            return True
        return not any(
            0 < batch * w % _GEMM_GROUP < _MIN_FUSED_BATCH for w in self._widths
        )

    def _split(
        self, shape: torch.Size, inputs: tuple[torch.Tensor, ...], *, world: bool
    ) -> tuple[torch.Tensor, ...] | None:
        # All links of one sample stay together. A small remainder goes
        # through the original Torch equations, including their own VJP.
        size = shape.numel()
        tail = size % _GEMM_GROUP
        if size <= _GEMM_GROUP or not 0 < tail < _MIN_FUSED_BATCH:
            return None
        flat = [x.flatten(0, len(shape) - 1) for x in inputs]
        head = [x[:-tail] for x in flat]
        rest = [x[-tail:] for x in flat]
        if world:
            first = vars(self.evaluate(*head)).values()
            last = vars(self.tree.evaluate(*rest)).values()
        else:
            first = self.moving_origins(*head)
            last = self.tree.moving_origins(*rest)
        return tuple(
            torch.cat((a, b), 0).unflatten(0, shape)
            for a, b in zip(first, last, strict=True)
        )

    @torch.enable_grad()
    def _torch_vjp(
        self,
        inputs: tuple[torch.Tensor | None, ...],
        upstream: tuple[torch.Tensor | None, ...],
        create_graph: bool,
    ) -> tuple[torch.Tensor | None, ...]:
        # Use independent views for repeated arguments (e.g. p == v). Retain
        # their history so second derivatives reach the original tensors.
        args = [x.view_as(x) if x is not None else None for x in inputs]
        gyro, p, r, v, q, dq = args
        local = r is None
        if local:
            p = v = torch.zeros_like(gyro)
            r = self.tree._identity.expand(len(gyro), 3, 3)
        pos, rot, vel, rate = self.tree._propagate(p, r, q, (v, gyro, dq), packed=local)
        outputs, grads = [], []
        for levels, grad in zip((pos, vel, rot, rate), upstream, strict=True):
            if grad is not None and len(levels) > 1:
                x = torch.cat(levels[1:], dim=1).transpose(0, 1)
                if x.requires_grad:
                    outputs.append(x.index_select(0, self.kept[: len(grad)]))
                    grads.append(grad)
        active = [x for x in args if x is not None and x.requires_grad]
        if not outputs or not active:
            return (None,) * len(inputs)
        result = iter(
            torch.autograd.grad(
                outputs, active, grads, create_graph=create_graph, allow_unused=True
            )
        )
        return tuple(
            next(result) if x is not None and x.requires_grad else None for x in args
        )

    def _run(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        gyro: torch.Tensor,
        root_p: torch.Tensor | None = None,
        root_r: torch.Tensor | None = None,
        root_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        n = qpos.shape[-1]

        qpos, qvel = qpos.reshape(-1, n), qvel.reshape(-1, n)

        def gather(x):
            y = x.transpose(0, 1)
            return torch.cat((y, torch.zeros_like(y[:1])), 0).index_select(
                0, self.joints
            )

        inputs = (gyro.reshape(-1, 3).contiguous(), root_p, root_r, root_v, qpos, qvel)
        if torch.is_grad_enabled():
            # Observations collected in inference mode lack a version counter
            # and cannot be saved alongside differentiable rollout inputs.
            inputs = tuple(
                x.clone() if x is not None and x.is_inference() else x for x in inputs
            )
        if gyro.is_cuda:
            return _Levels.apply(self, None, None, *inputs)
        local = self.tree._relative_rotation(gather(qpos), *self.rotation)
        return _Levels.apply(self, local, gather(qvel), *inputs)

    def evaluate(
        self,
        position: torch.Tensor,
        rotation: torch.Tensor,
        qpos: torch.Tensor,
        linear_velocity: torch.Tensor,
        angular_velocity: torch.Tensor,
        qvel: torch.Tensor,
    ) -> LinkKinematics:
        """Evaluate all link states including the input floating root."""
        shape = qpos.shape[:-1]
        split = self._split(
            shape,
            (position, rotation, qpos, linear_velocity, angular_velocity, qvel),
            world=True,
        )
        if split is not None:
            return LinkKinematics(*split)
        roots = [
            position.reshape(-1, 3).contiguous(),
            rotation.reshape(-1, 3, 3).contiguous(),
            linear_velocity.reshape(-1, 3).contiguous(),
        ]
        p, v, r, w = self._run(qpos, qvel, angular_velocity, *roots)
        links = (p, r, v, w)

        def pack(x, root):
            y = torch.cat((root[None], x), 0)
            return (
                y.index_select(0, self.world_order)
                .transpose(0, 1)
                .contiguous()
                .view(*shape, self.links + 1, *x.shape[2:])
            )

        return LinkKinematics(
            *(
                pack(x, root)
                for x, root in zip(
                    links, (*roots, angular_velocity.reshape(-1, 3)), strict=True
                )
            )
        )

    def moving_origins(
        self, qpos: torch.Tensor, qvel: torch.Tensor, gyro: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate root-local positions and velocities of moving links."""
        shape = qpos.shape[:-1]
        split = self._split(shape, (qpos, qvel, gyro), world=False)
        if split is not None:
            return split
        n = qpos.shape[-1]
        p, v, *_ = self._run(qpos, qvel, gyro)

        def pack(x):
            return (
                x.index_select(0, self.moving)
                .transpose(0, 1)
                .contiguous()
                .view(*shape, n, 3)
            )

        return pack(p), pack(v)
