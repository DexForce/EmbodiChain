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
"""Independent free seating check after the C0/C1 held-gear evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .cad_assembly import _yaw

if TYPE_CHECKING:
    from .precision_assembly import PrecisionGear

__all__ = ["release_gear", "seat_checks"]


def _clearance(env: PrecisionGear, q: torch.Tensor) -> torch.Tensor:
    # Project the hand and handle boxes onto each hand box's local axes.
    # A positive separation on any one axis proves clearance (conservative).
    pos, rot = env.fk.forward(q)
    m = env.mj_model
    ids = m.geom_bodyid[1:5].tolist()
    axes = rot[:, ids]
    centers = pos[:, ids] + (
        axes @ q.new_tensor(m.geom_pos[1:5])[None, :, :, None]
    ).squeeze(-1)
    basis = axes[:, :3].transpose(-1, -2)
    diff = (basis @ (centers[:, 3:] - centers[:, :3]).unsqueeze(-1)).squeeze(-1).abs()
    size = q.new_tensor(m.geom_size[1:5])
    radii = (basis @ axes[:, 3:]).abs() @ size[3]
    gap = (diff - size[:3] - radii).amax(-1)
    table = (
        centers[:, 3, 2]
        - (axes[:, 3, 2].abs() * size[3]).sum(-1)
        - float(m.geom_pos[0, 2])
    )
    return torch.cat((gap, table[:, None]), dim=1).amin(1)


def seat_checks(
    trace: dict[str, torch.Tensor],
    limit: torch.Tensor,
    weight: float,
    *,
    ticks_per_ms: int = 1,
) -> dict[str, torch.Tensor]:
    """Test separation, pose, support and rest during the last 320 ms.

    Args:
        trace: Physical substep measurements returned by release_gear.
        limit: Per-world peak normal load budget in newtons.
        weight: Free carrier weight in newtons.
        ticks_per_ms: Physical samples per millisecond, including refined replays.

    Returns:
        One mask per criterion. Combine these with the preceding hold result.
    """
    window = 320 * ticks_per_ms
    if ticks_per_ms < 1 or trace["offset"].shape[0] < window:
        raise ValueError("Need at least 320 ms of synchronous release data")
    x = trace["offset"][-window:]
    speed = trace["velocity"][-window:]
    return dict(
        safe=(trace["load"] <= limit).all(0) & (trace["depth"] < 0.0008).all(0),
        clear=(trace["other"][-window:] < 0.01).all(0)
        & (trace["gap"][-window:] > 0.001).all(0),
        aligned=(x[..., :2].norm(dim=-1) < 0.00065).all(0)
        & (x[..., 2].abs() < 0.0008).all(0)
        & (trace["tilt"][-window:] < 0.045).all(0)
        & (trace["yaw"][-window:].abs() < 0.05).all(0),
        supported=(trace["fz"][-window:].mean(0) - weight).abs() <= weight * 0.10,
        stable=(speed[..., :3].square().sum(-1).mean(0) <= 0.002**2)
        & (speed[..., 3:].square().sum(-1).mean(0) <= 0.2**2)
        & ((x[-1] - x[0]).norm(dim=-1) <= 0.0001),
    )


def _open_target(ctrl: torch.Tensor, i: int, opening: float = 0.016) -> torch.Tensor:
    """Keep the seven joint targets and smoothly open both fingers over 100 ms."""
    t = min(1.0, (i + 1) / 10)
    u = ctrl.clone()
    u[:, 7:] = torch.lerp(
        ctrl[:, 7:], torch.full_like(ctrl[:, 7:], opening), t * t * (3 - 2 * t)
    )
    return u


def _handover_load(force: torch.Tensor) -> torch.Tensor:
    """Prefer brief partial support near 25 percent of the free carrier weight."""
    target = 0.25 * 0.060 * 9.81
    return torch.log1p(((force - target) / 0.12).square())


_REFINE_START = 25
_REFINE_END = 50


def _millisecond_mean(values: torch.Tensor, ticks: int) -> torch.Tensor:
    """Integrate the mixed-rate samples into equal-duration one-ms bins."""
    if ticks == 1:
        return values
    middle = _REFINE_END - _REFINE_START
    stop = _REFINE_START + ticks * middle
    return torch.cat(
        (
            values[:_REFINE_START],
            values[_REFINE_START:stop].unflatten(0, (middle, ticks)).mean(1),
            values[stop:],
        )
    )


def _transfer_impact(
    load: torch.Tensor,
    fz: torch.Tensor,
    height: torch.Tensor,
    vz: torch.Tensor,
    *,
    ticks: int = 1,
) -> torch.Tensor:
    """Score a 100 ms release at a fixed physical time scale.

    Average across 10 ms intervals before measuring steady motion. This
    limits sensitivity to alternating velocity noise. Penalize transient
    loading by both excess impulse and a short time average of the force.
    The separate evaluator still checks every unsmoothed 1 ms sample.
    """
    weight = 0.060 * 9.81
    # Apply nonlinearities at the real physics cadence. In particular a
    # short overload must not disappear by averaging before rectification.
    dose = _millisecond_mean((load - 1.5 * weight).relu(), ticks)
    load = _millisecond_mean(load, ticks)
    fz = _millisecond_mean(fz, ticks)
    block = load.shape[0] // 10
    dt = 0.10 / load.shape[0]
    first = slice(0, 3 * block)
    last = slice(-3 * block, None)
    gap = (height.relu().square() + 0.00002**2).sqrt() - 0.00002
    fall = _millisecond_mean(gap + (-vz).relu().square() / (2 * 9.81), ticks)[first]
    energy = torch.log1p(fall.mean(0) / 0.00005)
    # Support is measured during opening, before the fingers separate.
    blocks = fz.unflatten(0, (10, block)).mean(1)
    handover = _handover_load(blocks[:3]).mean(0)
    excess = dose.sum(0) * dt
    width = block // 2
    envelope = load.unfold(0, width, 1).mean(-1).amax(0)
    shock = torch.log1p((envelope / weight).square()) + torch.log1p(excess / 0.002)
    support = torch.log1p((blocks[-3:] / weight - 1).square()).mean(0)
    v = vz[last].unflatten(0, (3, block)).mean(1)
    # Include a dead band for harmless substep motion while retaining a
    # penalty for oscillations that a block average alone could hide.
    vibration = (vz[last].abs() - 0.002).relu().square().mean(0)
    rest = torch.log1p(
        (height[last] / 0.0001).square().mean(0)
        + (v.square().mean(0) + vibration) / 0.005**2
    )
    return 6.0 * energy + 1.5 * handover + 0.10 * shock + 2.0 * support + rest


def _impact_cost(
    load: torch.Tensor,
    fz: torch.Tensor,
    height: torch.Tensor,
    vz: torch.Tensor,
    *,
    load_gradient: bool,
    transfer: bool = False,
    ticks: int = 1,
) -> torch.Tensor:
    """Score the first 100 one-millisecond samples, independently of acceptance.

    A discrete peak can decrease when a delayed collision moves within one
    tick. Use the incident mechanical energy before typical first contact
    as the main signal. Divide by mg to express energy as fall height. Keep
    a smaller, real impulse and peak term, and check late support in blocks
    so that delaying impact beyond the prefix is not a cheap solution.
    """
    if not load_gradient:
        load, fz = load.detach(), fz.detach()
    if transfer:
        return _transfer_impact(load, fz, height, vz, ticks=ticks)
    weight = 0.060 * 9.81
    gap = (height[:31].relu().square() + 0.00004**2).sqrt() - 0.00004
    fall = gap + (-vz[:31]).relu().square() / (2 * 9.81)
    energy = torch.log1p(fall.mean(0) / 0.00005)
    excess = (load - 2 * weight).relu().sum(0) * 0.001
    impact = torch.log1p((load.amax(0) / 2.0).square()) + torch.log1p(excess / 0.004)
    support = fz[-30:].unflatten(0, (3, 10)).mean(1) / weight
    support_cost = torch.log1p((support - 1).square()).mean(0)
    rest = torch.log1p(
        (height[-30:] / 0.0001).square() + (vz[-30:] / 0.005).square()
    ).mean(0)
    return 6.0 * energy + 0.05 * impact + 2.0 * support_cost + rest


def _training_release(
    env: PrecisionGear, st: torch.Tensor, ctrl: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable release prefix from live terminal state before auto-reset."""
    rows = []
    params = env._step_params()
    fine = env.opening_dynamics
    ticks = fine._ticks_per_ms if fine is not None else 1
    for ms in range(100):
        if ms % 10 == 0:
            u = _open_target(ctrl, ms // 10)
        refined = fine is not None and _REFINE_START <= ms < _REFINE_END
        solver = fine if refined else env
        for _ in range(ticks if refined else 1):
            f, load, _, _ = env.parts.contact(
                st[:, env.j : env.nq], st[:, -6:], env.goal
            )
            rows.append(
                torch.stack(
                    (load, f[:, 2], st[:, env.j + 2] - env.goal[2], st[:, -4]), 1
                )
            )
            w = torch.cat((env.blank, f[:, None, :]), 1)
            st, _ = solver.adjoint.step(st, u, w, params=params)
    series = torch.stack(rows)
    return (
        _impact_cost(
            *series.unbind(-1),
            load_gradient=env.load_gradient,
            transfer=env.transfer,
            ticks=ticks,
        ),
        series.detach(),
    )


@torch.no_grad()
def release_gear(
    env: PrecisionGear, ctrl: torch.Tensor, *, opening: float = 0.016
) -> dict[str, torch.Tensor]:
    """Freeze seven arm targets and roll the free workpiece forward for one second.

    Args:
        env: Live Panda gear scene immediately after the final held step.
        ctrl: Last nine applied targets, including both finger commands.
        opening: Final per-finger target in metres. Use 0.0065 for the negative control.

    Returns:
        Synchronized measurements per physics substep and applied controls per 10 ms.
        The caller's physical state and episode counters are not advanced.
    """
    m = env.mj_model
    if (
        env.task != "forge_gear"
        or ctrl.shape != (env.num_envs, 9)
        or not 0 <= opening <= 0.04
        or env._ticks_per_ms not in (1, 4)
        or env.control_substeps != 10 * env._ticks_per_ms
        or abs(env.dt * env._ticks_per_ms - 0.001) > 1e-9
    ):
        raise ValueError(
            "Expected a 10 ms Panda gear control interval and legal finger targets"
        )
    if (
        m.ngeom != 5
        or (m.geom_quat[:, 0] != 1).any()
        or max(abs(m.geom_size[4] - [0.008, 0.008, 0.014])) > 1e-6
    ):
        raise ValueError("Unexpected hand or carrier geometry")
    st = env._phys_state.clone()
    rows = []
    targets = []
    states = []
    previous = getattr(env.adjoint, "record_contact_geoms", False)
    env.adjoint.record_contact_geoms = True
    try:
        for i in range(100):
            u = _open_target(ctrl, i, opening)
            targets.append(u)
            for _ in range(env.control_substeps):
                f, load, depth, _ = env.parts.contact(
                    st[:, env.j : env.nq], st[:, -6:], env.goal
                )
                w = torch.cat((env.blank, f[:, None, :]), 1)
                states.append(st.clone())
                st, con = env.adjoint.step(st, u, w, params=env._step_params())
                ids = env.adjoint.last_contact_geoms
                other = torch.where((ids == 4).any(-1), con[..., 16].abs(), 0.0).sum(1)
                rows.append(torch.stack((load, depth, f[:, 2], other), 1))
    finally:
        env.adjoint.record_contact_geoms = previous
    x = torch.stack(states)
    q = x[:, :, env.j + 3 : env.nq]
    loads, depths, fz, other = torch.stack(rows).unbind(-1)
    gap = torch.cat(
        [_clearance(env, part) for part in x[:, :, : env.nq].flatten(0, 1).split(16384)]
    ).reshape_as(fz)
    return dict(
        load=loads,
        depth=depths,
        fz=fz,
        other=other,
        gap=gap,
        velocity=x[:, :, -6:],
        offset=x[:, :, env.j : env.j + 3] - env.goal,
        tilt=2 * q[:, :, 1:3].norm(dim=-1),
        yaw=_yaw(q.flatten(0, 1)).reshape_as(fz),
        ctrl=torch.stack(targets),
        states=torch.cat(
            (x[:: env.control_substeps, :, : env.nq], st[None, :, : env.nq])
        ),
    )
