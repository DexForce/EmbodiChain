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

"""Factory peg insertion on the public differentiable dynamics contract.

Each 15 Hz action drives 134 equal substeps. The primary metric uses the
pre-reset Factory timeout sample. The tighter eight-step coverage check and
pad-wall estimates are diagnostics. No robot or workpiece pose is overwritten.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator

import torch
from torch import Tensor

from embodichain.lab.gym.utils.registration import register_env
from embodichain.utils.math import matrix_from_quat

from .diff_forge_pin import DiffForgePinEnv, _Memory, _pin_status

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffPinEnv"]


def _factory_score(
    state: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return instantaneous Factory validity and the four-keypoint reward."""
    w, x, y, z = state[:, 12:16].unbind(1)
    # n - e_z for the pin axis n. The MJCF frame and target are both
    # expressed at shaft mid-height. Factory uses the bottom of the shaft.
    delta = 2 * torch.stack((x * z + w * y, y * z - w * x, -x * x - y * y), 1)
    base = state[:, 9:12] - target - 0.025 * delta
    centered = base[:, :2].norm(dim=1) < 0.0025
    valid = centered & (base[:, 2] < 0.001)
    engaged = centered & (base[:, 2] < 0.0225)
    offsets = torch.stack(
        (-0.075 * delta, -0.025 * delta, 0.025 * delta, 0.075 * delta), 1
    )
    dist = (base[:, None] + offsets).norm(dim=2).mean(1)

    # Equivalent to 1 / (2 cosh(a*d) + b), including for distant failures.
    def score(a: float, b: float) -> torch.Tensor:
        t = torch.exp(-a * dist)
        return t / (1 + b * t + t.square())

    return valid, score(5, 4) + score(50, 2) + score(100, 0) + engaged + valid


def _grip_cost(
    slip_mm: torch.Tensor,
    gap_mm: torch.Tensor,
    depth_mm: torch.Tensor,
    slew_mm: torch.Tensor,
    pad_wall: torch.Tensor,
    pad_force_n: torch.Tensor,
) -> torch.Tensor:
    """Price measured slip and rim approach before a real pad collision.

    Bound the slip terms to keep a stalled shaft worth recovering. The
    clearance proxy measures distance above the mouth plane, while the
    rim contact estimate uses the substep contact location and finger geometry.
    """
    lateral = slip_mm[:, :2].square().sum(1)
    axial = slip_mm[:, 2].square()
    slew = slew_mm.square().sum(1)
    # During free approach the pads are still settling around the shaft.
    # Ramp in grip feedback over the mouth, keeping the collision cost active.
    engagement = torch.sigmoid(depth_mm / 0.27)
    inserted = torch.sigmoid((depth_mm - 1) / 0.3)
    clearance = torch.sigmoid((0.12 - gap_mm.amin(1)) / 0.03)
    collision = pad_wall * (1.0 + 0.25 * torch.tanh(pad_force_n / 2))
    return (
        engagement
        * (0.20 * axial / (0.35**2 + axial) + 0.15 * lateral / (0.20**2 + lateral))
        + 0.05 * inserted * slew / (0.04**2 + slew)
        + 0.55 * clearance
        + collision
    )


def _coordination_cost(
    slip_mm: torch.Tensor,
    center_mm: torch.Tensor,
    tip_mm: torch.Tensor,
    depth_mm: torch.Tensor,
) -> torch.Tensor:
    """Penalize lateral loading via displacement, with linear tails in mm.

    The peg can start off-center within the pads. Charge the *change* in
    its grip coordinates. Measure shaft and tip offsets separately so a tilted
    peg cannot cancel a lateral error at the mouth. Keep the original
    free-approach gradient until the tip is within 0.5 mm of the opening.
    """

    def distance(v: torch.Tensor, width: float) -> torch.Tensor:
        return (v.square().sum(1) + width**2).sqrt() - width

    t = ((depth_mm + 0.5) / 2).clamp(0, 1)
    return (
        t.square()
        * (3 - 2 * t)
        * (
            0.55 * distance(slip_mm[:, :2], 0.08)
            + 0.10 * distance(slip_mm[:, 2:], 0.25)
            + 0.45 * (distance(center_mm, 0.10) + distance(tip_mm, 0.057))
        )
    )


def _pin_feed_reward(
    depth_mm: torch.Tensor,
    slip_z_mm: torch.Tensor,
    previous_slip_z_mm: torch.Tensor,
    tilt_mm: torch.Tensor,
) -> torch.Tensor:
    """Value actual peg travel while retaining the physical grip.

    At most 0.6 mm of the 26.6 mm stroke is available for losses after the
    2 mm approach and 24 mm insertion. Use half that budget as a soft
    scale. Penalize increasing slip towards the palm, allowing recovery.
    The tilt lever is the transverse displacement from center to tip.
    """
    approach = torch.sigmoid((depth_mm + 1.2) / 0.6)
    # Keep a slope through mid-stroke without encouraging extra bottom pressure.
    deficit = 0.2 * torch.nn.functional.softplus((24.1 - depth_mm) / 0.2)
    stroke = 1 - deficit / 26.1
    slip = slip_z_mm.square()
    lost = (slip_z_mm - previous_slip_z_mm).relu().square()
    tilt = tilt_mm.square().sum(1)
    return (
        0.65 * approach
        + 0.90 * stroke
        - 0.20 * slip / (0.30**2 + slip)
        - 0.15 * lost / (0.03**2 + lost)
        - 0.12 * tilt / (0.08**2 + tilt)
    )


def _tip(x: Tensor, goal: Tensor) -> Tensor:
    w, i, j, k = x[:, 12:16].unbind(1)
    return (x[:, 9:11] - goal[:2]) * 1000 - 50 * torch.stack(
        (i * k + w * j, j * k - w * i), 1
    )


def _jitter(u: Tensor, shift: Tensor) -> Tensor:
    # Stratify within each of the four interleaved friction groups.
    row = torch.arange(u.shape[0], device=u.device) // 4
    cell = (37 * row + shift) % 128
    xy = torch.stack((cell % 8, (cell // 8) % 8), 1)
    unit = (xy + u) * 0.25 - 1
    corner = 0.5 * (unit + torch.where(xy < 4, -1.0, 1.0))
    return torch.where((cell < 64)[:, None], unit, corner)


def _contact_regions(
    pos: Tensor, normal: Tensor, origin: Tensor
) -> tuple[Tensor, Tensor]:
    """Split the inside bore from the horizontal lip using public witnesses.

    A rim strike by the finger occurs outside the shaft's swept disk. This
    estimate cannot identify ambiguous simultaneous edge contacts. The Factory
    verdict uses only the peg pose and never reads either mask.
    """
    z = pos[..., 2]
    radial = (pos[..., :2] - origin[:2]).square().sum(-1)
    socket = (z > 0.001) & (z <= 0.02505)
    rim = socket & (z > 0.0245) & (radial > (0.00405**2)) & (normal[..., 2].abs() > 0.5)
    return socket & ~rim, rim


@register_env("DiffPin-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffPinEnv(DiffForgePinEnv):
    """Insert a 7.986 mm chamfered shaft using four filtered Cartesian inputs."""

    _reference_folder = "diff_pin"
    _obs_width = 57

    def _setup_differentiation(self) -> None:
        super()._setup_differentiation()
        self._fingers = self.dynamics_view.body_local_indices(
            ("left_finger", "right_finger")
        )
        self._pad_offset = self._initial.new_tensor([0, 0.004, 0.0445])
        self._pad_half = self._initial.new_tensor([0.011, 0.004, 0.015])
        self._sign = self._initial.new_tensor([1.0, -1.0, -1.0])
        self._evaluation = False
        # The same sliding-friction factor applies to every model shape.
        mu = self.default_physics_params()
        scale = self._initial.new_tensor([1.0, 0.8, 0.9, 1.1])[
            torch.arange(self.num_envs, device=self.device) % 4
        ]
        self._training_mu = {k: v * scale for k, v in mu.items()}
        self.set_physics_params(self._training_mu)

    @contextmanager
    def evaluation_mode(self) -> Iterator[None]:
        """Restore the nominal socket and full insertion stroke on evaluation."""
        previous = self._evaluation
        self._evaluation = True
        self.set_physics_params(None)
        try:
            yield
        finally:
            self._evaluation = previous
            if not previous:
                self.set_physics_params(self._training_mu)

    def _grip_geometry(self, state: FunctionalSolverState) -> tuple[Tensor, Tensor]:
        p, q = self.dynamics_view.body_poses(state, self._fingers, origin=self._origin)
        r = matrix_from_quat(q)
        center = p + (r @ self._pad_offset)
        bottom = center[:, :, 2] - (r[:, :, 2].abs() * self._pad_half).sum(-1)
        pos = (
            self.dynamics_view.qpos(state)[:, self._pin_q : self._pin_q + 3]
            - self._origin
        )
        relative = pos - center.mean(1)
        local = (relative[:, None, :] @ r[:, 0]).squeeze(1)
        return local * self._sign * 1000, (bottom - 0.025) * 1000

    def _initial_physical_state(
        self, ids: Tensor, rng: torch.Generator | None, base: FunctionalSolverState
    ) -> FunctionalSolverState:
        n = self.num_envs
        ticks = (
            self._task_state["train_ticks"]
            if self._started and not self._evaluation
            else torch.zeros(n, device=self.device, dtype=torch.long)
        )
        if self._evaluation:
            offset = torch.rand(n, 2, generator=rng, device=self.device) * 2 - 1
            feed = torch.zeros(n, device=self.device)
        else:
            shift = torch.randint(128, (1,), device=self.device, generator=rng)
            offset = _jitter(torch.rand(n, 2, generator=rng, device=self.device), shift)
            feed = 2.04 * (1 - ticks * (n / 2359296.0)).clamp_min(0)
        spread = 0.075 + 0.925 * (1 - feed / 2).clamp_min(0)
        x = self.dynamics_view.empty_mujoco_state()
        pos = self._initial[9:12].expand(n, 3).clone()
        pos[:, 0] += offset[:, 0] * 0.0003
        pos[:, 1] += offset[:, 1] * 0.0002
        pos[:, :2] = torch.lerp(self._goal[:2], pos[:, :2], spread[:, None])
        pos[:, 2] -= 0.001 * feed
        q = self._initial[:9].expand(n, 9).clone()
        q[:, :7] = self._ik(feed) + pos[:, 1:2] * self._lateral[1]
        x[:, self._arm_q] = q
        x[:, self._pin_q : self._pin_q + 3] = pos + self._origin
        x[:, self._pin_q + 3] = 1.0
        initial = self._functional_state_from_mujoco(x)
        relative, _ = self._grip_geometry(initial)
        self._reset_fields = dict(
            train_ticks=ticks[ids],
            origin=pos[ids, 1],
            baseline=relative[ids],
            feed=feed[ids],
        )
        return initial

    def _initial_task_state(self, ids: Tensor, rng: torch.Generator | None) -> _Memory:
        zero = torch.zeros_like(ids)
        f = self._initial.new_zeros(len(ids), 4)
        return dict(
            **self._reset_fields,
            previous=f,
            filtered=f.clone(),
            steps=zero,
            held=zero.clone(),
            peak=f[:, 0].clone(),
            rim=f[:, 0].clone(),
            rim_n=f[:, 0].clone(),
            isaac=zero.bool(),
            target=f.new_zeros(len(ids), 9),
        )

    def _ik(self, feed: Tensor) -> Tensor:
        u = feed * 10
        k = u.long().clamp(0, 265)
        return torch.lerp(self._knots[k], self._knots[k + 1], (u - k)[:, None])

    def _observe(self, state: FunctionalSolverState, task: _Memory) -> Tensor:
        x = self._physical(state)
        relative, gap = self._grip_geometry(state)
        depth = (0.05 - x[:, 11]) * 1000
        origin = task["origin"]
        return torch.cat(
            (
                x,
                task["feed"][:, None] / 26.6,
                task["previous"],
                task["steps"][:, None] / 150,
                (x[:, 9:12] - self._goal) * self._scale,
                x[:, 13:15] * 20,
                _tip(x, self._goal),
                torch.stack((depth.tanh(), task["feed"] - depth - 2), 1),
                task["filtered"],
                torch.stack((torch.zeros_like(origin), 1000 * origin), 1),
                relative - task["baseline"],
                gap,
            ),
            1,
        )

    def _reduce(
        self, state: FunctionalSolverState, task: _Memory
    ) -> tuple[Tensor, Tensor, Tensor]:
        c = self.dynamics_view.contacts(state)
        pos = c.pos - self._origin[:, None]
        bore, rim = _contact_regions(pos, c.normal, self._goal)
        with torch.no_grad():
            wall = (bore | rim) & (c.normal_force > 0.01)
            penetration = torch.where(wall, -c.dist, 0.0).amax(1) * 1e6
            overlap = torch.where(rim, -c.dist, 0.0).amax(1) * 1e6
            load = torch.where(rim, c.normal_force, 0.0).sum(1)
            return (
                torch.maximum(task["peak"], penetration),
                torch.maximum(task["rim"], overlap),
                torch.maximum(task["rim_n"], load),
            )

    def _map_interval_action(
        self, state: FunctionalSolverState, action: Tensor, task: _Memory, interval: int
    ) -> tuple[_Memory, _Memory]:
        if interval == 0:
            a = torch.lerp(task["filtered"], action.clamp(-1, 1), 0.2)
            feed = (task["feed"] + 0.25 * a[:, 2]).clamp(0, 26.6)
            xy = 0.0006 * a[:, :2] + torch.stack(
                (torch.zeros_like(feed), task["origin"]), 1
            )
            q = self._ik(feed) + xy @ self._lateral
            target = torch.cat(
                (q[:, :6], q[:, 6:7] - 0.097 * a[:, 3:4], torch.zeros_like(xy)), 1
            ).clamp(self._lo, self._hi)
            task = {
                **task,
                "target": target,
                "rim": torch.zeros_like(feed),
                "rim_n": torch.zeros_like(feed),
            }
        else:
            peak, rim, load = self._reduce(state, task)
            task = {**task, "peak": peak, "rim": rim, "rim_n": load}
        return {"target": task["target"]}, task

    def _evaluate_transition(
        self,
        previous: FunctionalSolverState,
        action: Tensor,
        successor: FunctionalSolverState,
        task: _Memory,
    ) -> tuple[Tensor, Tensor, Tensor, _Memory, dict[str, Any]]:
        a = action.clamp(-1.0, 1.0)
        filt = torch.lerp(task["filtered"], a, 0.2)
        feed = (task["feed"] + 0.25 * filt[:, 2]).clamp(0, 26.6)
        peak, rim, rim_n = self._reduce(successor, task)
        x = self._physical(successor)
        rel, gap = self._grip_geometry(successor)
        past, _ = self._grip_geometry(previous)
        slip = rel - task["baseline"]
        c = self.dynamics_view.contacts(successor)
        pos = c.pos - self._origin[:, None]
        bore, _ = _contact_regions(pos, c.normal, self._goal)
        load = torch.where(bore, c.normal_force.clamp_min(0), 0.0).sum(1)
        over = (pos[..., 2] > 0.02505) & (c.normal_force > 0.01)
        dy = pos[..., 1] - x[:, 10:11]
        both = (over & (dy > 0.002)).any(1) & (over & (dy < -0.002)).any(1)
        height = 0.05 - x[:, 11]
        tilt = x[:, 13:15].square().sum(1)
        center = (x[:, 9:11] - self._goal[:2]) * 1000
        held = _pin_status(
            height,
            center.norm(dim=1) * 0.001,
            x[:, 13:15].norm(dim=1),
            both,
            peak,
            task["held"],
        )
        tip = _tip(x, self._goal)
        depth = height * 1000 - 50 * tilt
        radial = (tip / 0.257).square().sum(1)
        aligned = 1 / (1 + radial + (center / 0.6).square().sum(1))
        valid, raw = _factory_score(x, self._goal)
        reward = (
            raw
            - 0.06 * load / (4.0 + load)
            + 0.03 / (1 + radial)
            + 0.55 * torch.sigmoid((depth + 0.5) / 1.5) * aligned
            + 0.35 * torch.sigmoid((depth + 1.5) / 0.6)
            + 0.45 * torch.sigmoid((depth - 24.08) / 0.12)
        )
        cost = _grip_cost(
            slip,
            gap,
            height * 1000,
            0.6 * (filt[:, :2] - task["filtered"][:, :2]),
            rim > 0,
            rim_n,
        )
        reward = (
            reward
            - cost
            - _coordination_cost(slip, center, tip, depth)
            + _pin_feed_reward(
                depth, slip[:, 2], past[:, 2] - task["baseline"][:, 2], center - tip
            )
        )
        tick = task["steps"] + 1
        reference = torch.where(tick == 149, valid, task["isaac"])
        done = tick >= 150
        memory = {
            **task,
            "train_ticks": task["train_ticks"] + 1,
            "steps": tick,
            "feed": feed,
            "previous": a,
            "filtered": filt,
            "held": held,
            "peak": peak,
            "rim": rim,
            "rim_n": rim_n,
            "isaac": reference,
        }
        info = dict(
            success=done & reference,
            isaac_valid=valid,
            reference_final=valid,
            coverage=held >= 8,
            near=both,
            depth=height.detach(),
            peak_um=peak,
            pad_wall=rim > 0,
            pad_wall_um=rim,
            pad_wall_n=rim_n,
            pin_wall_n=load.detach(),
        )
        return reward, torch.zeros_like(done), done, memory, info
