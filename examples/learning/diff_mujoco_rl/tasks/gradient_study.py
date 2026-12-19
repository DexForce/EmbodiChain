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


"""Physical objectives used by the paired PPO and analytic-gradient study."""

from __future__ import annotations

from math import isfinite

import torch
from .panda_pin import PandaPin
from .table_lift import TableLift

__all__ = ["StudyLift", "StudyPin", "ForcePin"]


def _lift_objective(
    prev: torch.Tensor,
    st: torch.Tensor,
    parts: tuple[torch.Tensor, ...],
    act: torch.Tensor,
    pa: torch.Tensor,
    loads: torch.Tensor,
    goal: torch.Tensor,
    pad_half: float,
    *,
    support: torch.Tensor | None = None,
    start_z: float = 0.025,
) -> torch.Tensor:
    a, b, c = parts
    # Closest opposing cube faces in the actual closing direction. The
    # support function accounts for rotation of the 50 mm cube (wxyz).
    axis = torch.nn.functional.normalize(a - b, dim=1)
    q = st[:, 12:16]
    v = q[:, 1:]
    t = 2 * torch.linalg.cross(v, axis)
    local = axis - q[:, :1] * t + torch.linalg.cross(v, t)
    radius = (0.025 * local.abs().sum(1) if support is None else support) + pad_half
    pad_offsets = torch.stack((a - c, b - c), 1)
    directions = torch.stack((axis, -axis), 1)
    gaps = pad_offsets - (directions * radius[:, None, None])
    pair = (gaps.square().sum(2).mean(1) + 1.0e-8).sqrt()
    center = (a + b) * 0.5 - c
    # A closed hand over the top face cannot descend through the block.
    shortfall = (radius - 0.5 * (a - b).norm(dim=1)).relu()
    over = torch.sigmoid((center[:, 2] - 0.018) / 0.006)
    approach = (
        2 * torch.exp(-18 * pair)
        + 1.5 * torch.exp(-65 * pair)
        - 1.5 * over * torch.tanh(shortfall / 0.012)
    )
    # Smooth load response remains informative between light and firm grip.
    grip = loads.prod(1)
    err = (goal - c).norm(dim=1)
    advance = (goal - prev[:, 9:12]).norm(dim=1) - err
    height = ((c[:, 2] - start_z) / (0.155 - start_z)).clamp(0, 1)
    precise = torch.exp(-(err / 0.042).square())
    still = torch.exp(-st[:, 25:28].square().sum(1) / 0.01)
    centered = torch.exp(-32 * pair)
    lateral_slip = (center.square().sum(1) / 0.030**2).clamp(max=2.0)
    carry = (
        height * (3.0 + 2.0 * centered)
        + 4 * torch.exp(-10 * err)
        + precise * (5.0 + 3.0 * still)
    )
    return (
        approach
        + grip * (0.6 + carry + 30.0 * advance - 0.3 * lateral_slip)
        - 0.04 * (act - pa).square().sum(1)
        - 0.0003 * st[:, 16:23].square().sum(1)
    )


class StudyLift(TableLift):
    """Keep the exact same reward value when ablating the contact-force derivative."""

    force_grad = True

    def reset(self, **kwargs: object) -> tuple[torch.Tensor, dict]:
        """Use the same initial batch in seeded APG and implicit PPO resets."""
        if kwargs.get("seed") is None:
            kwargs["seed"] = self._seed
        return super().reset(**kwargs)

    def _reward(self, prev, st, parts, act, pa, loads):
        return _lift_objective(
            prev,
            st,
            parts,
            act,
            pa,
            loads if self.force_grad else loads.detach(),
            self.goal,
            0.004 if self.robot == "panda" else 0.005,
        )


def _pin_forces(c: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
    # Geometry determines discrete membership only. Sort before reduction so
    # GPU slot assignment does not alter the order of the load sum.
    with torch.no_grad():
        z = c[:, :, 3]
        delta = c[:, :, 2] - st[:, 10:11]
        above = z > 0.02505
        wall = (z > 0.001) & (z < 0.02505)
        mask = torch.stack([above & (delta > 0.002), above & (delta < -0.002), wall], 2)
    f = torch.where(mask, c[:, :, 16:17], 0.0).sort(dim=1).values.sum(1)
    return f / (f + f.new_tensor([1.0, 1.0, 3.0]))


def _pin_tip_mm(st: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Lateral offset at the bottom of the 50 mm shaft using its wxyz attitude."""
    w, x, y, z = st[:, 12:16].unbind(1)
    axis_xy = 2 * torch.stack((x * z + w * y, y * z - w * x), 1)
    return (st[:, 9:11] - target[:2]) * 1000 - 25 * axis_xy


def _sliding_rows(
    native: torch.Tensor, worlds: int, scales: tuple[float, ...]
) -> torch.Tensor:
    """Assign fixed friction strata without consuming the reset generator."""
    if not scales or any(not isfinite(s) or s <= 0 for s in scales):
        raise ValueError("Sliding friction scales must be finite and positive")
    rows = native.expand(worlds, -1, -1).clone(memory_format=torch.contiguous_format)
    factors = native.new_tensor(scales)
    index = torch.arange(worlds, device=native.device) % len(scales)
    rows[:, :, 0] *= factors[index, None]
    return rows


class StudyPin(PandaPin):
    """Include terminal-substep grip and bore forces in the insertion objective."""

    force_grad = True
    robust = False

    def __init__(
        self,
        num_envs: int = 256,
        precision_mode: str = "fp32_refined",
        seed: int = 0,
        device: str = "cuda:0",
        *,
        cylinder: bool = False,
        variant: str = "original",
        friction_scales: tuple[float, ...] = (1.0,),
    ) -> None:
        if variant not in ("original", "r13"):
            raise ValueError("Expected original or r13 for the ordinary pin")
        self.robust = variant == "r13"
        if self.robust:
            self.obs_dim = PandaPin.obs_dim + 4
        super().__init__(num_envs, precision_mode, seed, device, cylinder=cylinder)
        self.friction_scales = friction_scales
        if friction_scales != (1.0,):
            import warp as wp

            model = self.adjoint._mw
            field = model.geom_friction
            rows = _sliding_rows(wp.to_torch(field), num_envs, friction_scales)
            model.geom_friction = wp.from_torch(rows, dtype=field.dtype)
            self.sync_model_from_mjwarp()

    def _cmd(self, a):
        if not self.robust:
            return super()._cmd(a)
        # Slow entry until the free pin has actually passed the chamfer.
        # Keep a signed command and the original stroke and cruising speed.
        depth = (0.05 - self._phys_state[:, 11]) * 1000
        rate = 0.13 + 0.32 * torch.sigmoid((depth - 0.6) / 0.16)
        return (self.feed + rate * a[:, 2]).clamp(0, 26.6)

    def _obs(self, x, feed, t, prev):
        base = super()._obs(x, feed, t, prev)
        if not self.robust:
            return base
        depth = (0.05 - x[:, 11]) * 1000
        # The tip starts 2 mm above the opening. Distinguish a stalled pin
        # from a stationary hand without revealing the friction coefficient.
        lag = feed - (depth + 2)
        extra = torch.stack((torch.tanh(depth), lag), 1)
        return torch.cat((base, _pin_tip_mm(x, self.target), extra), 1)

    def reset(self, **kwargs: object) -> tuple[torch.Tensor, dict]:
        """Use the same initial batch in seeded APG and implicit PPO resets."""
        if kwargs.get("seed") is None:
            kwargs["seed"] = self._seed
        return super().reset(**kwargs)

    def _control_reward(self, x, st, a, prev, contacts):
        support = _pin_forces(contacts, st)
        if not self.force_grad:
            support = support.detach()
        grip = support[:, 0] * support[:, 1]
        depth = (0.05 - st[:, 11]) * 1000
        lateral = (st[:, 9:11] - self.target[:2]).norm(dim=1) * 1000
        # Preserve the base depth, alignment, tilt and holding terms. A small
        # contact cost distinguishes hard lateral loading from free advancement.
        seat = torch.exp(-2 * lateral) * torch.exp(-(depth - 25.0).abs())
        reward = (
            self._reward(x, st, a, prev)
            + (0.35 + 1.5 * seat) * grip
            - 0.40 * support[:, 2]
        )
        if self.robust:
            # Center the measured tip before entry. The straight shaft has
            # 57 micrometers of radial clearance and a 0.2 mm chamfer.
            tip = _pin_tip_mm(st, self.target)
            entry = torch.sigmoid((0.6 - depth) / 0.25)
            eccentricity = torch.log1p((tip / 0.257).square().sum(1))
            lag = self._cmd(a) - (depth + 2)
            stall = torch.nn.functional.softplus((lag - 2.5) / 0.4)
            advance = (x[:, 11] - st[:, 11]) * 1000
            reward = (
                reward
                - 2.5 * entry * eccentricity
                - 0.8 * torch.log1p(stall.square())
                + 1.5 * torch.tanh(advance / 0.25)
                + 2.0 * depth / 25
            )
        return reward


def _fixture_load(z: torch.Tensor, normal: torch.Tensor) -> torch.Tensor:
    """Sum normal loads on the bore and bottom, excluding the opposing finger pads."""
    return torch.where(z <= 0.02505, normal, 0.0).sort(dim=-1).values.sum(-1)


class ForcePin(StudyPin):
    """Force-aware insertion with a randomized 5–10 N limit on fixture load."""

    obs_dim = StudyPin.obs_dim + 2

    def __init__(self, num_envs: int, *, seed: int = 0) -> None:
        super().__init__(num_envs, seed=seed)
        self.load = torch.zeros_like(self.peak)
        self.limit = torch.zeros_like(self.peak)

    def _sample_initial_state(self, count, generator=None):
        rng = generator or self._reset_rng
        x = super()._sample_initial_state(count, rng)
        self.next_limit = 5 + 5 * torch.rand(count, device=self.device, generator=rng)
        return x

    def _reset_task_buffers(self, reset_mask):
        super()._reset_task_buffers(reset_mask)
        if reset_mask is None:
            self.limit = self.next_limit
            self.load = torch.zeros_like(self.peak)
        else:
            self.limit = torch.where(reset_mask, self.next_limit, self.limit)
            self.load = torch.where(reset_mask, 0.0, self.load)

    def _extra_checkpoint_tensors(self):
        return (*super()._extra_checkpoint_tensors(), self.load, self.limit)

    def _restore_extra_checkpoint_tensors(self, extra):
        super()._restore_extra_checkpoint_tensors(extra[:-2])
        self.load, self.limit = extra[-2:]

    def _load_metrics(self, samples: torch.Tensor) -> dict[str, torch.Tensor]:
        self.load = _fixture_load(samples[..., 1], samples[..., 2]).amax(0)
        return dict(load_n=self.load, limit_n=self.limit)

    def _obs(self, x, feed, t, prev):
        base = super()._obs(x, feed, t, prev)
        return torch.cat((base, torch.stack((self.load, self.limit), 1) / 10), 1)

    def _control_reward(self, x, st, a, prev, contacts):
        end = _fixture_load(contacts[..., 3], contacts[..., 16])
        if not self.force_grad:
            end = end.detach()
        # Peak is a detached safety cost. The end-of-step overload also
        # backpropagates through the solver without retaining 28 contact maps.
        overload = (self.load - self.limit).relu() + (end - self.limit).relu()
        return super()._control_reward(x, st, a, prev, contacts) - 0.1 * overload
