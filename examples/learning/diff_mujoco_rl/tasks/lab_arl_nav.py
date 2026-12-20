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
"""ARL Robot 1 flight to a goal through a room of box obstacles."""

# Task, controller and motor equations adapted from Isaac Lab. See models/IsaacLab_v3_LICENSE.
from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn.functional import normalize

from ._lab_model import _model
from ._lab_reward import boundary
from ._models import _ASSETS, _rot
from .lab_arl import _ARL

__all__ = ["make_env", "TASK_SPEC"]

_ROOM = (12.0, 8.0, 6.0)
_FLOOR_OFFSET = 3.0
# Full sizes and centre ranges as fractions of the room, six walls first.
_WALLS = (
    ((12.0, 0.2, 6.0), (0.5, 1.0, 0.5)),
    ((12.0, 0.2, 6.0), (0.5, 0.0, 0.5)),
    ((0.2, 8.0, 6.0), (0.0, 0.5, 0.5)),
    ((0.2, 8.0, 6.0), (1.0, 0.5, 0.5)),
    ((12.0, 8.0, 0.2), (0.5, 0.5, 0.0)),
    ((12.0, 8.0, 0.2), (0.5, 0.5, 1.0)),
)
_KINDS = (
    ((0.1, 1.2, 3.0), (0.3, 0.05, 0.05), (0.85, 0.95, 0.95)),
    ((0.1, 0.5, 0.5), (0.3, 0.05, 0.05), (0.85, 0.9, 0.9)),
    ((0.1, 1.0, 1.0), (0.3, 0.05, 0.05), (0.85, 0.9, 0.9)),
    ((0.4, 0.4, 0.4), (0.3, 0.05, 0.05), (0.85, 0.9, 0.9)),
    ((0.1, 0.1, 2.0), (0.3, 0.05, 0.05), (0.85, 0.9, 0.9)),
)
_SLOTS = 40
_MIN_ACTIVE, _MAX_ACTIVE, _LEVELS = 20, 40, 10
# Bounding sphere of the airframe and propellers.
_RADIUS = 0.2
_MARGIN = 0.5
_RAYS = (18, 32)
_MAX_DEPTH = 10.0
_STATE_DIM = 16


class _ARLNav(_ARL):
    """Fly to a goal behind randomly placed boxes using velocity commands.

    The walls and obstacles do not move, and an episode ends at the first
    touch, so they are kept outside the physics model: a touch is detected
    from the distance between the airframe sphere and the boxes, and the
    depth image is cast against the same boxes.
    """

    obs_dim = _STATE_DIM + _RAYS[0] * _RAYS[1]
    action_dim = 3

    def __init__(self, n: int, precision: str, seed: int) -> None:
        xml = (_ASSETS / "lab_arl.xml").read_text()
        self._bind(
            xml,
            n,
            precision,
            seed,
            dt=0.01,
            repeat=10,
            limit=100,
            ncon=4,
            nj=16,
            model=_model(xml),
            iterations=100,
        )
        new = self._initial.new_tensor
        self._mix = new(
            [
                [-0.13, -0.13, 0.13, 0.13],
                [-0.13, 0.13, 0.13, -0.13],
                [-0.07, 0.07, -0.07, 0.07],
            ]
        )
        allocation = torch.cat((torch.ones_like(self._mix[:1]), self._mix), 0)
        self._allocation_inv = torch.linalg.inv(allocation)
        self._mass = float(self.mj_model.body_mass[1])
        self._weight = new([0.0, 0.0, 9.81 * self._mass])
        self._inertia = new(self.mj_model.body_inertia[1])
        self._gains = new(
            [
                [[2.5, 2.5, 1.5], [3.5, 3.5, 2.0]],
                [[1.6, 1.6, 0.25], [1.85, 1.85, 0.4]],
                [[0.4, 0.4, 0.075], [0.5, 0.5, 0.09]],
            ]
        )
        room = new(_ROOM)
        lift = new([0.0, 0.0, _FLOOR_OFFSET])
        kinds = [_KINDS[i % len(_KINDS)] for i in range(_SLOTS)]
        self._half = 0.5 * new([w[0] for w in _WALLS] + [k[0] for k in kinds])
        self._wall_pos = (new([w[1] for w in _WALLS]) - 0.5) * room + lift
        self._low = (new([k[1] for k in kinds]) - 0.5) * room + lift
        self._high = (new([k[2] for k in kinds]) - 0.5) * room + lift
        boxes = len(_WALLS) + _SLOTS
        self._box_pos = self._initial.new_zeros((n, boxes, 3))
        self._box_rot = torch.eye(3, device=self.device).repeat(n, boxes, 1, 1)
        self._box_on = torch.ones((n, boxes), dtype=torch.bool, device=self.device)
        self.target = self._initial.new_zeros((n, 3))
        self.level = torch.zeros(n, dtype=torch.long, device=self.device)
        self.fixed_level: int | None = None
        self._ended_close = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._ended_crash = torch.zeros(n, dtype=torch.bool, device=self.device)
        rows, cols = _RAYS
        u = ((torch.arange(cols, device=self.device) + 0.5) / cols - 0.5) * (
            0.36 / 0.193
        )
        v = ((torch.arange(rows, device=self.device) + 0.5) / rows - 0.5) * (
            0.21 / 0.193
        )
        # Rays leave the camera along body x with unit forward component.
        self._ray = torch.stack(
            (
                torch.ones((rows, cols), device=self.device),
                -u.expand(rows, cols),
                -v[:, None].expand(rows, cols),
            ),
            -1,
        ).reshape(-1, 3)
        self._camera = new([0.15, 0.0, 0.04])
        self.reset(seed=seed)

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> Tensor:
        rng = self._draw_generator(generator)
        u = torch.empty((count, 12), device=self.device).uniform_(
            -1.0, 1.0, generator=rng
        )
        pos = torch.stack(
            (-4.75 + 0.25 * u[:, 0], 3.0 * u[:, 1], 3.0 + 2.0 * u[:, 2]), 1
        )
        half = u[:, 3] * (math.pi / 12.0)
        zero = torch.zeros_like(half)
        quat = torch.stack((half.cos(), zero, zero, half.sin()), 1)
        omega = (u[:, None, 9:12] @ _rot(quat)).squeeze(1)
        return torch.cat((pos, quat, u[:, 6:9] * 0.2, omega * 0.2), 1)

    def _reset_task_buffers(self, reset_mask: Tensor | None) -> None:
        rng = self._draw_generator(None)
        n, device = self.num_envs, self.device

        def draw(*shape: int) -> Tensor:
            return torch.rand(shape, device=device, generator=rng)

        tau = 0.05 + 0.03 * draw(n, 4)
        coef = 9.26312e-6 + 9.0e-6 * draw(n, 4)
        mix = draw(n, 3, 3)
        gains = self._gains[:, 0] + mix * (self._gains[:, 1] - self._gains[:, 0])
        u = draw(n, 3)
        target = torch.stack(
            (4.0 + u[:, 0], 6.0 * u[:, 1] - 3.0, 1.0 + 4.0 * u[:, 2]), 1
        )
        if reset_mask is None:
            level = self.level
            mask = torch.ones(n, dtype=torch.bool, device=device)
        else:
            mask = reset_mask
            step = (
                self._ended_close.long()
                - (self._ended_crash & ~self._ended_close).long()
            )
            level = torch.where(
                mask, (self.level + step).clamp(0, _LEVELS - 1), self.level
            )
        if self.fixed_level is not None:
            level = torch.full_like(level, self.fixed_level)
        active = (
            _MIN_ACTIVE + level.float() / _LEVELS * (_MAX_ACTIVE - _MIN_ACTIVE)
        ).long()
        order = draw(n, _SLOTS).argsort(1).argsort(1)
        on = order < active[:, None]
        pos = self._low + draw(n, _SLOTS, 3) * (self._high - self._low)
        quat = normalize(
            torch.randn((n, _SLOTS, 4), device=device, generator=rng), dim=-1
        )
        rot = _rot(quat.reshape(-1, 4)).view(n, _SLOTS, 3, 3)
        walls = len(_WALLS)
        box_pos = torch.cat((self._wall_pos.expand(n, -1, -1), pos), 1)
        box_rot = torch.cat((self._box_rot[:, :walls], rot), 1)
        box_on = torch.cat((self._box_on[:, :walls], on), 1)
        if reset_mask is None:
            self._tau, self._coef, self._thrust = tau, coef, 40000.0 * coef
            self._kv, self._kr, self._kw = gains.unbind(1)
            self._issued = torch.zeros_like(self._prev_action)
            self.target, self.level = target, level
            self._box_pos, self._box_rot, self._box_on = box_pos, box_rot, box_on
            return
        m1, m3, m4 = mask[:, None], mask[:, None, None], mask[:, None, None, None]
        self._tau = torch.where(m1, tau, self._tau)
        self._coef = torch.where(m1, coef, self._coef)
        self._thrust = torch.where(m1, 40000.0 * coef, self._thrust)
        self._kv = torch.where(m1, gains[:, 0], self._kv)
        self._kr = torch.where(m1, gains[:, 1], self._kr)
        self._kw = torch.where(m1, gains[:, 2], self._kw)
        self._issued = torch.where(m1, torch.zeros_like(self._issued), self._issued)
        self.target = torch.where(m1, target, self.target)
        self.level = level
        self._box_pos = torch.where(m3, box_pos, self._box_pos)
        self._box_rot = torch.where(m4, box_rot, self._box_rot)
        self._box_on = torch.where(m1, box_on, self._box_on)

    def _extra_checkpoint_tensors(self) -> tuple[Tensor, ...]:
        return (
            self._tau,
            self._coef,
            self._thrust,
            self._kv,
            self._kr,
            self._kw,
            self.target,
            self.level,
            self._box_pos,
            self._box_rot,
            self._box_on,
        )

    def _restore_extra_checkpoint_tensors(self, extra: tuple[Tensor, ...]) -> None:
        (
            self._tau,
            self._coef,
            self._thrust,
            self._kv,
            self._kr,
            self._kw,
            self.target,
            self.level,
            self._box_pos,
            self._box_rot,
            self._box_on,
        ) = extra
        self._issued = self._prev_action

    @staticmethod
    def _command(action: Tensor) -> Tensor:
        """Map the policy output to forward speed, climb speed and yaw rate."""
        a = action.clamp(-1.0, 1.0)
        speed = a[:, 0] + 1.0
        tilt = (3.14 / 4.0) * a[:, 1]
        return torch.stack(
            (
                speed * tilt.cos(),
                torch.zeros_like(speed),
                speed * tilt.sin(),
                a[:, 2] * (3.14 / 3.0),
            ),
            1,
        )

    def _wrench(self, x: Tensor, command: Tensor) -> Tensor:
        """Lee velocity controller: collective thrust and body torque."""
        rot = _rot(x[:, 3:7])
        yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        roll = torch.atan2(rot[:, 2, 1], rot[:, 2, 2])
        sin_pitch = (-rot[:, 2, 0]).clamp(-1.0, 1.0)
        cos_pitch = (1.0 - sin_pitch.square()).clamp_min(0.0).sqrt()
        cy, sy = yaw.cos(), yaw.sin()
        velocity = torch.stack(
            (
                cy * command[:, 0] - sy * command[:, 1],
                sy * command[:, 0] + cy * command[:, 1],
                command[:, 2],
            ),
            1,
        )
        force = self._kv * (velocity - x[:, 7:10]) * self._mass
        force = force + self._weight
        thrust = (force * rot[:, :, 2]).sum(1)
        b3 = force / (force.norm(dim=1, keepdim=True) + 1e-12)
        heading = torch.stack((cy, sy, torch.zeros_like(cy)), 1)
        b2 = torch.linalg.cross(b3, heading)
        b2 = b2 / (b2.norm(dim=1, keepdim=True) + 1e-12)
        b1 = torch.linalg.cross(b2, b3)
        error = rot.transpose(1, 2) @ torch.stack((b1, b2, b3), 2)
        skew = error.transpose(1, 2) - error
        tilt = 0.5 * torch.stack((-skew[:, 1, 2], skew[:, 0, 2], -skew[:, 0, 1]), 1)
        rate = command[:, 3]
        spin = torch.stack(
            (
                -sin_pitch * rate,
                roll.sin() * cos_pitch * rate,
                (roll.cos() * cos_pitch * rate).clamp(-math.pi / 3, math.pi / 3),
            ),
            1,
        )
        omega = x[:, 10:13]
        torque = (
            -self._kr * tilt
            - self._kw * (omega - spin)
            + torch.linalg.cross(omega, self._inertia * omega)
        )
        return torch.cat((thrust[:, None], torque), 1)

    def _advance(self, x: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        self._issued = action
        command = self._command(action)
        for _ in range(self.control_substeps):
            desired = self._wrench(x, command) @ self._allocation_inv.T
            u = self._motor(desired.clamp(0.1, 10.0))
            rot = _rot(x[:, 3:7])
            force = rot[:, :, 2] * u.sum(1, keepdim=True)
            moment = (rot @ (u @ self._mix.T).unsqueeze(-1)).squeeze(-1)
            x, contacts = self.adjoint.step(
                x, None, torch.cat((force, moment), 1)[:, None, :]
            )
        return x, contacts

    def _clearance(self, pos: Tensor) -> Tensor:
        """Gap between the airframe sphere and the nearest wall or obstacle."""
        local = (
            (pos[:, None, :] - self._box_pos).unsqueeze(-2) @ self._box_rot
        ).squeeze(-2)
        q = local.abs() - self._half
        outside = (q.clamp_min(0.0).square().sum(-1) + 1e-12).sqrt()
        distance = outside + q.max(-1).values.clamp_max(0.0)
        distance = torch.where(self._box_on, distance, _MAX_DEPTH)
        return distance.min(1).values - _RADIUS

    @torch.no_grad()
    def _depth(self, x: Tensor) -> Tensor:
        """Depth along the camera axis on a coarse pinhole grid."""
        out = []
        for i in range(0, x.shape[0], 1024):
            s = slice(i, i + 1024)
            rot = _rot(x[s, 3:7])
            eye = x[s, :3] + (rot @ self._camera).squeeze(-1)
            frame = self._box_rot[s].transpose(2, 3)
            origin = (
                frame @ (eye[:, None, :] - self._box_pos[s]).unsqueeze(-1)
            ).squeeze(-1)
            ray = torch.einsum("nbij,rj->nbri", frame @ rot[:, None], self._ray)
            ray = torch.where(ray.abs() < 1e-9, 1e-9, ray)
            a = (-self._half[None, :, None] - origin[:, :, None]) / ray
            b = (self._half[None, :, None] - origin[:, :, None]) / ray
            near = torch.minimum(a, b).max(-1).values
            far = torch.maximum(a, b).min(-1).values
            hit = (far >= near.clamp_min(0.0)) & self._box_on[s, :, None]
            depth = torch.where(hit, near.clamp_min(0.0), _MAX_DEPTH)
            out.append(depth.min(1).values.clamp_max(_MAX_DEPTH))
        depth = torch.cat(out) / _MAX_DEPTH
        return torch.where(depth < 0.02, -1.0, depth)

    def _compute_obs(
        self, phys_state: Tensor, xpos: Tensor, xmat: Tensor, con_out: Tensor
    ) -> Tensor:
        x = phys_state
        rot = _rot(x[:, 3:7])
        to_goal = ((self.target - x[:, :3]).unsqueeze(1) @ rot).squeeze(1)
        distance = to_goal.norm(dim=1, keepdim=True)
        roll = torch.atan2(rot[:, 2, 1], rot[:, 2, 2])
        pitch = torch.asin((-rot[:, 2, 0]).clamp(-1.0, 1.0))
        linear = (x[:, None, 7:10] @ rot).squeeze(1)
        return torch.cat(
            (
                to_goal / (distance + 1e-8),
                distance,
                roll[:, None],
                pitch[:, None],
                linear,
                x[:, 10:13],
                self._command(self._issued),
                self._depth(x),
            ),
            1,
        )

    def _compute_reward_and_done(
        self,
        prev_state: Tensor,
        next_state: Tensor,
        xpos: Tensor,
        xmat: Tensor,
        action: Tensor,
        prev_action: Tensor,
        con_out: Tensor,
        step_count: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, dict]:
        x = next_state
        clearance = self._clearance(x[:, :3])
        crash = clearance < 0.0
        timeout = step_count >= self.max_episode_steps
        to_goal = self.target - x[:, :3]
        dist2 = to_goal.square().sum(1)
        distance = (dist2 + 1e-12).sqrt()
        toward = (x[:, 7:10] * to_goal).sum(1) / (distance + 1e-8)
        weight = 1.0 + self.level.float() / _LEVELS
        score = weight * (
            2.0 * torch.exp(-dist2 / 49.0)
            + 4.0 * torch.exp(-dist2 / 0.25)
            + 0.5 * toward
        )
        cost = (
            0.05 * ((action - prev_action).square() + action.square()).sum(1)
            + 100.0 * crash.float()
            # Smooth counterpart of the touch termination.
            + 10.0 * boundary(clearance, _MARGIN, 0.0)
        )
        close = distance.detach() < 1.5
        self._ended_close, self._ended_crash = close, crash
        return (
            (score - cost) * 0.1,
            crash,
            timeout,
            {
                "success": timeout & ~crash & close,
                "metrics": {
                    "distance": distance.detach(),
                    "level": self.level.float(),
                },
            },
        )


TASK_SPEC = {"hidden": (256, 128, 64)}


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> _ARLNav:
    """Build the ARL obstacle flight environment.

    Args:
        num_envs: Number of parallel worlds.
        precision_mode: Suite adjoint precision preset.
        seed: Initial reset seed.

    Returns:
        A vectorized aerial navigation environment.
    """
    return _ARLNav(num_envs, precision_mode, seed)
