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

"""M16 thread entry with the Factory geometric score and an independent retention test."""

from __future__ import annotations

from math import pi
from typing import Any

import torch

from .perturbed_assembly import PerturbedAssembly

__all__ = ["P0Nut"]


def _factory_terms(
    base_error: torch.Tensor,
    axis_error: torch.Tensor,
    yaw: torch.Tensor,
    pitch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate Isaac Lab v3.0.0 NutThread in the fixed bolt's world-aligned frame."""
    xy = base_error[:, :2].norm(dim=1)
    z = base_error[:, 2]
    centered = xy < 0.0025
    engaged = centered & (z < 0.5 * pitch)
    valid = centered & (z < 0.375 * pitch) & (yaw < 0)
    # Four evenly spaced points on a 50 mm segment through each geometric base.
    outer = 0.025 * axis_error
    offsets = torch.stack((-outer, -outer / 3, outer / 3, outer), 1)
    distance = (base_error[:, None] + offsets).norm(dim=2).mean(1)

    def kernel(a: float, b: float) -> torch.Tensor:
        # Stable even when an ejected workpiece is far outside the workspace.
        t = torch.exp(-a * distance)
        return t / (1 + b * t + t.square())

    score = kernel(100, 2) + kernel(500, 2) + kernel(1500, 0)
    return valid, score + engaged + valid, xy


def _seating_bonus(
    position: torch.Tensor,
    previous: torch.Tensor,
    base: torch.Tensor,
    pitch: torch.Tensor,
    turn: torch.Tensor,
    yaw: torch.Tensor,
    drive_z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Balance the two depth margins on the measured workpiece."""
    # Factory checks the base below the hand, whereas the original one-turn
    # check uses the carrier. Their intersection for upright M16 is just
    # -0.35 to -0.25 mm. A tilted part changes the available upper margin.
    z = position[:, 2]
    lower = z + 0.00035
    upper = 0.375 * pitch - base[:, 2]
    error = 0.5 * (lower - upper)
    drift = z - previous[:, 2]
    # Center the grip and the true nut base. A tilted tool can center one
    # while the other moves away. Keep an inward gradient off the axis.
    lateral = (position[:, :2] / 0.00065).square().sum(1)
    lateral = lateral + (base[:, :2] / 0.00065).square().sum(1)
    angle = ((turn - 2 * pi) / (0.2 * pi)).square()
    # A smooth, periodic lead-in to the signed wrist test avoids an angle
    # discontinuity and only earns substantial credit near one turn.
    aligned = torch.sigmoid(-yaw.sin() / 0.12)
    quality = (0.5 + 0.5 * aligned) / (1 + angle + 0.5 * lateral)

    def agreement(distance: torch.Tensor) -> torch.Tensor:
        return (1 + (distance / 0.0001).square()).reciprocal()

    # The legacy hold term treats any push below the one-turn zero as
    # overtravel. Include the requested axial displacement on its 32-step
    # horizon, since tool compliance initially hides motion of the carrier.
    forecast = error + 12 * drift + 32 * drive_z
    seat = 0.7 * agreement(error) + 0.3 * agreement(forecast)
    # An over-deep part can still earn both original binary milestones.
    excess = (-lower / 0.0001).relu()
    reward = (
        2 * quality * seat
        - 0.35 * torch.log1p(excess.square())
        - 0.25 * torch.log1p(lateral)
    )
    return reward, error


class P0Nut(PerturbedAssembly):
    """Limit spindle speed during free approach while keeping both drives independent.

    The reduced Panda tool, free carrier, ten 1 ms physics steps, action and
    observation layouts and exogenous disturbances match PerturbedAssembly.
    The physical hand yaw and geometric base determine the instantaneous
    isaac_valid and the timeout isaac_success. The original success still
    requires eight consecutive valid samples of the one-turn test.

    The isaac_reward entry reports the Factory keypoints and gates. FORGE
    approximates the force penalty with CAD normal load because this tool
    has no wrist sensor. Training additionally retains the differentiable
    R13 threading and hold objective. This transfers the original geometric
    score to the local M16 CAD assembly. With refinement enabled, an
    additional reward favors both depth margins, centering and short-term
    stability. Observations, dynamics and both pass criteria are unchanged.
    """

    refinement = False

    def __init__(
        self,
        task: str,
        num_envs: int,
        seed: int = 11,
        device: str = "cuda:0",
        condition: str = "mixed",
        refinement: bool = False,
        **kwargs: Any,
    ) -> None:
        if task not in ("nut", "forge_nut"):
            raise ValueError("P0Nut requires nut or forge_nut")
        self.refinement = refinement
        super().__init__(
            task, num_envs, seed=seed, device=device, condition=condition, **kwargs
        )

    def _action_to_ctrl(self, action):
        # Compare the measured spindle angle to the turn accumulated inside
        # the thread. Above the entrance, a large phase lead can put the nut
        # on the opposite flank. At 40 degrees this is 0.22 mm of M16 lead.
        # Reduce the rate smoothly in that regime, leaving both directions
        # available. Zero input never advances the spindle.
        clearance = self._phys_state[:, self.j + 2] - self.goal[2] - self.parts.travel
        free = torch.sigmoid((clearance - 0.0001) / 0.000025)
        lead_deg = (self._phys_state[:, self.arm_dof] - self.turn).abs() * 180 / pi
        gain = 1 - 0.95 * torch.sigmoid((lead_deg - 40) / 3) * free
        drive = torch.cat(
            (action[:, :3], action[:, 3:4] * gain[:, None], action[:, 4:]), 1
        )
        return super()._action_to_ctrl(drive)

    def _compute_reward_and_done(
        self,
        prev_state,
        next_state,
        xpos,
        xmat,
        action,
        prev_action,
        con_out,
        step_count,
    ):
        retention, terminated, truncated, info = super()._compute_reward_and_done(
            prev_state, next_state, xpos, xmat, action, prev_action, con_out, step_count
        )
        hand = int(self.mj_model.jnt_bodyid[self.arm_dof])
        carrier = int(self.mj_model.jnt_bodyid[self.j])
        # The mesh is expressed about the nut base and carried 68 mm below
        # the grip. The packed bolt tip is one pitch above the local zero.
        # Factory's target is 1.5 pitches below that tip, even on a tilted nut.
        axis = xmat[:, carrier, :, 2]
        axis_error = torch.cat((axis[:, :2], axis[:, 2:] - 1), 1)
        pitch = self.parts.pitch
        offset = xpos[:, carrier] - self.goal - self.parts.offset[2] * axis_error
        target = self.parts.travel - 1.5 * pitch
        base = torch.cat((offset[:, :2], offset[:, 2:] - target[:, None]), 1)
        # Isaac Lab 3 returns signed atan2 by default, so Factory's >235 deg
        # wrap has no effect. Evaluate the physical EE yaw directly.
        yaw = torch.atan2(xmat[:, hand, 1, 0], xmat[:, hand, 0, 0])
        valid, factory_score, xy = _factory_terms(base, axis_error, yaw, pitch)
        tcp = xpos[:, hand] + 0.1029 * xmat[:, hand, :, 2]
        spindle_error = self.command[:, 1] - next_state[:, self.arm_dof]
        score = factory_score
        if self.sensed:
            load = torch.stack(self.loads).amax(0)
            pos_error = (
                torch.cat((0.0012 * action[:, :2], self.command[:, :1]), 1)
                + self.goal
                - tcp
            )
            tracking = pos_error.norm(dim=1) / 0.02 + spindle_error.abs() / 0.097
            score = (
                score
                - 0.001 * tracking
                - 0.1 * (action - prev_action).norm(dim=1)
                - 0.05 * (load - self.limit).relu()
            )
        info.update(
            isaac_valid=valid,
            isaac_success=valid & truncated,
            isaac_reward=score.detach(),
            factory_reward=factory_score.detach(),
            retention_reward=retention.detach(),
            isaac_z_m=base[:, 2].detach(),
            isaac_xy_m=xy.detach(),
            isaac_yaw_rad=yaw.detach(),
            grip_slip_m=(xpos[:, carrier, 2] - tcp[:, 2]).detach(),
            servo_error_m=(tcp[:, 2] - self.goal[2] - self.command[:, 0]).detach(),
            spindle_error_rad=spindle_error.detach(),
        )
        # Scale the larger legacy hold reward (about 60 at timeout) to the
        # order of the two binary Factory milestones.
        reward = score + 0.03 * retention
        if self.refinement:
            bonus, error = _seating_bonus(
                next_state[:, self.j : self.j + 3] - self.goal,
                prev_state[:, self.j : self.j + 3] - self.goal,
                base,
                pitch,
                self.turn,
                yaw,
                self._drive_z,
            )
            info.update(
                refinement_reward=bonus.detach(), seating_error_m=error.detach()
            )
            reward = reward + bonus
        return reward, terminated, truncated, info
