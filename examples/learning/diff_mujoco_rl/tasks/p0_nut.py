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

from math import exp, log1p, pi
from typing import Any

from gymnasium.spaces import Box
import torch

from .cad_assembly import _wrap, _yaw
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


def _persistence_terms(
    step: torch.Tensor,
    error: torch.Tensor,
    drift: torch.Tensor,
    drive_z: torch.Tensor,
    drive_angle: torch.Tensor,
    pitch: torch.Tensor,
    turn: torch.Tensor,
    lateral: torch.Tensor,
    milestones: torch.Tensor,
    bonus: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Value a stable handover at step 450 and a further 150 steps of retention.

    Error is signed distance above the center of the overlap. Measure drift on
    the carrier, which can descend while the commanded tool rises. A separate
    continued-drive scenario converts spindle lead to pitch-equivalent travel.
    Neither prediction enters the controller or either success test.
    """
    ramp = ((step - 300) / 130).clamp(0, 1)
    late = ramp.square() * (3 - 2 * ramp)
    # Bound extrapolation away from the seat and after brief contacts.
    forecast = error + 0.00030 * torch.tanh(drift / 0.000002)
    demand = drive_z - pitch * drive_angle / (2 * pi)
    continued = forecast + 64 * demand
    alignment = 1 / (1 + lateral + ((turn - 2 * pi) / (0.2 * pi)).square())

    def band(distance: torch.Tensor) -> torch.Tensor:
        return (1 + (distance / 0.000060).square()).reciprocal()

    stable = alignment * (band(error) + band(forecast) + band(continued))
    # Keep continuous approach rewards and all force/safety costs. Avoid
    # paying a full binary milestone for every extra early frame.
    correction = late * stable - (1 - late) * (milestones + 0.6 * bonus)
    return correction, forecast


def _feed_scale(
    height: torch.Tensor,
    pitch: torch.Tensor,
    travel: torch.Tensor,
    turn: torch.Tensor,
    feed: torch.Tensor,
) -> torch.Tensor:
    """Slow positive feed ahead of the thread, preserving active withdrawal."""
    # An M16 turn advances one pitch. Leave more clearance for seating
    # only as the measured nut rotation approaches a full revolution.
    lead = travel - height - pitch * (turn / (2 * pi))
    margin = 0.00018 + 0.00022 * torch.sigmoid((turn - 5) / 0.3)
    track = torch.sigmoid((margin - lead) / 0.000060)
    depth = torch.sigmoid((height + 0.00024) / 0.000040)
    # Smoothly suppress only the unsafe direction. This stays monotone
    # through zero with a nonzero derivative, even for a jammed part.
    downward = 0.5 + 0.5 * feed / (feed.square() + 0.01).sqrt()
    return 1 - 0.9 * (1 - track * depth) * downward


def _spindle_cost(request: torch.Tensor) -> torch.Tensor:
    """Penalize cumulative windup before clamping at either command stop."""
    low = torch.nn.functional.softplus((-0.18 - request) / 0.04)
    high = torch.nn.functional.softplus((request - 7.73) / 0.04)
    return 0.01 * (low + high)


# Common, signed travel per unit action at 15 Hz, independent of thread state.
# 443 samples allow 7.09 mm and 10.63 rad, exceeding the furthest reset's
# 4 mm axial excursion and the single-turn target, before travel stops.
_AXIAL_STEP = 0.000016
_SPIN_STEP = 0.024


def _approach_cost(
    forecast: torch.Tensor,
    height: torch.Tensor,
    travel: torch.Tensor,
    pitch: torch.Tensor,
    turn: torch.Tensor,
    spindle: torch.Tensor,
    feed: torch.Tensor,
) -> torch.Tensor:
    """Price predicted overrun and excess pitch lead in both controller arms.

    Use measured motion for braking. Also check the unmodified axial request
    over eight samples at the common reference rate so a controller reversal
    cannot conceal continued pressure. No term sets the actuator command.
    """

    def excess(distance: torch.Tensor, scale: float) -> torch.Tensor:
        return torch.hypot(torch.ones_like(distance), distance.relu() / scale) - 1

    # Leave 20 um deadband around the overlap centre for static holding.
    brake = excess(-forecast - 0.000020, 0.000080)
    pressure = excess(8 * _AXIAL_STEP * feed - height - 0.000350, 0.000100)
    # Before entry, spinning the spindle without advancing the thread changes
    # the phase at engagement. Once engaged, one turn advances one pitch.
    # Allow seating clearance to grow towards the final turn.
    free = torch.sigmoid((height - travel - 0.0001) / 0.000040)
    free_spin = excess((spindle - turn).abs() - 0.45, 0.35)
    lead = travel - height - pitch * (turn / (2 * pi))
    clearance = 0.00018 + 0.00022 * torch.sigmoid((turn - 5) / 0.3)
    mismatch = excess(lead.abs() - clearance, 0.000180)
    return 0.12 * brake + 0.05 * pressure + 0.04 * torch.lerp(mismatch, free_spin, free)


def _timed_objective(
    step: torch.Tensor,
    state: torch.Tensor,
    valid: torch.Tensor,
    factory: torch.Tensor,
    base: torch.Tensor,
    yaw: torch.Tensor,
    pitch: torch.Tensor,
    error: torch.Tensor,
    turn: torch.Tensor,
    drift: torch.Tensor,
    lateral: torch.Tensor,
    spindle: torch.Tensor | None = None,
    seat_width_um: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pay for Factory success at 30 s, bounding optional retention credit.

    The progress component telescopes up to the original deadline. This
    prevents a slow approach or a late seat from accumulating hundreds of
    positive milestones. All physical quantities remain differentiable
    across steps within a rollout. Exact predicates only supply bonuses.
    """
    previous, eligibility = state.unbind(1)
    radial = base[:, :2].norm(dim=1)
    upper = 0.375 * pitch - base[:, 2]
    width = 0.000007 if seat_width_um is None else seat_width_um * 1e-6
    gate = (
        torch.sigmoid(upper / width)
        * torch.sigmoid((0.0025 - radial) / 0.00015)
        * torch.sigmoid(-yaw.sin() / 0.06)
    )
    # The two height margins have their common centre at error zero.
    # Use the measured drift to predict slip 8 samples ahead, or 24
    # samples for coordinated feed. Limit isolated impulse responses.
    lookahead = 8 if spindle is None or seat_width_um is not None else 24
    forecast = error + 0.00015 * torch.tanh(drift * lookahead / 0.00015)
    aligned = 1 / (1 + lateral + ((turn - 2 * pi) / (0.2 * pi)).square())

    def seat(distance: torch.Tensor) -> torch.Tensor:
        return 1 / (1 + (distance / 0.000060).square())

    rotation = 1 - ((turn / (2 * pi) - 1).square() + 0.0025).sqrt()
    depth = torch.log1p((error / 0.0006).square())
    phase = ((step - 320) / 130).clamp(0, 1)
    ramp = phase.square() * (3 - 2 * phase)
    if spindle is None:
        broad = 0.2 * (factory - valid.float()) + 0.5 * rotation - 0.1 * depth
        stable = aligned * (0.7 * seat(error) + 0.3 * seat(forecast))
        value = torch.lerp(broad, gate, ramp) + 0.5 * stable
    else:
        # The measured spindle is continuous across entry. Relying solely
        # on the in-thread angle can reward reversing above the bolt, as
        # this shifts the zero at which the accumulated turn begins.
        # Allow 0.04 free revolutions of lead. At exactly one spindle
        # revolution the signed wrist test has zero angular margin.
        shaft = 1 - ((spindle / (2 * pi) - 1.04).square() + 0.0025).sqrt()
        # Include the opposite depth margin in the smooth deadline score.
        # The actual Factory test and signed yaw condition are unchanged.
        lower = 2 * error + upper
        gate = gate * torch.sigmoid(lower / width)
        # A physical approach score gives dense feedback before the narrow
        # overlap becomes reachable. Preserve rotation and centering until
        # the deadline even if every terminal sigmoid is still saturated.
        center = torch.log1p(lateral)
        phase_score = shaft + 0.15 * rotation - 0.12 * depth - 0.05 * center
        stable = aligned * (0.5 * seat(error) + 0.5 * seat(forecast))
        if seat_width_um is None:
            value = phase_score + 0.5 * stable + ramp * gate
        else:
            # Avoid paying the sharp gate twice at the end of a short graph.
            # Keep a broad progress gradient before the measured handover.
            value = phase_score + 0.25 * stable + 0.20 * ramp * gate
    passed = valid.float()
    if seat_width_um is None:
        eligibility = torch.where(step == 450, 0.5 * (gate + passed), eligibility)
        progress = value - previous + (step == 450) * passed + (step == 449) * gate
    else:
        # Local continuous retention starts at 443. Give every one of the
        # eight samples credit, including those preceding a BPTT boundary.
        handover = ((step >= 443) & (step <= 450)) * (0.65 * gate + 0.35 * stable) / 8
        # Keep one hard bonus in total. Prioritize the upstream timeout at
        # 449 and retain the extra nominal 450 sample for the joint metric.
        milestones = 0.75 * (step == 449) + 0.25 * (step == 450)
        progress = value - previous + handover + milestones * passed
        eligibility = torch.where(step == 449, 0.5 * (gate + passed), eligibility)
    # The 150 post-deadline rewards total at most 1/4 of one hard
    # success. A late arrival cannot replace the deadline observation.
    hold = eligibility * stable * (0.25 / 150)
    return (
        64 * torch.where(step <= 450, progress, hold),
        torch.stack((value, eligibility), dim=1),
        forecast,
    )


class P0Nut(PerturbedAssembly):
    """Limit spindle speed during free approach while keeping both drives independent.

    The reduced Panda tool, free carrier, ten 1 ms physics steps, action and
    observation layouts and exogenous disturbances match PerturbedAssembly.
    The physical hand yaw and geometric base determine the instantaneous
    isaac_valid and the original step-450 isaac_success. The original success still
    requires eight consecutive valid samples of the one-turn test.

    The isaac_reward entry reports the Factory keypoints and gates. FORGE
    approximates the force penalty with CAD normal load because this tool
    has no wrist sensor. Training additionally retains the differentiable
    R13 threading and hold objective. This transfers the original geometric
    score to the local M16 CAD assembly. With refinement enabled, an
    additional reward favors both depth margins, centering and short-term
    stability. With persistence, FORGE runs 600 steps, adds relative motion
    and a hold clock to the policy input, and retains the Factory result at
    step 450. The historical eight-step success is reported at timeout.

    The timed variant uses a 15 Hz policy and 67 simulation steps per
    control period. The original 30 s deadline is followed by a separate
    10 s retention interval. Disturbances start at the original control
    index and retain the original 80 ms impulse duration.
    Only this variant replaces cumulative retention with progress to the
    deadline plus a bounded post-deadline reward. Coordinated feed retains
    these deadlines and both controls, with a pitch-dependent downward
    rate limit and measured spindle progress through free approach.
    Optional late braking caps reverse and withdrawal rates and can
    block further feed at depth. The relief and damped modes can initiate
    a corrective withdrawal on its own.

    The optional factorial study uses a common measured braking objective
    and identical evaluation in both arms. C0 uses an initial-pose XY
    reference with fixed, symmetric axial and spindle increments. C1
    reproduces damped control. The training-only height smoothing width
    is measured in micrometres. Omit study_control to replay legacy runs.
    """

    refinement = False
    persistence = False
    timed = False
    coordinated = False
    nut_brake = "off"
    study_control: str | None = None

    def __init__(
        self,
        task: str,
        num_envs: int,
        seed: int = 11,
        device: str = "cuda:0",
        condition: str = "mixed",
        refinement: bool = False,
        persistence: bool = False,
        timed: bool = False,
        coordinated: bool = False,
        nut_brake: str = "off",
        study_control: str | None = None,
        seat_width_um: float = 25.0,
        **kwargs: Any,
    ) -> None:
        if task not in ("nut", "forge_nut"):
            raise ValueError("P0Nut requires nut or forge_nut")
        if persistence and (task != "forge_nut" or not refinement):
            raise ValueError("Persistence requires forge_nut and refinement=True")
        if timed and not persistence:
            raise ValueError("Timed assembly requires persistence=True")
        if coordinated and not timed:
            raise ValueError("Coordinated feed requires timed=True")
        if nut_brake not in ("off", "rates", "stop", "relief", "damped"):
            raise ValueError("Unknown nut brake mode")
        if nut_brake != "off" and not coordinated:
            raise ValueError("Nut brake requires coordinated feed")
        if study_control is not None:
            if study_control not in ("c0", "c1") or not coordinated:
                raise ValueError("Nut study requires c0 or c1 and coordinated=True")
            if seat_width_um not in (7.0, 25.0, 50.0):
                raise ValueError("Nut study seat width must be 7, 25 or 50 um")
            expected = "damped" if study_control == "c1" else "off"
            if nut_brake not in ("off", expected):
                raise ValueError("Conflicting nut brake and study controller")
            nut_brake = expected
        self.study_control = study_control
        self.seat_width_um = seat_width_um
        self.nut_brake = nut_brake
        self.coordinated = coordinated
        self.timed = timed
        self.load_feedback = timed
        self.persistence = persistence
        self.refinement = refinement
        super().__init__(
            task, num_envs, seed=seed, device=device, condition=condition, **kwargs
        )

        if persistence:
            self.max_episode_steps = 600
            self.obs_dim += 9
            self.single_observation_space = Box(
                -float("inf"), float("inf"), shape=(self.obs_dim,)
            )
            self._motion = self._phys_state.new_zeros((num_envs, 7))
            if timed:
                self._deadline = self._phys_state.new_zeros((num_envs, 2))
                if self.nut_brake == "damped":
                    self._filtered_xy = torch.zeros_like(self._deadline)
                if self.study_control == "c0":
                    self._lateral_origin = torch.zeros_like(self._deadline)

    def enable_position_carry(self) -> None:
        """Retain low bits for this study's semi-implicit scalar coordinates.

        This is an opt-in forward integration change. The quaternion uses
        the native solver. Never use on projected or trapezoidal positions.
        """
        model = self.mj_model
        if (
            self.task != "forge_nut"
            or self.study_control not in ("c0", "c1")
            or not self.timed
            or not self.persistence
            or self.j != 10
            or self.nq != 17
            or model.nv != 16
            or self.control_substeps != 67
            or tuple(model.jnt_qposadr) != tuple(range(11))
            or tuple(model.jnt_dofadr) != tuple(range(11))
            or not all(int(j) in (2, 3) for j in model.jnt_type[:10])
            or int(model.jnt_type[10]) != 0
            or int(model.opt.integrator) not in (0, 2, 3)
            or self._phys_state.dtype != torch.float32
        ):
            raise ValueError("Unsupported scalar integration layout")
        if getattr(self, "_carry_enabled", False):
            raise RuntimeError("Position carry already initialized")
        self._carry_enabled = True
        self._after_integration = self._integrate_nut_translation
        self._position_carry = self._phys_state.new_zeros((self.num_envs, 13))

    def _integrate_nut_translation(
        self, previous: torch.Tensor, result: torch.Tensor
    ) -> torch.Tensor:
        # Quantization has no useful tangent. Keep the native continuous
        # VJP; carry only the numerical remainder through the forward path.
        with torch.no_grad():
            current = result[:, :13]
            remainder = result[:, 17:30] * self.dt - (current - previous[:, :13])
            remainder = remainder + self._position_carry
            correction = (current + remainder) - current
            self._position_carry = remainder - correction
        return torch.cat((result[:, :13] + correction, result[:, 13:]), 1)

    def _control_timing(self) -> tuple[float, int]:
        if self.timed:
            # Keep contact integration below 1 ms; exactly 1/15 s per action.
            return 1 / 1005, 67
        return super()._control_timing()

    def _retention_rates(
        self, height: torch.Tensor, axial_rate: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.timed:
            return super()._retention_rates(height, axial_rate)
        if self.study_control == "c0":
            return torch.full_like(height, _AXIAL_STEP), torch.full_like(
                height, _SPIN_STEP
            )
        # Passive slip can exceed 2 um per policy sample. Leave enough
        # authority to move in either direction near the seat. No motion
        # is requested unless the policy supplies a nonzero action.
        entry = torch.sigmoid((height - self.parts.travel - 0.0001) / 0.00004)
        near = torch.sigmoid((height - 0.0001) / 0.00006)
        axial = 0.000007 + 0.000009 * near + 0.000044 * entry
        rotary = 0.0004 + 0.0446 * torch.sigmoid((2 * pi - self.turn - 0.68) / 0.115)
        if self.nut_brake != "off":
            # The rate limit is applied to the request before integrating
            # the command. A reverse request can still back out of a jam.
            feed, spin = self._brake_request.unbind(1)
            late = self._step_count >= 300
            unloading = 1 - feed / (feed.square() + 0.01).sqrt()
            near_depth = torch.sigmoid((height + 0.0003) / 0.000012)
            near_turn = torch.sigmoid((self.turn - 5.55) / 0.06)
            gain = 1 - 0.20 * unloading * near_depth * near_turn
            axial = torch.where(late, axial * gain, axial)
            rotary = torch.where(late & (spin < 0), rotary.clamp_max(0.002), rotary)
        return axial, rotary

    def _observation_phase(self, clock: torch.Tensor) -> torch.Tensor:
        if self.persistence:
            return clock.clamp_max(450) / 450
        return super()._observation_phase(clock)

    def _features(self, phys_state, previous, clock):
        obs = super()._features(phys_state, previous, clock)
        if not self.persistence:
            return obs
        if self.study_control is not None:
            # In this experiment the hard consecutive-seat count belongs only
            # to evaluation. A one-step change would otherwise move the policy
            # input discontinuously, with zero backward signal. Keep the CAD
            # layout and both sensed-force fields intact. Use physical scales
            # shared by the controllers, independent of reward smoothing.
            height = phys_state[:, self.j + 2] - self.goal[2]
            depth = height / 0.00035
            rotation_error = (self.turn - 2 * pi) / (0.2 * pi)
            proximity = (1 + depth.square() + rotation_error.square()).reciprocal()
            index = obs.shape[1] - (3 if self.sensed else 1)
            obs = torch.cat(
                (obs[:, :index], proximity[:, None], obs[:, index + 1 :]), 1
            )
        rel, slip, yaw, dz, rotation = self._motion.split((3, 1, 1, 1, 1), 1)
        spindle = self.command[:, 1:2] - phys_state[:, self.arm_dof : self.arm_dof + 1]
        return torch.cat(
            (
                obs,
                ((clock[:, None] - 450) / 150).clamp(0, 1),
                rel * 1000,
                slip * 1e5,
                yaw,
                spindle,
                dz * 1e5,
                rotation * 100,
            ),
            1,
        )

    def _relative_pose(self, state, xpos, xmat):
        hand = int(self.mj_model.jnt_bodyid[self.arm_dof])
        carrier = int(self.mj_model.jnt_bodyid[self.j])
        tcp = xpos[:, hand] + 0.1029 * xmat[:, hand, :, 2]
        relative = state[:, self.j : self.j + 3] - tcp
        # Signed sine of relative orientation about the hand axis.
        yaw = (xmat[:, hand, :, 1] * xmat[:, carrier, :, 0]).sum(1)
        return relative, yaw

    def _sample_initial_state(self, count, generator=None):
        if self.persistence:
            self._live_plan = getattr(self, "plan", None)
        state = super()._sample_initial_state(count, generator)
        if self.persistence:
            self._spawn = state
        return state

    def _reset_task_buffers(self, reset_mask):
        super()._reset_task_buffers(reset_mask)
        if getattr(self, "_carry_enabled", False):
            self._position_carry = (
                torch.zeros_like(self._position_carry)
                if reset_mask is None
                else torch.where(reset_mask[:, None], 0.0, self._position_carry)
            )
        if self.nut_brake == "damped":
            self._filtered_xy = (
                torch.zeros_like(self._filtered_xy)
                if reset_mask is None
                else torch.where(reset_mask[:, None], 0.0, self._filtered_xy)
            )
        if self.persistence:
            # During autoreset _phys_state still contains the outgoing state.
            if reset_mask is None:
                # A paired evaluation may supply its own frozen initial batch.
                self._spawn = self._phys_state
            elif getattr(self, "_live_plan", None) is not None:
                self.plan = torch.where(reset_mask[:, None], self.plan, self._live_plan)
            state = self._spawn
            if self.study_control == "c0":
                # Zero XY must preserve the reset offset even on selective
                # autoresets. Use the same spawned pose as the motion history.
                origin = state[:, self.j : self.j + 2] - self.goal[:2]
                self._lateral_origin = (
                    origin
                    if reset_mask is None
                    else torch.where(reset_mask[:, None], origin, self._lateral_origin)
                )
            pos, mat = self.fk.forward(state[:, : self.nq])
            rel, yaw = self._relative_pose(state, pos, mat)
            zeros = torch.zeros_like(yaw[:, None])
            fresh = torch.cat((rel, zeros, yaw[:, None], zeros, zeros), 1)
            if self.timed:
                self._deadline = (
                    fresh.new_zeros((len(fresh), 2))
                    if reset_mask is None
                    else torch.where(reset_mask[:, None], 0.0, self._deadline)
                )
            self._motion = (
                fresh
                if reset_mask is None
                else torch.where(reset_mask[:, None], fresh, self._motion)
            )

    def _extra_checkpoint_tensors(self):
        extra = super()._extra_checkpoint_tensors()
        if getattr(self, "_carry_enabled", False):
            extra = (*extra, self._position_carry)
        if self.study_control == "c0":
            extra = (*extra, self._lateral_origin)
        if self.nut_brake == "damped":
            extra = (*extra, self._filtered_xy)
        if self.timed:
            extra = (*extra, self._deadline)
        return (*extra, self._motion) if self.persistence else extra

    def _restore_extra_checkpoint_tensors(self, extra):
        if self.persistence:
            extra, self._motion = extra[:-1], extra[-1]
        if self.timed:
            extra, self._deadline = extra[:-1], extra[-1]
        if self.nut_brake == "damped":
            extra, self._filtered_xy = extra[:-1], extra[-1]
        if self.study_control == "c0":
            extra, self._lateral_origin = extra[:-1], extra[-1]
        if getattr(self, "_carry_enabled", False):
            extra, carry = extra[:-1], extra[-1]
            if carry.shape != self._position_carry.shape:
                raise ValueError("Mismatched position carry checkpoint")
            self._position_carry = carry.detach()
        super()._restore_extra_checkpoint_tensors(extra)

    def detach_state(self) -> torch.Tensor:
        """End the velocity filter's gradient history at the rollout boundary."""
        if self.timed:
            self._deadline = self._deadline.detach()
        if self.persistence:
            self._motion = self._motion.detach()
        if self.nut_brake == "damped":
            self._filtered_xy = self._filtered_xy.detach()
        return super().detach_state()

    def _applied_pulse(self) -> torch.Tensor:
        if not self.timed:
            return super()._applied_pulse()
        # _step_wrench has already logged this substep. Keep the old 80 ms
        # impulse by weighting the final partially covered physics step.
        return self._pulse * self._pulse_weights[len(self.loads) - 1]

    def _damp_lateral(self, xy: torch.Tensor) -> torch.Tensor:
        """Limit radial excursion and alternating lateral requests after 20 s."""
        limited = xy / (1 + 4 * xy.square().sum(dim=1, keepdim=True)).sqrt()
        self._filtered_xy = torch.where(
            (self._step_count >= 300)[:, None],
            torch.lerp(self._filtered_xy, limited, 0.2),
            xy,
        )
        return self._filtered_xy

    def _joint_targets(self, action, z, angle, origin=None):
        if self.study_control == "c0":
            origin = self._lateral_origin
        return super()._joint_targets(action, z, angle, origin)

    def _action_to_ctrl(self, action):
        if self.timed:
            age = self._step_count + 1 - self.plan[:, 1]
            remaining = 0.08 / self.dt - self.control_substeps * age
            ticks = torch.arange(self.control_substeps, device=action.device)
            self._pulse_weights = (
                remaining[None, :, None] - ticks[:, None, None]
            ).clamp(0, 1)

        if self.study_control == "c0":
            # Keep physical limits, the servo and exogenous pulses. The
            # spindle, axial and lateral requests are independent here.
            start = self.command[:, 1]
            ctrl = super()._action_to_ctrl(action)
            self._spindle_request = start + self._drive_angle
            return ctrl

        # Compare the measured spindle angle to the turn accumulated inside
        # the thread. Above the entrance, a large phase lead can put the nut
        # on the opposite flank. At 40 degrees this is 0.22 mm of M16 lead.
        # Reduce the rate smoothly in that regime, leaving both directions
        # available. Zero input never advances the spindle.
        clearance = self._phys_state[:, self.j + 2] - self.goal[2] - self.parts.travel
        # At the lower policy rate the spindle can build more lead before
        # the next observation. Begin slowing earlier at the thread entrance.
        width, threshold = (0.00004, 26) if self.timed else (0.000025, 40)
        free = torch.sigmoid((clearance - 0.0001) / width)
        lead_deg = (self._phys_state[:, self.arm_dof] - self.turn).abs() * 180 / pi
        gain = 1 - 0.95 * torch.sigmoid((lead_deg - threshold) / 3) * free
        feed = action[:, 2]
        if self.coordinated:
            # Approach the reverse stop softly. Keep positive recovery
            # authority even when an earlier pulse exhausted the range.
            spin = action[:, 3]
            reverse = 0.5 - 0.5 * spin / (spin.square() + 0.01).sqrt()
            low = torch.sigmoid((-0.08 - self._phys_state[:, self.arm_dof]) / 0.035)
            gain = gain * (1 - 0.90 * low * reverse)
            height = self._phys_state[:, self.j + 2] - self.goal[2]
            if self.nut_brake != "off":
                # Save the unfiltered request only for this call to
                # _retention_rates. Relief is an active intervention.
                self._brake_request = action[:, 2:4]
                if self.nut_brake != "rates":
                    floor = -0.7 if self.nut_brake in ("relief", "damped") else 0.0
                    cap = ((height + 0.000312) / 0.000040).clamp_min(floor)
                    feed = torch.where(
                        self._step_count >= 300, torch.minimum(feed, cap), feed
                    )
            feed = feed * _feed_scale(
                height, self.parts.pitch, self.parts.travel, self.turn, feed
            )
        drive = torch.cat(
            (
                (
                    self._damp_lateral(action[:, :2])
                    if self.nut_brake == "damped"
                    else action[:, :2]
                ),
                feed[:, None],
                action[:, 3:4] * gain[:, None],
                action[:, 4:],
            ),
            1,
        )
        start = self.command[:, 1]
        ctrl = super()._action_to_ctrl(drive)
        if self.nut_brake != "off":
            del self._brake_request
        if self.coordinated:
            # Like _drive_angle, this is overwritten before every reward.
            self._spindle_request = start + self._drive_angle
        return ctrl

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
        # The parent uses step_count / max_episode_steps in its retention
        # objective. Keep that phase on the original clock through step 450.
        phase_step = (
            step_count.clamp_max(450) / 450 * 600 if self.persistence else step_count
        )
        retention, terminated, truncated, info = super()._compute_reward_and_done(
            prev_state, next_state, xpos, xmat, action, prev_action, con_out, phase_step
        )
        if self.persistence:
            truncated = step_count >= self.max_episode_steps
            rel, tool_yaw = self._relative_pose(next_state, xpos, xmat)
            # Exponential mean of signed one-step differences. Use the same
            # time constant for relative slip, carrier motion and turn rate.
            increment = torch.stack(
                (
                    rel[:, 2] - self._motion[:, 2],
                    next_state[:, self.j + 2] - prev_state[:, self.j + 2],
                    -_wrap(
                        _yaw(next_state[:, self.j + 3 : self.nq])
                        - _yaw(prev_state[:, self.j + 3 : self.nq])
                    ),
                ),
                1,
            )
            old = torch.cat((self._motion[:, 3:4], self._motion[:, 5:]), 1)
            hz = 15 if self.timed else 100
            # Match the time constant of the 100 Hz velocity estimate.
            decay = 1 - exp(log1p(-1 / 16) * 100 / hz) if self.timed else 1 / 16
            rates = torch.lerp(old, increment, decay)
            self._motion = torch.cat(
                (rel, rates[:, :1], tool_yaw[:, None], rates[:, 1:]), 1
            )
            info.update(
                terminal_observation=self._features(next_state, action, step_count),
                success=truncated & (self.held >= 8),
                held=self.held.detach(),
                load=self.load.detach(),
                limit=self.limit.detach(),
                command=self.command.detach(),
                relative_velocity_z_mps=(hz * rates[:, 0]).detach(),
                carrier_velocity_z_mps=(hz * rates[:, 1]).detach(),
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
        measured_cost = torch.zeros_like(factory_score)
        if self.sensed:
            load = torch.stack(self.loads).amax(0)
            lateral_target = 0.0012 * action[:, :2]
            if self.study_control == "c0":
                lateral_target = lateral_target + self._lateral_origin
            elif self.study_control == "c1":
                lateral_target = 0.0012 * self._filtered_xy
            pos_error = (
                torch.cat((lateral_target, self.command[:, :1]), 1) + self.goal - tcp
            )
            tracking = pos_error.norm(dim=1) / 0.02 + spindle_error.abs() / 0.097
            # The instantiated v3 ForgeNutThread task inherits the zero
            # action-difference coefficient through its NutThread parent.
            if self.timed:
                measured_cost = 0.001 * tracking + 0.05 * (load - self.limit).relu()
                score = score - measured_cost
            else:
                score = (
                    score
                    - 0.001 * tracking
                    - 0.1 * (action - prev_action).norm(dim=1)
                    - 0.05 * (load - self.limit).relu()
                )
        info.update(
            isaac_valid=valid,
            isaac_success=valid
            & ((step_count == 450) if self.persistence else truncated),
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
        if self.timed:
            height = next_state[:, self.j + 2] - self.goal[2]
            error = 0.5 * (height + 0.00035 - (0.375 * pitch - base[:, 2]))
            deadline, self._deadline, forecast = _timed_objective(
                step_count,
                self._deadline,
                valid,
                factory_score,
                base,
                yaw,
                pitch,
                error,
                self.turn,
                self._motion[:, 5],
                (info["error_mm"] / 0.65).square(),
                next_state[:, self.arm_dof] if self.coordinated else None,
                self.seat_width_um if self.study_control is not None else None,
            )
            # Charge tracking, overload and peak penetration
            # regardless of eligibility. Never gate these costs on success.
            contact = torch.stack(self.pen).amax(0)
            risk = torch.nn.functional.softplus((contact - 0.0006) / 0.00005)
            cost = measured_cost + 0.05 * risk + 0.06 * (self.peak >= 0.0008)
            if self.coordinated:
                cost = cost + _spindle_cost(self._spindle_request)
            if self.study_control is not None:
                approach = _approach_cost(
                    forecast,
                    height,
                    self.parts.travel,
                    pitch,
                    self.turn,
                    next_state[:, self.arm_dof],
                    action[:, 2],
                )
                cost = cost + approach
                info["approach_cost"] = approach.detach()
            info.update(
                seating_error_m=error.detach(),
                forecast_error_m=forecast.detach(),
                deadline_reward=deadline.detach(),
                deadline_cost=cost.detach(),
                handover=self._deadline[:, 1].detach(),
            )
            return deadline - cost, terminated, truncated, info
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
            if self.persistence:
                engaged = (xy < 0.0025) & (base[:, 2] < 0.5 * pitch)
                adjustment, forecast = _persistence_terms(
                    step_count,
                    error,
                    self._motion[:, 5],
                    self._drive_z,
                    self._drive_angle,
                    pitch,
                    self.turn,
                    (info["error_mm"] / 0.65).square(),
                    engaged.float() + valid.float(),
                    bonus,
                )
                info.update(
                    persistence_reward=adjustment.detach(),
                    forecast_error_m=forecast.detach(),
                )
                reward = reward + adjustment
        return reward, terminated, truncated, info
