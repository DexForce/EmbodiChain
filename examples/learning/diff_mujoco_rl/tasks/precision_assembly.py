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
"""Paired controller studies with common physical measurements and rewards."""

from __future__ import annotations
import torch
import os
from pathlib import Path
from .cad_assembly import CADAssembly, _load_cost
from .gear_release import _training_release, _handover_load

__all__ = ["PrecisionGear", "precision_pair"]


def _travel_increment(
    position: torch.Tensor, step: torch.Tensor, low: float, high: float, band: float
) -> torch.Tensor:
    """Reduce only motion toward the active stop. Keep the actual forward Jacobian.

    The band must be at least twice the largest step. Inside the band the
    denominator is at least half the band, so the update cannot cross the stop.
    No unconstrained command accumulates behind a clipped physical target.
    """
    gap = torch.where(step < 0, position - low, high - position).clamp_min(0)
    reserve = band * (1 - gap / band).relu().square()
    return (position + step * (gap / (gap + reserve))).clamp(low, high)


def _braking_cost(
    height: torch.Tensor,
    descent: torch.Tensor,
    target: torch.Tensor,
    request: torch.Tensor,
) -> torch.Tensor:
    """Charge imminent axial impact and continued demand against a stop.

    Inputs are workpiece height, measured descent per 10 ms, the applied
    axial target (all in metres), and the signed normalized drive request.
    The lookahead spans the observed servo lag. There is no step schedule.
    """
    closing = (descent / 0.00020).relu()
    risk = torch.sigmoid((7 * descent.relu() + 0.00025 - height) / 0.00032)
    push = request.relu().square()
    preload = torch.sigmoid((-target - 0.00018) / 0.00016)
    return risk * (2.0 * closing.square() + 3.0 * push) + preload * (2.0 + 3.0 * push)


def _exposure_cost(load: torch.Tensor, dt: float) -> torch.Tensor:
    """Integrate normal impulse and smooth contact duration over physics substeps.

    The load is in newtons with time on axis zero. A 10 ms contact at
    0.1 N contributes 0.05 from impulse and 0.02 from soft occupancy.
    The latter gives light, persistent contact a finite marginal cost.
    """
    impulse = load.sum(0) * dt
    duration = (load / (0.1 + load)).sum(0) * dt
    return 50.0 * impulse + 4.0 * duration


def _release_gap_cost(height: torch.Tensor) -> torch.Tensor:
    """Penalize stored drop height during the hold without commanding a pose.

    Use the free body's measured distance above the seat. Smooth the first
    40 micrometres and bound the cost far outside the seating tolerance.
    """
    gap = torch.sqrt(height.relu().square() + 0.00004**2) - 0.00004
    return 1.5 * gap / (0.0002 + gap)


def _approach_cost(command: torch.Tensor, request: torch.Tensor) -> torch.Tensor:
    """Estimate excess travel if positive demand persists through 20 ms of lag.

    The measured servo delay spans two control steps. Extrapolation uses
    commanded stroke as an upper bound. It never changes the physical input
    and never requires a particular action, contact time or finger pose.
    """
    pending = 2.0 * 0.00020 * request.relu()
    # A linear tail keeps the gradient finite during severe overshoots.
    return 0.50 * torch.nn.functional.softplus((pending - command) / 0.00012)


def _clearance_cost(height: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
    """Avoid driving the carrier against the seat for the entire hold.

    Leave 80 micrometres of unpenalized clearance at the start of the hold.
    Tighten the release margin over the last 40 steps. The independent
    measured-pose, overload and free-support tests stay unchanged.
    """
    remaining = ((250 - step) / 40.0).clamp(0, 1)
    return _release_gap_cost(height - 0.00008 * remaining)


def _drift_cost(
    height: torch.Tensor, change: torch.Tensor, request: torch.Tensor
) -> torch.Tensor:
    """Charge outward drive and measured retreat without restricting corrections."""
    side = (height / 0.00004).clamp(-1, 1)
    away = (-side * request).relu()
    drift = (side * change).relu()
    return 0.65 * torch.log1p((away / 0.035).square()) + 0.35 * torch.log1p(
        (drift / 0.000008).square()
    )


def _transfer_cost(load: torch.Tensor, step: torch.Tensor, dt: float) -> torch.Tensor:
    """Separate long exposure from brief, low-force support before opening.

    Step numbers start at one. The final 80 ms still count toward impulse.
    Blend the light-contact penalty into a cost on the mean measured force,
    so that leaving the seat at opening is no longer locally optimal.
    """
    ramp = ((step - 242) / 8.0).clamp(0, 1)
    mean = load.mean(0)
    dose = 50.0 * load.sum(0) * dt
    light = 4.0 * (load / (0.1 + load)).sum(0) * dt
    peak = 0.65 * torch.log1p(load.amax(0).square())
    # Continue charging for heavy or intermittent contact inside the ramp.
    pulse = 0.65 * torch.log1p((load.amax(0) - mean).square())
    return (
        dose
        + (1 - ramp) * (light + peak)
        + ramp * (pulse + 0.30 * _handover_load(mean))
    )


def _blend(step: torch.Tensor, start: float, end: float) -> torch.Tensor:
    x = ((step - start) / (end - start)).clamp(0, 1)
    return x.square() * (3 - 2 * x)


def _seat_distance(height: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
    """Penalize a residual free fall even where the force Jacobian vanishes.

    Keep a small clearance band early in the hold. Close it before the
    final load window and discourage early compression. This cost uses the
    measured free body and never supplies an actuator target.
    """
    remaining = 1 - _blend(step, 190, 238)
    excess = (height - 0.000055 * remaining).relu()
    # A smooth upper bound keeps large initial errors from dominating.
    gap = 0.0006 * torch.tanh(excess / 0.0006)
    early = (0.000020 - height).relu()
    return 1.15 * torch.log1p((gap / 0.000100).square()) + (
        0.16 * remaining * torch.log1p((early / 0.000020).square())
    )


def _seat_load(load: torch.Tensor, step: torch.Tensor, dt: float) -> torch.Tensor:
    """Use a brief, continuous support interval while still charging all impulse.

    A single pulse and steady support can have the same mean. Score every
    millisecond against a light preload rather than rewarding the pulse.
    """
    ramp = _blend(step, 242, 246)
    impulse = 50.0 * load.sum(0) * dt
    duration = 4.0 * (load / (0.1 + load)).sum(0) * dt
    peak = 0.65 * torch.log1p(load.amax(0).square())
    support = torch.log1p(((load - 0.080) / 0.065).square()).mean(0)
    return impulse + peak + (1 - ramp) * duration + 0.55 * ramp * support


def _feedback_load(load: torch.Tensor, clock: torch.Tensor) -> torch.Tensor:
    """Reduce low-force feedback near handover while retaining overload sensitivity.

    Both ramps have zero slope at their endpoints. The sensor stays connected
    to the policy graph. Contact dynamics and scoring always use raw newtons.
    """
    late = _blend(clock, 220, 234)
    normal = _blend(load, 0.10, 0.30)
    return load * (1.0 - 0.75 * late * (1.0 - normal))


class _OpeningDynamics(CADAssembly):
    """Fixed 62.5 microsecond solver for the handover transition only."""

    _ticks_per_ms = 16


class PrecisionGear(CADAssembly):
    """Separate explicit load gradients from the rest of the CAD force graph."""

    load_gradient = True
    brake = False
    impulse = False
    credit = False
    release = False
    train_release = False
    seat = False
    soft_feedback = False
    transfer = False

    def __init__(
        self,
        num_envs: int,
        *,
        seed: int = 11,
        controller: str = "c0",
        condition: str = "nominal",
        brake: bool = False,
        impulse: bool = False,
        credit: bool = False,
        release: bool = False,
        transfer: bool = False,
        stable: bool = False,
        seat: bool = False,
        soft_feedback: bool = False,
    ) -> None:
        if controller not in ("c0", "c1"):
            raise ValueError(controller)
        if condition not in (
            "train",
            "nominal",
            "offset",
            "stiffness",
            "damping",
            "friction",
            "combined",
        ):
            raise ValueError(condition)
        super().__init__("forge_gear", num_envs, variant="r13", seed=seed)
        self.seat = seat
        if soft_feedback and not seat:
            raise ValueError("Soft load feedback requires the seating study")
        self.soft_feedback = soft_feedback
        if seat and not transfer:
            raise ValueError("Seat feedback requires the gear transfer study")
        self.brake = brake
        self.impulse = impulse
        if credit and not (brake and impulse):
            raise ValueError("Gear credit study requires braking and exposure costs")
        self.credit = credit
        if release and not credit:
            raise ValueError("Gear release requires the credit study")
        if transfer and not release:
            raise ValueError("Gear transfer requires release")
        if stable and not transfer:
            raise ValueError("Stable release requires the gear transfer study")
        self.load_feedback = stable
        # Never retime an adjoint whose backward pass is still pending.
        # The live world supplies its state, inputs and randomized CAD forces.
        self.opening_dynamics = (
            _OpeningDynamics("forge_gear", num_envs, variant="r13", seed=seed)
            if stable
            else None
        )
        self.transfer = transfer
        self.release = release
        self.train_release = release and condition == "train"
        self.release_batches = 0
        self.release_metrics = []
        # Validation and held-out episodes retain the 150-step deadline.
        # Only training sees the extra 100 closed-loop steps before release.
        if impulse and condition == "train":
            self.max_episode_steps = 250
        self.controller = controller
        self.condition = condition
        self.origin = torch.zeros_like(self.command)
        self.scales = self.command.new_ones(num_envs, 3)

    def close(self) -> None:
        if self.opening_dynamics is not None:
            self.opening_dynamics.close()
        super().close()

    def _features(self, phys_state, previous, clock):
        obs = super()._features(phys_state, previous, clock)
        if not self.seat:
            return obs
        # The full stroke already appears twice. Give the redundant height
        # channel a near-seat scale before running observation normalization.
        # Preserve the physical height, sensor and clock in the other channels.
        height = phys_state[:, self.j + 2] - self.goal[2]
        fine = torch.tanh(height / 0.00030)
        if self.soft_feedback:
            sensed = 0.1 * _feedback_load(self.load, clock)
            return torch.cat(
                (
                    obs[:, :-8],
                    fine[:, None],
                    obs[:, -7:-2],
                    sensed[:, None],
                    obs[:, -1:],
                ),
                dim=1,
            )
        return torch.cat((obs[:, :-8], fine[:, None], obs[:, -7:]), dim=1)

    def _observation_phase(self, clock: torch.Tensor) -> torch.Tensor:
        if self.release:
            return clock / 150
        if self.impulse:
            return clock.clamp_max(150) / 150
        return super()._observation_phase(clock)

    def _sample_initial_state(self, count, generator=None):
        x = super()._sample_initial_state(count, generator)
        g = generator if generator is not None else self.rng
        draws = torch.rand(count, 3, device=self.device, generator=g)
        xy = x[:, self.j : self.j + 2] - self.goal[:2]
        if self.condition in ("offset", "combined"):
            delta = 0.5 * xy
            x[:, : self.arm_dof] += (
                delta[:, :, None]
                * self._interpolate(self.correction, self.fresh[:, 0])[:, :2]
            ).sum(1)
            x[:, self.j : self.j + 2] += delta
        self.fresh_xy = x[:, self.j : self.j + 2] - self.goal[:2]
        self.fresh_scales = 1.0 + (draws * 2 - 1) * 0.2
        return x

    def _set_material(self):
        k, d, f = self.scales.split(1, 1)
        self.parts.stiffness = k * 9500
        self.parts.damping = d * 9
        self.parts.friction = f[:, :, None] * 0.24

    def _reset_task_buffers(self, reset_mask):
        super()._reset_task_buffers(reset_mask)
        m = True if reset_mask is None else reset_mask[:, None]
        origin = self.fresh_xy
        if self.condition == "train":
            scales = self.fresh_scales
        else:
            scales = torch.ones_like(self.fresh_scales)
            for i, name in enumerate(("stiffness", "damping", "friction")):
                if self.condition in (name, "combined"):
                    scales[:, i] = 1.25 if i == 0 else 0.75
        if reset_mask is not None:
            origin = torch.where(m, origin, self.origin)
            scales = torch.where(m, scales, self.scales)
        self.origin, self.scales = origin, scales
        self._set_material()

    def _extra_checkpoint_tensors(self):
        return (*super()._extra_checkpoint_tensors(), self.origin, self.scales)

    def _restore_extra_checkpoint_tensors(self, extra):
        super()._restore_extra_checkpoint_tensors(extra[:-2])
        self.origin, self.scales = extra[-2:]
        self._set_material()

    def _action_to_ctrl(self, action):
        ctrl = self._gear_targets(action)
        if self.train_release:
            self._release_ctrl = ctrl
        return ctrl

    def _gear_targets(self, action):
        if self.controller == "c1":
            return super()._action_to_ctrl(action)
        if self.brake:
            z = _travel_increment(
                self.command[:, 0], -0.00020 * action[:, 2], -0.001, 0.077, 0.002
            )
            angle = _travel_increment(
                self.command[:, 1], 0.002 * action[:, 3], -0.14, 0.14, 0.02
            )
        else:
            z = (self.command[:, 0] - 0.00020 * action[:, 2]).clamp(-0.001, 0.077)
            angle = (self.command[:, 1] + 0.002 * action[:, 3]).clamp(-0.14, 0.14)
        # Zero lateral action keeps the reset-frame target, not the CAD axis.
        return self._joint_targets(action, z, angle, self.origin)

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
        reward, terminated, truncated, info = super()._compute_reward_and_done(
            prev_state, next_state, xpos, xmat, action, prev_action, con_out, step_count
        )
        if self.seat:
            # Blend over the deadline. An identical state and action must
            # not encounter a reward discontinuity between steps 150 and 151.
            ix = self.j + 2
            height = next_state[:, ix] - self.goal[2]
            motion = next_state[:, ix] - prev_state[:, ix]
            command = self.command[:, 0]
            request = action[:, 2]
            feed = _braking_cost(height, -motion, command, request) + _approach_cost(
                command, request
            )
            # The first corrective command takes about 100 ms to reach
            # the workpiece. Limit the extrapolation on impact transients.
            forecast = height + 0.00015 * torch.tanh(motion / 0.000015)
            hold = (
                _drift_cost(height, motion, request)
                + _seat_distance(height, step_count)
                + 0.5 * _seat_distance(forecast, step_count + 10)
            )
            reward = reward - torch.lerp(feed, hold, _blend(step_count, 130, 160))
        elif self.brake:
            ix = self.j + 2
            before = prev_state[:, ix]
            after = next_state[:, ix]
            cost = _braking_cost(
                after - self.goal[2], before - after, self.command[:, 0], action[:, 2]
            )
            if self.release:
                cost = torch.where(
                    step_count > 150,
                    _drift_cost(after - self.goal[2], after - before, action[:, 2]),
                    cost,
                )
            reward = reward - cost
        if self.impulse and not self.seat:
            height = next_state[:, self.j + 2] - self.goal[2]
            if self.credit:
                approach = _approach_cost(self.command[:, 0], action[:, 2])
                if self.release:
                    approach = approach * (step_count <= 150)
                reward = reward - approach
                gap = _clearance_cost(height, step_count)
                if self.transfer:
                    # Taper the near-seat potential before handover. Otherwise
                    # the dense axial progress term pays for early compression.
                    reserve = ((240 - step_count) / 20.0).clamp(0, 1)
                    near = (0.000025 - height).relu() / 0.000025
                    gap = gap + 0.08 * reserve * torch.log1p(near.square())
            else:
                gap = _release_gap_cost(height)
            reward = reward - (step_count > 150) * gap
        if self.train_release:
            ctrl, self._release_ctrl = self._release_ctrl, None
            release_mask = step_count == 250
            if bool(release_mask.any()):
                impact, trace = _training_release(self, next_state, ctrl)
                reward = reward - torch.where(release_mask, impact, 0.0)
                self.release_batches += 1
                self.release_metrics.append(
                    torch.stack(
                        (release_mask.float(), impact.detach(), trace[:, :, 0].amax(0)),
                        1,
                    )
                )
        return reward, terminated, truncated, info

    def _grip_score(self, force: torch.Tensor) -> torch.Tensor:
        """Stop rewarding stronger grips after both pads have secure contact.

        Preserve the original score and slope through 2 N per pad. A cubic
        Hermite segment reaches the nominal 7 N score at 5 N with zero
        slope. This changes neither the actual forces nor the grip test.
        """
        if not self.credit:
            return super()._grip_score(force)
        t = ((force - 2.0) / 3.0).clamp(0, 1)
        bridge = 2.0 / 3.0 + t * (1.0 / 3.0 - t * (1.0 / 24.0 + t / 12.0))
        return torch.where(force <= 2.0, force / (force + 1.0), bridge).prod(1)

    def _contact_cost(self, peak_load: torch.Tensor) -> torch.Tensor:
        # Only this explicit loss is cut. Loads used in observations, support
        # forces and CAD wrenches keep their original treatment.
        peak = peak_load if self.load_gradient else peak_load.detach()
        cost = _load_cost(peak, self.limit) + 0.65 * torch.log1p(peak.square())
        if self.impulse:
            load = torch.stack(self.loads)
            if not self.load_gradient:
                load = load.detach()
            if self.seat:
                return _load_cost(peak, self.limit) + _seat_load(
                    load, self._step_count + 1, self.dt
                )
            if self.transfer:
                return _load_cost(peak, self.limit) + _transfer_cost(
                    load, self._step_count + 1, self.dt
                )
            cost = cost + _exposure_cost(load, self.dt)
        return cost


def precision_pair(
    task: str,
    n: int,
    m: int,
    seed: int,
    controller: str,
    *,
    brake: bool = False,
    impulse: bool = False,
    credit: bool = False,
    release: bool = False,
    transfer: bool = False,
    stable: bool = False,
    seat: bool = False,
    soft_feedback: bool = False,
) -> tuple:
    """Create independent training and nominal evaluation worlds."""
    if task == "forge_gear":
        return (
            PrecisionGear(
                n,
                seed=seed,
                controller=controller,
                condition="train",
                stable=stable,
                brake=brake,
                impulse=impulse,
                credit=credit,
                release=release,
                transfer=transfer,
                seat=seat,
                soft_feedback=soft_feedback,
            ),
            PrecisionGear(
                m,
                controller=controller,
                brake=brake,
                impulse=impulse,
                credit=credit,
                release=release,
                transfer=transfer,
                seat=seat,
                soft_feedback=soft_feedback,
            ),
        )
    if task == "pin":
        from .precision_pin import PrecisionPin

        return PrecisionPin(n, seed=seed, controller=controller), PrecisionPin(
            m, controller=controller, condition="nominal"
        )
    if task == "forge_nut":
        from .precision_nut import PrecisionNut

        root = Path(os.environ["STUDY_BANKS"])
        return (
            PrecisionNut(
                n, seed=seed, controller=controller, bank=root / "recovery_train.pt"
            ),
            PrecisionNut(m, controller=controller),
        )
    raise ValueError(task)
