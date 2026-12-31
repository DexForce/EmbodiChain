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

"""Differentiable tracking calculations shared by physical and model environments."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TypeVar
import math

import torch

from embodichain.compute.kinematics.matrix import matrix_product, matrix_vector_product

from embodichain.compute.kinematics.features import (
    heading_rotation,
    heading_kinematic_features,
)
from embodichain.compute.kinematics.tree import LinkKinematics, TreeKinematics
from embodichain.utils import configclass

__all__ = ["MotionTrackingCfg", "MotionTrackingTask"]
State = Mapping[str, torch.Tensor]
LocalLinks = tuple[torch.Tensor, torch.Tensor]
# Unscaled position, velocity and (when known) packed reference features.
BodyTarget = tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
_Field = TypeVar("_Field")


def history_fields(
    *,
    position: _Field,
    velocity: _Field,
    gyro: _Field,
    gravity: _Field,
    action: _Field,
    orientation: _Field | None,
    xy: _Field | None,
) -> tuple[_Field, ...]:
    """Order tensors, noise levels and signed permutations identically."""
    fields = (position, velocity, gyro, gravity, action)
    if orientation is not None:
        fields += (orientation,)
    if xy is not None:
        fields += (xy,)
    return fields


def preview_fields(
    displacement: _Field,
    *,
    orientation: _Field,
    position: _Field,
    velocity: _Field,
    linear: _Field,
    angular: _Field,
) -> tuple[_Field, ...]:
    """Use the same future frame layout for the policy and its reflection."""
    return displacement, orientation, position, velocity, linear, angular


@configclass
class MotionTrackingCfg:
    """Tracking objective, history and termination parameters.

    A positive ``imagined_contact_weight`` rewards matching foot stance during
    model rollouts only. ``imagined_contact_height`` is the midpoint in metres
    of the predicted stance probability, measured at each foot link origin.
    """

    control_dt: float = 0.02
    history_steps: int = 10
    future_offsets: tuple[int, ...] = tuple(range(1, 11))
    reward_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 0.5, 0.5, -0.1, -2.0)
    reward_scales: tuple[float, ...] = (0.3, 0.4, 1.0, 3.14, 0.3, 0.4)
    height_threshold: float = 0.25
    tilt_threshold: float = 0.8
    height_temperature: float = 0.02
    tilt_temperature: float = 0.04
    observation_noise: tuple[float, ...] = (0.01, 0.5, 0.2, 0.05)
    align_body_velocity_heading: bool = False
    velocity_feedforward: float = 0.0
    setpoint_history: bool = False
    critic_root_error: bool = False
    critic_tracking_errors: bool = False
    reference_heading_preview: bool = False
    actor_body_errors: bool = False
    imagined_contact_weight: float = 0.0
    imagined_contact_height: float = 0.045

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.control_dt)
            or self.control_dt <= 0
            or self.history_steps < 1
        ):
            raise ValueError("Control interval and history length must be positive")
        if (
            not self.future_offsets
            or any(type(frame) is not int or frame < 0 for frame in self.future_offsets)
            or tuple(sorted(set(self.future_offsets))) != tuple(self.future_offsets)
        ):
            raise ValueError(
                "Future offsets must be nonnegative, strictly increasing integers"
            )
        self.future_offsets = tuple(self.future_offsets)
        if not 0 <= self.imagined_contact_weight < math.inf:
            raise ValueError("Imagined contact weight must be finite and nonnegative")
        if not 0 < self.imagined_contact_height < math.inf:
            raise ValueError("Imagined contact height must be finite and positive")
        if not 0 <= self.velocity_feedforward <= 1:
            raise ValueError("velocity_feedforward must be in [0, 1]")
        if not isinstance(self.align_body_velocity_heading, bool):
            raise ValueError("align_body_velocity_heading must be a boolean")
        if not isinstance(self.critic_tracking_errors, bool):
            raise ValueError("critic_tracking_errors must be a boolean")
        if not isinstance(self.actor_body_errors, bool):
            raise ValueError("actor_body_errors must be a boolean")
        if not isinstance(self.reference_heading_preview, bool):
            raise ValueError("reference_heading_preview must be a boolean")
        if (
            len(self.reward_weights) != 8
            or len(self.reward_scales) != 6
            or any(x <= 0 for x in self.reward_scales)
        ):
            raise ValueError("Tracking requires eight weights and six positive scales")
        if not all(
            math.isfinite(x) and x > 0
            for x in (
                self.height_threshold,
                self.tilt_threshold,
                self.height_temperature,
                self.tilt_temperature,
            )
        ):
            raise ValueError(
                "Termination thresholds and temperatures must be positive and finite"
            )


class MotionTrackingTask:
    """Evaluate root/body tracking from tensors without owning episode state.

    State dictionaries contain world-frame ``pos``, ``rot``, ``v``, ``w``,
    joint ``q`` and ``qd``. Linear velocity refers to the root body origin.
    ``reference_weight`` selects each joint's reference contribution: zero
    uses the configured resting pose; one adds a reference-relative residual.
    """

    # An eager evaluation may inspect the pre-reset FK without a second solve.
    observe_links: Callable[[LinkKinematics], None] | None = None

    reward_names = (
        "body_pos",
        "body_ori",
        "body_lin",
        "body_ang",
        "root_pos",
        "root_ori",
        "action_rate",
        "joint_limit",
    )

    def __init__(
        self,
        kinematics: TreeKinematics,
        resting_position: torch.Tensor,
        action_scale: torch.Tensor,
        soft_limits: torch.Tensor,
        reference_weight: torch.Tensor,
        tracked_links: Sequence[str],
        cfg: MotionTrackingCfg | None = None,
        *,
        reference_displacement: bool = True,
        reference_orientation_history: bool = False,
        xy_feedback: bool = False,
        kd_over_kp: torch.Tensor | None = None,
    ) -> None:
        self.reference_displacement = reference_displacement
        self.reference_orientation_history = reference_orientation_history
        self.xy_feedback = xy_feedback
        self.cfg = cfg or MotionTrackingCfg()
        if self.cfg.reference_heading_preview and not reference_displacement:
            raise ValueError(
                "reference_heading_preview requires reference_displacement"
            )
        if self.cfg.actor_body_errors and (not reference_displacement or xy_feedback):
            raise ValueError(
                "Local actor features require reference displacement without XY feedback"
            )
        self.kinematics = kinematics
        self.resting_position = resting_position
        self.action_scale = action_scale
        self.soft_limits = soft_limits
        self.reference_weight = reference_weight
        self.dof = len(kinematics.joint_names)
        self.velocity_lead = None
        if self.cfg.velocity_feedforward:
            if (
                kd_over_kp is None
                or kd_over_kp.shape != (self.dof,)
                or not torch.isfinite(kd_over_kp).all()
                or (kd_over_kp < 0).any()
            ):
                raise ValueError("Velocity feedforward requires finite per-joint Kd/Kp")
            self.velocity_lead = kd_over_kp * self.cfg.velocity_feedforward
        if any(
            x.shape != (self.dof,)
            for x in (resting_position, action_scale, reference_weight)
        ) or soft_limits.shape != (self.dof, 2):
            raise ValueError(
                "Tracking parameters must match the kinematics joint order"
            )
        if bool((action_scale <= 0).any()):
            raise ValueError("Action scales must be positive")
        self.tracked = kinematics.link_indices(tracked_links)
        self.moving = kinematics.link_indices(kinematics.moving_link_names[1:])
        self.future_offsets = torch.tensor(
            self.cfg.future_offsets, device=kinematics.device, dtype=torch.long
        )
        nq, nv, nw, ng = self.cfg.observation_noise
        noise = history_fields(
            position=[nq] * self.dof,
            velocity=[nv] * self.dof,
            gyro=[nw] * 3,
            gravity=[ng] * 3,
            action=[0.0] * self.dof,
            orientation=[0.0] * 6 if self.reference_orientation_history else None,
            xy=[0.0] * 2 if self.xy_feedback else None,
        )
        self.noise_scale = resting_position.new_tensor(
            [v for block in noise for v in block]
        )

    @property
    def feature_dim(self) -> int:
        """Heading features, joint coordinates and moving link positions/velocities."""
        return 13 + 2 * self.dof + 6 * self.moving.numel()

    @property
    def observation_dim(self) -> int:
        """One proprioceptive frame's feature count."""
        return self.noise_scale.numel()

    @property
    def body_dim(self) -> int:
        """Per-link tracking error and proximity features in the decoder."""
        return 16 * self.moving.numel() if self.cfg.actor_body_errors else 0

    @property
    def goal_dim(self) -> int:
        """Flattened future reference feature count."""
        return len(self.cfg.future_offsets) * sum(
            preview_fields(
                3,
                orientation=6,
                position=self.dof,
                velocity=self.dof,
                linear=3,
                angular=3,
            )
        )

    @property
    def critic_goal_dim(self) -> int:
        """The critic alone may see the current root displacement."""
        return self.goal_dim + (3 if self.cfg.critic_root_error else 0)

    @property
    def max_step_reward(self) -> float:
        """Sum of the six positive tracking weights times control duration."""
        return sum(self.cfg.reward_weights[:6]) * self.cfg.control_dt

    @property
    def max_imagined_step_reward(self) -> float:
        """Bound training returns including stance matching and stationary support."""
        return (
            self.max_step_reward
            + 2 * self.cfg.imagined_contact_weight * self.cfg.control_dt
        )

    @staticmethod
    def _local(rotation: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        return matrix_vector_product(rotation.transpose(-1, -2), vector)

    @staticmethod
    def _orientation(rotation: torch.Tensor) -> torch.Tensor:
        return rotation[..., :, :2].transpose(-1, -2).flatten(-2)

    _heading = staticmethod(heading_rotation)

    @staticmethod
    def _angle_squared(rotation: torch.Tensor) -> torch.Tensor:
        # Only the angle magnitude enters the reward. atan2 preserves the
        # shortest angle at zero and pi without constructing an axis/quaternion.
        vector = (
            torch.stack(
                (
                    rotation[..., 2, 1] - rotation[..., 1, 2],
                    rotation[..., 0, 2] - rotation[..., 2, 0],
                    rotation[..., 1, 0] - rotation[..., 0, 1],
                ),
                -1,
            )
            * 0.5
        )
        sine = vector.norm(dim=-1)
        cosine = (rotation.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5
        return torch.atan2(sine, cosine).square()

    def links(self, state: State) -> LinkKinematics:
        """Compute all link poses and link-origin velocities."""
        return self.kinematics.evaluate(
            state["pos"], state["rot"], state["q"], state["v"], state["w"], state["qd"]
        )

    def observation(
        self,
        state: State,
        previous_action: torch.Tensor,
        encoder_bias: torch.Tensor,
        reference: State | None = None,
    ) -> torch.Tensor:
        """Joint position/velocity, local gyro/gravity and previous policy action."""
        gravity = -state["rot"][..., 2, :]
        orientation = xy = None
        if self.reference_orientation_history or self.xy_feedback:
            if reference is None:
                raise ValueError(
                    "Tracking history requires the matching reference frame"
                )
            if self.reference_orientation_history:
                relative = matrix_product(
                    state["rot"].transpose(-1, -2), reference["rot"]
                )
                orientation = self._orientation(relative)
            if self.xy_feedback:
                xy = self._local(
                    heading_rotation(state["rot"]), reference["pos"] - state["pos"]
                )[..., :2]
        return torch.cat(
            history_fields(
                position=state["q"] - self.resting_position + encoder_bias,
                velocity=state["qd"],
                gyro=self._local(state["rot"], state["w"]),
                gravity=gravity,
                action=previous_action,
                orientation=orientation,
                xy=xy,
            ),
            -1,
        )

    def actor_input(self, history: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """Build the same deployable observation for physical and imagined steps.

        FK uses the noisy encoders and IMU in the latest history frame. All
        link coordinates are measured at the pelvis, without base odometry.
        The reference is reconstructed from the first preview frame.
        """
        return self.actor_features(history, goal)[0]

    def preview_links(self, future: State, goal: torch.Tensor | None) -> BodyTarget:
        """Evaluate reference origins once per window without world-coordinate cancellation."""
        position, velocity = self.kinematics.moving_origins(
            future["q"], future["qd"], self._local(future["rot"], future["w"])
        )
        # Only heading previews have a reference up vector independent of
        # the imagined state. Use the exact rotation columns the actor sees.
        packed = None
        if goal is not None:
            x, y = goal[..., 3:9].chunk(2, -1)
            packed = self._target_features(position, velocity, x, y, None)
        return position, velocity, packed

    def actor_features(
        self,
        history: torch.Tensor,
        goal: torch.Tensor,
        paired: tuple[State, BodyTarget] | None = None,
    ) -> tuple[torch.Tensor, LocalLinks | None]:
        """Batch measured FK with reference FK or the next dynamics input.

        When reference links were computed in bulk, the second row instead
        evaluates the clean, adjoint-clipped state. Only the dynamics see it.
        """
        fields = (history.flatten(-2), goal)
        if not self.cfg.actor_body_errors:
            return torch.cat(fields, -1), None
        measured = history[..., -1, :]
        j = self.dof
        q, qd, gyro, gravity = measured[..., : 2 * j + 6].split((j, j, 3, 3), -1)
        x, y, ref_q, ref_qd, _, ref_gyro = goal[..., 3 : 15 + 2 * j].split(
            (3, 3, j, j, 3, 3), -1
        )
        if paired is not None:
            state, target = paired
            ref_q, ref_qd = state["q"], state["qd"]
            ref_gyro = self._local(state["rot"], state["w"])
        positions, velocities = self.kinematics.moving_origins(
            torch.stack((q + self.resting_position, ref_q), -2),
            torch.stack((qd, ref_qd), -2),
            torch.stack((gyro, ref_gyro), -2),
        )
        # Split each FK output once. Backward can then join both cotangents
        # directly instead of scattering into two zero-filled FK batches.
        position, other_position = positions.unbind(-3)
        velocity, other_velocity = velocities.unbind(-3)
        clean = (other_position, other_velocity) if paired is not None else None
        if paired is None:
            target = other_position, other_velocity, None
        target_p, target_v, packed = target
        if packed is None:
            up = None if self.cfg.reference_heading_preview else -gravity
            packed = self._target_features(target_p, target_v, x, y, up)
        return (
            torch.cat(
                (
                    *fields,
                    ((position - target_p).flatten(-2) / 0.1).clamp(-5, 5),
                    (velocity - target_v).flatten(-2).clamp(-5, 5),
                    *self._ground_features(position, -gravity),
                    packed,
                ),
                -1,
            ),
            clean,
        )

    def _target_features(
        self,
        position: torch.Tensor,
        velocity: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor,
        up: torch.Tensor | None,
    ) -> torch.Tensor:
        z = torch.linalg.cross(x, y)
        ref_up = (
            torch.stack((x[..., 2], y[..., 2], z[..., 2]), -1)
            if up is None
            else self._local(torch.stack((x, y, z), -1), up)
        )
        return torch.cat(
            (
                position.flatten(-2) / 0.3,
                velocity.flatten(-2),
                *self._ground_features(position, ref_up),
            ),
            -1,
        )

    @staticmethod
    def _ground_features(
        position: torch.Tensor, up: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        heights = (position * up.unsqueeze(-2)).sum(-1)
        heights = heights - heights.amin(-1, keepdim=True)
        return heights / 0.3, torch.exp(-heights / 0.03)

    def control(
        self,
        action: torch.Tensor,
        reference_qpos: torch.Tensor,
        encoder_bias: torch.Tensor,
        reference_qvel: torch.Tensor | None = None,
        *,
        setpoint_clip: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized setpoint and the actual encoder-corrected joint target."""
        setpoint = self.setpoint(action, reference_qpos, reference_qvel)
        if setpoint_clip:
            setpoint = setpoint.clamp(-setpoint_clip, setpoint_clip)
        target = self.resting_position + self.action_scale * setpoint - encoder_bias
        return setpoint, target

    def setpoint(
        self,
        action: torch.Tensor,
        reference_qpos: torch.Tensor,
        reference_qvel: torch.Tensor | None,
    ) -> torch.Tensor:
        """Normalize the reference residual without constructing a motor command."""
        if self.velocity_lead is not None:
            if reference_qvel is None:
                raise ValueError("Velocity feedforward requires reference velocity")
            reference_qpos = reference_qpos + self.velocity_lead * reference_qvel
        return (
            action
            + self.reference_weight
            * (reference_qpos - self.resting_position)
            / self.action_scale
        )

    def history_action(self, action: torch.Tensor, reference: State) -> torch.Tensor:
        """Encode the action used for observation history and rate cost."""
        if not self.cfg.setpoint_history:
            return action
        return self.setpoint(action, reference["q"], reference["qd"])

    def _goal_terms(self, state: State, future: State) -> dict[str, torch.Tensor]:
        rotation = state["rot"].unsqueeze(-3)
        relative = matrix_product(rotation.transpose(-1, -2), future["rot"])
        return dict(
            orientation=self._orientation(relative),
            position=future["q"],
            velocity=future["qd"],
            linear=self._local(future["rot"], future["v"]),
            angular=self._local(future["rot"], future["w"]),
        )

    def _displacement(self, origin: State, future: State) -> torch.Tensor:
        return self._local(
            origin["rot"].unsqueeze(-3), future["pos"] - origin["pos"].unsqueeze(-2)
        )

    def goal(
        self, state: State, future: State, *, position_frame: State | None = None
    ) -> torch.Tensor:
        """Encode a preview relative to the robot or a supplied position frame.

        With a position frame, only orientation is required from the robot.
        A heading-only preview uses the reference for both terms, so no
        measured root transform enters the goal or its pathwise gradient.
        """
        origin = state if position_frame is None else position_frame
        if self.cfg.reference_heading_preview:
            if position_frame is None:
                raise ValueError("A heading preview requires the current reference")
            state = origin = {
                "pos": position_frame["pos"],
                "rot": heading_rotation(position_frame["rot"]),
            }
        return torch.cat(
            preview_fields(
                self._displacement(origin, future), **self._goal_terms(state, future)
            ),
            -1,
        ).flatten(-2)

    def goals(
        self,
        state: State,
        reference: State,
        future: State,
        *,
        reference_goal: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Keep root error observable to the critic, even with a precomputed heading preview."""
        if self.cfg.reference_heading_preview and self.cfg.critic_root_error:
            actor = critic = (
                self.goal(state, future, position_frame=reference)
                if reference_goal is None
                else reference_goal
            )
        else:
            terms = self._goal_terms(state, future)
            critic = torch.cat(
                preview_fields(self._displacement(state, future), **terms), -1
            ).flatten(-2)
            actor = critic
            if self.cfg.reference_heading_preview:
                actor = self.goal(state, future, position_frame=reference)
            elif self.reference_displacement:
                actor = torch.cat(
                    preview_fields(self._displacement(reference, future), **terms), -1
                ).flatten(-2)
        if self.cfg.critic_root_error:
            basis = (
                self._heading(state["rot"])
                if self.cfg.critic_tracking_errors
                else state["rot"]
            )
            error = self._local(basis, reference["pos"] - state["pos"])
            critic = torch.cat((critic, error), -1)
        return actor, critic

    def features(
        self, state: State, links: LinkKinematics | None = None
    ) -> torch.Tensor:
        """Heading-invariant root/joint state and movable-link positions/velocities."""
        links = links or self.links(state)
        return heading_kinematic_features(
            state["pos"],
            state["rot"],
            state["v"],
            state["w"],
            state["q"],
            state["qd"],
            self.resting_position,
            links.position.index_select(-2, self.moving),
            links.linear_velocity.index_select(-2, self.moving),
        )

    def _aligned_positions(
        self, state: State, reference: State, rp: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alignment = matrix_product(
            self._heading(state["rot"]),
            self._heading(reference["rot"]).transpose(-1, -2),
        ).unsqueeze(-3)
        anchor = torch.cat(
            (state["pos"][..., :2], reference["pos"][..., 2:3]), -1
        ).unsqueeze(-2)
        aligned = anchor + matrix_vector_product(
            alignment, rp - reference["pos"].unsqueeze(-2)
        )
        return alignment, aligned

    @property
    def critic_feature_dim(self) -> int:
        """World features plus optional joint, orientation and tracked-link errors."""
        if self.cfg.critic_tracking_errors:
            return self.feature_dim + self.dof + 6 + 3 * self.tracked.numel()
        return self.feature_dim

    def critic_features(
        self,
        state: State,
        reference: State,
        links: LinkKinematics | None = None,
        reference_links: LinkKinematics | None = None,
    ) -> torch.Tensor:
        """Keep the model prefix intact. Only the critic receives tracking errors."""
        links = links or self.links(state)
        features = self.features(state, links)
        if not self.cfg.critic_tracking_errors:
            return features
        ref = reference_links or self.links(reference)
        _, aligned = self._aligned_positions(
            state, reference, ref.position.index_select(-2, self.tracked)
        )
        delta = aligned - links.position.index_select(-2, self.tracked)
        body = self._local(self._heading(state["rot"]).unsqueeze(-3), delta)
        relative = matrix_product(state["rot"].transpose(-1, -2), reference["rot"])
        return torch.cat(
            (
                features,
                reference["q"] - state["q"],
                body.flatten(-2),
                self._orientation(relative),
            ),
            -1,
        )

    def tracking_errors(
        self,
        state: State,
        reference: State,
        links: LinkKinematics | None = None,
        reference_links: LinkKinematics | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return six squared errors before reward scaling.

        Body pose errors average over tracked links after aligning reference
        heading and horizontal root position. The optional heading alignment
        rotates both reference velocities by the same yaw difference. Root
        pose always uses world coordinates. Vector errors sum over axes and
        orientation uses the squared rotation angle in radians.
        """
        links = links or self.links(state)
        reference_links = reference_links or self.links(reference)
        p = links.position.index_select(-2, self.tracked)
        r = links.rotation.index_select(-3, self.tracked)
        rp = reference_links.position.index_select(-2, self.tracked)
        rr = reference_links.rotation.index_select(-3, self.tracked)
        alignment, aligned = self._aligned_positions(state, reference, rp)
        linear = reference_links.linear_velocity
        angular = reference_links.angular_velocity
        if self.cfg.align_body_velocity_heading:
            linear = matrix_vector_product(alignment, linear)
            angular = matrix_vector_product(alignment, angular)
        errors = (
            (p - aligned).square().sum(-1).mean(-1),
            self._angle_squared(
                matrix_product(matrix_product(alignment, rr), r.transpose(-1, -2))
            ).mean(-1),
            (links.linear_velocity - linear)
            .index_select(-2, self.tracked)
            .square()
            .sum(-1)
            .mean(-1),
            (links.angular_velocity - angular)
            .index_select(-2, self.tracked)
            .square()
            .sum(-1)
            .mean(-1),
            (state["pos"] - reference["pos"]).square().sum(-1),
            self._angle_squared(
                matrix_product(reference["rot"], state["rot"].transpose(-1, -2))
            ),
        )
        return dict(zip(self.reward_names[:6], errors))

    def reward(
        self,
        state: State,
        reference: State,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        links: LinkKinematics | None = None,
        reference_links: LinkKinematics | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute weighted tracking terms and the duration-scaled total reward."""
        errors = self.tracking_errors(state, reference, links, reference_links)
        return self._reward_from_errors(state, action, previous_action, errors)

    def _reward_from_errors(
        self,
        state: State,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        errors: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        values = [
            weight * torch.exp(-error / (scale * scale))
            for weight, scale, error in zip(
                self.cfg.reward_weights, self.cfg.reward_scales, errors.values()
            )
        ]
        values.extend(
            (
                self.cfg.reward_weights[6]
                * (action - previous_action).square().sum(-1),
                self.cfg.reward_weights[7]
                * (
                    torch.relu(self.soft_limits[:, 0] - state["q"])
                    + torch.relu(state["q"] - self.soft_limits[:, 1])
                ).sum(-1),
            )
        )
        return sum(values) * self.cfg.control_dt, dict(zip(self.reward_names, values))

    def analytics(
        self,
        state: State,
        reference: State,
        future: State,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        encoder_bias: torch.Tensor,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        """Evaluate a physical transition, reusing its link kinematics."""
        links = self.links(state)
        if self.observe_links is not None:
            self.observe_links(links)
        reference_links = self.links(reference)
        errors = self.tracking_errors(state, reference, links, reference_links)
        reward, terms = self._reward_from_errors(state, action, previous_action, errors)
        failed, continuation = self.termination(state, reference)
        goal, critic_goal = self.goals(state, reference, future)
        return {
            "reward": reward,
            "reward_terms": terms,
            "tracking_errors": errors,
            "failed": failed,
            "continuation": continuation,
            "observation": self.observation(state, action, encoder_bias, reference),
            "goal": goal,
            "critic_goal": critic_goal,
            "features": self.critic_features(state, reference, links, reference_links),
        }

    @staticmethod
    def _fall_errors(
        state: State, reference: State
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            (state["pos"][..., 2] - reference["pos"][..., 2]).abs(),
            (state["rot"][..., 2, 2] - reference["rot"][..., 2, 2]).abs(),
        )

    def _failure_masks(
        self, height: torch.Tensor, tilt: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        return {
            "height": height > self.cfg.height_threshold,
            "tilt": tilt > self.cfg.tilt_threshold,
        }

    def failure_margin(self, state: State, reference: State) -> torch.Tensor:
        """Maximum fraction of the height and tilt limits reached by each row."""
        height, tilt = self._fall_errors(state, reference)
        return torch.maximum(
            height / self.cfg.height_threshold, tilt / self.cfg.tilt_threshold
        )

    def failure_reasons(
        self, state: State, reference: State
    ) -> dict[str, torch.Tensor]:
        """Return height and tilt failure masks; both may apply to one state.

        Tilt is the absolute difference between the two root rotations' vertical
        axis dot products with world up, matching the termination criterion.
        """
        return self._failure_masks(*self._fall_errors(state, reference))

    def termination(
        self, state: State, reference: State
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return hard failure and differentiable continuation probability."""
        height, tilt = self._fall_errors(state, reference)
        c = self.cfg
        reasons = self._failure_masks(height, tilt)
        hard = reasons["height"] | reasons["tilt"]
        continuation = torch.sigmoid(
            (c.height_threshold - height) / c.height_temperature
        ) * torch.sigmoid((c.tilt_threshold - tilt) / c.tilt_temperature)
        return hard, continuation
