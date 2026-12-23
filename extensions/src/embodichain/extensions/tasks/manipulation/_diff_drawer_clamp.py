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

"""Clamp-and-pull reward shared by the differentiable drawer tasks.

The drawer only counts as opened when the two finger pads hold the handle bar,
one on top of it and one underneath, for most of the pull. The reward pays the
opening in proportion to a smooth measure of that hold.
"""

# Task equations adapted from Isaac Lab v3.0.0 (BSD-3-Clause).
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Mapping

import torch

from embodichain.utils import configclass
from embodichain.utils.math import matrix_from_quat

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

    from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv

__all__ = [
    "Box",
    "ClampDrawer",
    "ClampDrawerCfg",
    "DrawerLayout",
    "FRANKA_DRAWER",
    "OPENARM_DRAWER",
]

_Step = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    dict[str, torch.Tensor],
    dict[str, Any],
]


@dataclass(frozen=True)
class Box:
    """Collision box that is axis-aligned in the frame of its link."""

    pos: tuple[float, float, float]
    """Box centre in the link frame [m]."""

    half: tuple[float, float, float]
    """Half extents along the link axes [m]."""


@dataclass(frozen=True)
class DrawerLayout:
    """Robot and cabinet constants of one drawer scene."""

    hand_body: str
    left_body: str
    right_body: str
    drawer_body: str
    joints: tuple[str, ...]
    """Seven arm joints followed by the two finger joints, in target order."""

    drawer_joint: str
    home: tuple[float, ...]
    """Default position of :attr:`joints`."""

    tcp_offset: float
    """Distance from the hand frame to the grasp point along the hand z axis [m]."""

    handle_origin: tuple[float, float]
    """Handle point in the drawer frame, along its x and z axes [m]."""

    finger_height: float
    finger_y: float
    opening: float
    """Largest target of one finger joint [m]."""

    aperture: float
    """Distance between the pads with both fingers open [m]."""

    arm_scale: float
    """Radians of arm joint target per unit of action."""

    action_rate: float
    """Weight of the squared action change."""

    joint_speed: tuple[float, ...]
    """Weight of each squared joint speed of :attr:`joints`."""

    handle: tuple[Box, ...]
    """Handle boxes in the drawer frame, the gripped bar first."""

    left_pad: Box
    right_pad: Box


@configclass
class ClampDrawerCfg:
    """Optional terms of the clamp reward. The defaults switch all of them off."""

    effort: float = 0.0
    """Weight of the squared gap between the arm command and the arm position."""

    margin: float = 1.0
    """Share of the action range that spans the whole command range. Below one,
    the part of an action beyond that share has no effect and is charged."""

    range: float = 1.0
    """Weight of the charge on the part of an action beyond :attr:`margin`."""

    between: int = 0
    """With 1, the closing terms pay only with the bar between the fingers.
    With 2, the approach term also keeps its wide gate, so it pays from a distance."""

    posture: float = 0.0
    """Weight of the squared distance of the arm joints from the home posture."""

    funnel: float = 0.0
    """Metres in front of the handle the reach term aims at per metre of height error."""

    seat_both: bool = False
    """Pay a finger face for its depth on the bar only with both faces on their
    own sides of the bar."""

    align: float = 0.0
    """Weight of a term that pays the alignment of the fingers with the handle
    linearly: the cosine between the finger axis and the vertical of the handle,
    one for the left finger straight above the right one. The alignment term of
    the upstream reward is quadratic in this cosine and has no slope for level
    fingers, the posture an arm with a forearm roll starts in."""

    facing: bool = False
    """Pay the hold term and the opening terms in proportion to the squared
    cosine between the approach axis of the hand and the opening direction of
    the drawer. A pull that swings the hand sideways opens the drawer part of
    the way and ends with the arm stretched out and the wrist on its joint
    limits; the pull that opens it all the way keeps the hand facing the
    drawer. The hold measure that the success counts is not scaled."""

    touch: float = 0.0
    """Share of the opening terms that is paid only at the steps where both pads
    touch the handle, the contact the success measure counts. The hold measure
    is a function of the pad poses and stays near its full value with a pad a
    fraction of a millimetre off the bar. The contact is read from the contact
    list and has no gradient."""

    @classmethod
    def from_dict(cls, options: Mapping[str, Any] | None) -> ClampDrawerCfg:
        """Build the options from an ``env.extensions`` mapping.

        Args:
            options: Option values by field name, or ``None`` for the defaults.

        Returns:
            The validated options.
        """
        options = dict(options or {})
        unknown = set(options) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown clamp_drawer options: {sorted(unknown)}.")
        cfg = cls(**options)
        if not 0.0 < cfg.margin <= 1.0 or cfg.between not in (0, 1, 2):
            raise ValueError("clamp_drawer needs 0 < margin <= 1 and between in 0..2.")
        if not 0.0 <= cfg.touch <= 1.0 or cfg.align < 0.0:
            raise ValueError("clamp_drawer needs 0 <= touch <= 1 and align >= 0.")
        return cfg


# Finger speed limits of both robots are not part of the model; the arm speed
# weights of the OpenArm are the Isaac Lab 3.0.0 weight (5.0 under a 0.3 rad/s
# limit) taken relative to each joint's own limit.
_OPENARM_SPEED = (2.175,) * 4 + (2.61,) * 3

OPENARM_DRAWER = DrawerLayout(
    hand_body="openarm_link7",
    left_body="openarm_left_finger",
    right_body="openarm_right_finger",
    drawer_body="drawer_bottom",
    joints=tuple(f"openarm_joint{i}" for i in range(1, 8))
    + ("openarm_finger_joint1", "openarm_finger_joint2"),
    drawer_joint="drawer_bottom_joint",
    home=(1.57, 0.0, -1.57, 1.57, 0.0, 0.0, 0.0, 0.044, 0.044),
    tcp_offset=0.1931 - 0.003,
    handle_origin=(0.222, 0.005),
    finger_height=0.075,
    finger_y=0.005,
    opening=0.044,
    aperture=0.088,
    # Clamping the handle needs joint 5 at its limit, a quarter turn from home.
    arm_scale=1.5708,
    action_rate=0.05,
    joint_speed=tuple(5.0 * (0.3 / v) ** 2 for v in _OPENARM_SPEED) + (0.0001,) * 2,
    handle=(
        Box((0.22725, 0.0, 0.0075), (0.00525, 0.05625, 0.0075)),
        Box((0.21375, -0.0525, 0.0075), (0.015, 0.0075, 0.001875)),
        Box((0.21375, 0.0525, 0.0075), (0.015, 0.0075, 0.001875)),
    ),
    left_pad=Box((0.0, 0.0025, 0.06), (0.012, 0.0075, 0.0205)),
    right_pad=Box((0.0, -0.0025, 0.06), (0.012, 0.0075, 0.0205)),
)

FRANKA_DRAWER = DrawerLayout(
    hand_body="panda_hand",
    left_body="panda_leftfinger",
    right_body="panda_rightfinger",
    drawer_body="drawer_top",
    joints=tuple(f"panda_joint{i}" for i in range(1, 8))
    + ("panda_finger_joint1", "panda_finger_joint2"),
    drawer_joint="drawer_top_joint",
    home=(0.0, -1.1, 0.0, -2.810, 0.0, 3.037, 0.741, 0.04, 0.04),
    tcp_offset=0.1034,
    handle_origin=(0.305, 0.01),
    finger_height=0.046,
    finger_y=0.0,
    opening=0.04,
    aperture=0.08,
    arm_scale=1.0,
    action_rate=0.01,
    joint_speed=(0.0001,) * 9,
    handle=(
        Box((0.303, 0.0, 0.01), (0.007, 0.075, 0.01)),
        Box((0.285, -0.07, 0.01), (0.02, 0.01, 0.0025)),
        Box((0.285, 0.07, 0.01), (0.02, 0.01, 0.0025)),
    ),
    left_pad=Box((0.0, 0.00758, 0.04525), (0.00875, 0.0076, 0.00825)),
    right_pad=Box((0.0, 0.00758, 0.04525), (0.00875, 0.0076, 0.00825)),
)


def _gate(
    value: torch.Tensor, threshold: float | torch.Tensor, ideal: float | torch.Tensor
) -> torch.Tensor:
    """Soft version of a hard condition: 0.5 at ``threshold``, about 0.98 at ``ideal``."""
    return torch.sigmoid((value - threshold) * 4.0 / (ideal - threshold))


def _touch_gated(
    hold: torch.Tensor, touching: torch.Tensor, share: float
) -> torch.Tensor:
    """Scale the hold measure by the contact of both pads with the handle.

    Args:
        hold: Hold measure of shape ``(num_envs,)``.
        touching: Whether both pads touch the handle, of shape ``(num_envs,)``.
        share: Share of the hold that needs the contact, in [0, 1].

    Returns:
        The hold where both pads touch and ``(1 - share) * hold`` elsewhere. The
        contact condition carries no gradient.
    """
    if not share:
        return hold
    return hold * (1.0 - share + share * touching.to(hold.dtype))


class ClampDrawer:
    """Action mapping, reward and success measure of the clamp-and-pull drawer task.

    One instance serves one environment. It reads the scene only through the
    dynamics view of that environment, so the same code drives every robot
    described by a :class:`DrawerLayout`.

    Args:
        env: Managed differentiable environment, after its transition is bound.
        layout: Constants of the robot and cabinet in the scene.
        cfg: Optional reward terms.
        smoothing: ``None`` for the default action mapping. Otherwise the weight
            of a new action in the arm target and the share of each arm joint
            range an action reaches, which select the action of the Isaac Lab
            Franka task (see :meth:`map_smoothed_action`).
    """

    #: Hold above which a step with both pads on the handle counts as clamped.
    CLAMPED = 0.5
    #: Share of the pull the handle has to be clamped for.
    SHARE = 0.8
    #: Opening from which a step counts as part of the pull [m].
    PULLING = 0.02
    #: Slack of the test that places a contact point on a box [m].
    TOUCH = 1.0e-3

    def __init__(
        self,
        env: DifferentiableEnv,
        layout: DrawerLayout,
        cfg: ClampDrawerCfg,
        smoothing: tuple[float, float] | None = None,
    ) -> None:
        view = env.dynamics_view
        new = lambda values: torch.tensor(  # noqa: E731
            values, dtype=torch.float32, device=env.device
        )
        self.view, self.layout, self.cfg = view, layout, cfg
        self.num_envs, self.device = env.num_envs, env.device
        self.qadr = view.joint_qpos_indices(layout.joints)
        self.dadr = view.joint_dof_indices(layout.joints)
        self.drawer_qadr = view.joint_qpos_index(layout.drawer_joint)
        self.drawer_dadr = view.joint_dof_index(layout.drawer_joint)
        self.home = new(layout.home)
        lower, upper = view.joint_limits(layout.joints)
        self.lower, self.upper = lower[:7], upper[:7]
        self.reset_lower, self.reset_upper = lower, upper
        self.smoothing = smoothing
        if smoothing is not None:
            if cfg.effort or cfg.margin < 1.0:
                raise ValueError(
                    "The smoothed action does not support the effort and margin "
                    "options of clamp_drawer."
                )
            middle = 0.5 * (self.lower + self.upper)
            reach = 0.5 * smoothing[1] * (self.upper - self.lower)
            self.aim_lower, self.aim_upper = middle - reach, middle + reach
        self.stroke = float(view.joint_limits((layout.drawer_joint,))[1][0])
        # Opening counted as open: three quarters of the drawer's travel.
        self.line = 0.75 * self.stroke
        self.speed_weight = new(layout.joint_speed)
        self.bodies = view.body_local_indices(
            (layout.hand_body, layout.left_body, layout.right_body, layout.drawer_body)
        )
        self.bar = (new(layout.handle[0].pos), new(layout.handle[0].half))
        self.physics_dt = float(env.sim.sim_config.physics_dt)
        # Python copies: reading a device tensor is not allowed inside a captured graph.
        self.bar_half_z = float(layout.handle[0].half[2])
        self.handle = [(new(box.pos), new(box.half)) for box in layout.handle]
        self.pads = [
            (new(box.pos), new(box.half)) for box in (layout.left_pad, layout.right_pad)
        ]
        # Home-pose kinematics give the gripping face of each pad (the face turned
        # to the other pad) and the direction from the right finger to the left one.
        with torch.no_grad():
            start = view.empty_mujoco_state()
            start[:, self.qadr] = self.home
            pos, rot = self._poses(env._functional_state_from_mujoco(start))
        pos, rot = pos[0], rot[0]
        self.finger_axis = rot[0].T @ (pos[1] - pos[2])
        self.finger_axis = self.finger_axis / self.finger_axis.norm()
        centres = [pos[1 + i] + rot[1 + i] @ self.pads[i][0] for i in range(2)]
        self.faces = []
        for i in range(2):
            across = rot[1 + i].T @ (centres[1 - i] - centres[i])
            k = int(across.abs().argmax())
            normal = torch.zeros(3, device=env.device)
            normal[k] = torch.sign(across[k])
            centre, half = self.pads[i]
            edges = [
                torch.eye(3, device=env.device)[j] * half[j] for j in range(3) if j != k
            ]
            self.faces.append((centre + normal * half[k], normal, *edges))

    def initial_task_state(self, count: int) -> dict[str, torch.Tensor]:
        """Return fresh task memory for ``count`` worlds.

        Args:
            count: Number of worlds to initialise.

        Returns:
            The previous action and the running measures of the pull. With the
            smoothed action also the arm target, infinite until the first step.
        """
        zeros = lambda *shape: torch.zeros(  # noqa: E731
            (count, *shape), dtype=torch.float32, device=self.device
        )
        task = {
            "prev_action": zeros(8),
            "peak": zeros(),
            "crossed": zeros(),
            "pull_steps": zeros(),
            "clamp_steps": zeros(),
        }
        if self.smoothing is not None:
            task["arm_target"] = torch.full_like(zeros(7), torch.inf)
        return task

    def initial_joint_positions(self, rng: torch.Generator | None) -> torch.Tensor:
        """Sample the arm and finger start positions around the home posture.

        Args:
            rng: Generator of the reset, or ``None`` inside a captured graph.

        Returns:
            Joint positions of shape ``(num_envs, 9)``, inside the joint range.
        """
        delta = torch.empty(
            (self.num_envs, 9), dtype=torch.float32, device=self.device
        ).uniform_(-0.1, 0.1, generator=rng)
        return (self.home + delta).clamp(min=self.reset_lower, max=self.reset_upper)

    def command(self, action: torch.Tensor) -> torch.Tensor:
        """Map the policy action to the command the task uses.

        Args:
            action: Policy action of shape ``(num_envs, 8)``.

        Returns:
            The command, equal to the action unless ``margin`` is below one.
            With the smoothed action the gripper entry is -1 (shut) for a
            negative action and 1 (open) otherwise.
        """
        if self.smoothing is not None:
            grip = torch.where(action[:, 7:8] < 0.0, -1.0, 1.0)
            return torch.cat((action[:, :7], grip), dim=-1)
        if self.cfg.margin < 1.0:
            return (action / self.cfg.margin).clamp(-1.0, 1.0)
        return action

    def map_action(self, action: torch.Tensor) -> dict[str, torch.Tensor]:
        """Turn one action into joint position targets.

        The arm target is the home posture plus the scaled command, held inside
        the joint range. Each finger joint has its own drive and closes until it
        meets the handle, so the grip centres itself.

        Args:
            action: Policy action of shape ``(num_envs, 8)``.

        Returns:
            The control mapping with targets in ``layout.joints`` order.
        """
        command = self.command(action)
        arm = (self.home[:7] + self.layout.arm_scale * command[:, :7]).clamp(
            self.lower, self.upper
        )
        fingers = 0.5 * self.layout.opening * (1.0 + command[:, 7:8].clamp(-1.0, 1.0))
        return {"target": torch.cat((arm, fingers, fingers), dim=-1)}

    def map_smoothed_action(
        self,
        state: FunctionalSolverState,
        action: torch.Tensor,
        task: dict[str, torch.Tensor],
        interval: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Turn one action into the joint position targets of the Isaac Lab Franka task.

        The arm action is held inside [-1, 1] and spans the reachable share of
        each joint range. The arm target moves towards it by the smoothing
        weight once per control step, starting from the joint positions of the
        reset, and stays inside the same share of the range. The gripper is
        open or shut.

        Args:
            state: Functional state at the start of the physics interval.
            action: Policy action of shape ``(num_envs, 8)``.
            task: Task memory holding the arm target of the previous step.
            interval: Zero-based physics interval inside the control step.

        Returns:
            The control mapping with targets in ``layout.joints`` order, and the
            task memory with the arm target of this control step.
        """
        if self.smoothing is None:
            raise RuntimeError("The smoothed action is not selected.")
        arm = task["arm_target"]
        if interval == 0:
            current = self.view.qpos(state)[:, self.qadr[:7]]
            arm = torch.where(torch.isinf(arm), current, arm)
            share = 0.5 * (action[:, :7].clamp(-1.0, 1.0) + 1.0)
            aim = self.aim_lower + share * (self.aim_upper - self.aim_lower)
            weight = self.smoothing[0]
            arm = (weight * aim + (1.0 - weight) * arm).clamp(
                self.aim_lower, self.aim_upper
            )
            task = {**task, "arm_target": arm}
        fingers = 0.5 * self.layout.opening * (1.0 + self.command(action)[:, 7:8])
        return {"target": torch.cat((arm, fingers, fingers), dim=-1)}, task

    def _poses(self, state: FunctionalSolverState) -> tuple[torch.Tensor, torch.Tensor]:
        """Positions and rotation matrices of hand, left finger, right finger, drawer."""
        pos, quat = self.view.body_poses(state, self.bodies)
        return pos, matrix_from_quat(quat)

    def _offset(self, pos: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
        """Vector from the grasp point of the hand to the handle point."""
        hand = pos[:, 0] + self.layout.tcp_offset * rot[:, 0, :, 2]
        handle = (
            pos[:, 3]
            + self.layout.handle_origin[0] * rot[:, 3, :, 0]
            + self.layout.handle_origin[1] * rot[:, 3, :, 2]
        )
        return handle - hand

    def observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Read the 31-dimensional observation of the drawer tasks.

        Args:
            state: Functional state to observe.
            task: Task memory holding the previous action.

        Returns:
            Joint offsets from home, joint speeds, drawer position and speed,
            hand-to-handle vector and previous action. With the smoothed action
            the previous action is held inside [-5, 5], as in Isaac Lab.
        """
        qpos, qvel = self.view.qpos(state), self.view.qvel(state)
        last = task["prev_action"]
        if self.smoothing is not None:
            last = last.clamp(-5.0, 5.0)
        return torch.cat(
            (
                qpos[:, self.qadr] - self.home,
                qvel[:, self.dadr],
                qpos[:, self.drawer_qadr : self.drawer_qadr + 1],
                qvel[:, self.drawer_dadr : self.drawer_dadr + 1],
                self._offset(*self._poses(state)),
                last,
            ),
            dim=-1,
        )

    def pads_on_handle(
        self, state: FunctionalSolverState, pos: torch.Tensor, rot: torch.Tensor
    ) -> torch.Tensor:
        """Tell for each finger pad whether it touches the handle.

        A contact counts when it is closed and its point lies on the pad and on
        one of the handle boxes. Contacts are found at the start of the last
        physics step, so each box is moved back by one step of its body's
        velocity before the test.

        Args:
            state: Functional state whose contacts are read.
            pos: Body positions from :meth:`_poses`.
            rot: Body rotations from :meth:`_poses`.

        Returns:
            Boolean tensor of shape ``(num_envs, 2)``, left pad first.
        """
        contacts = self.view.contacts(state)
        point = contacts.pos.detach()
        dist = contacts.dist.detach()
        closed = (dist <= 0.0) & (contacts.normal.detach().abs().sum(-1) > 0.0)
        slack = self.TOUCH + dist.abs()
        velocity = state.physical["body_qd"].detach()
        velocity = velocity.reshape(pos.shape[0], -1, 6)[:, self.bodies, :3]
        origin = pos.detach() - self.physics_dt * velocity
        rot = rot.detach()

        def on(body: int, box: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            centre = origin[:, body] + (rot[:, body] @ box[0])
            local = (point - centre[:, None]) @ rot[:, body]
            return (local.abs() <= box[1] + slack[..., None]).all(-1)

        handle = on(3, self.handle[0])
        for box in self.handle[1:]:
            handle = handle | on(3, box)
        return torch.stack(
            [(closed & handle & on(1 + i, self.pads[i])).any(-1) for i in range(2)],
            dim=-1,
        )

    def _hold(
        self,
        pos: torch.Tensor,
        rot: torch.Tensor,
        command: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """How well the two pads clamp the handle bar, in [0, 1], and the seat term.

        The gripping face of the left pad has to lie on the top face of the bar
        and that of the right pad on its bottom face, with the gripper commanded
        shut around the bar.
        """
        centre, half = self.bar
        axes = rot[:, 3]
        centre = pos[:, 3] + axes @ centre
        to_bar = axes.transpose(1, 2)
        hold: torch.Tensor | float = 1.0
        clearance: torch.Tensor | float = 0.0
        seated: torch.Tensor | float = 0.0
        sides: torch.Tensor | float = 1.0
        close: torch.Tensor | float = 0.0
        for body, (face, normal, first, second), side in zip(
            (1, 2), self.faces, (1.0, -1.0)
        ):
            point = pos[:, body] + rot[:, body] @ face
            # Half extents of the face along the bar's depth and length, and how flat it lies.
            spread = sum(
                (to_bar @ (rot[:, body] @ edge).unsqueeze(-1)).squeeze(-1).abs()
                for edge in (first, second)
            )
            flat = (
                (to_bar @ (rot[:, body] @ normal).unsqueeze(-1))
                .squeeze(-1)[:, 2]
                .square()
            )
            # Face centre in the bar frame: depth, length, height.
            offset = (to_bar @ (point - centre).unsqueeze(-1)).squeeze(-1)
            height = side * offset[:, 2]
            gap = height - half[2]
            # How close the face centre is to the bar in depth and, past its ends,
            # in length, for a face on its own side of the bar that has not closed
            # below the level of the bar surface. The hold only starts to pay where
            # the face overlaps the bar and the reach term is flat within 3 cm of
            # the handle; this slope reaches a few centimetres out. A gripper shut
            # tighter than the bar in front of it cannot slide over the bar, and
            # loses the term until it opens again.
            past = (offset[:, 1].abs() - half[1]).clamp(min=0.0)
            own = _gate(height, 0.0, 0.5 * half[2])
            near = _gate(gap, -0.002, 0.0) / (
                1.0 + (offset[:, 0].square() + past.square()) / 0.02**2
            )
            seated = seated + 0.5 * own * near
            # Paying each face on its own drew the lower finger to the bar while
            # the upper one was still below it, and that pay was lost again on the
            # way out, so the hand stayed with a finger under the bar. With
            # seat_both the faces are paid only once the bar is between them.
            sides, close = sides * own, close + 0.5 * near
            if self.cfg.seat_both and side < 0:
                seated = sides * close
            # On its side of the bar, overlapping it, lying flat on it and touching
            # it. The gates are logistic, so each one gets a band in which it is
            # above 0.995: the face centre no further from the bar centre than half
            # of their joint half extents (the gate is at 0.02 where they stop
            # overlapping), within 13 degrees of flat (0.005 at 30 degrees) and
            # within a millimetre of the bar (0.5 at 3 mm).
            reach = (half[:2] + spread[:, :2]).square()
            hold = (
                hold
                * _gate(height, 0.0, 0.5 * half[2])
                * _gate(offset[:, 0].square(), 0.678 * reach[:, 0], 0.356 * reach[:, 0])
                * _gate(offset[:, 1].square(), 0.678 * reach[:, 1], 0.356 * reach[:, 1])
                * _gate(flat, 0.85, 0.925)
                # Near the surface earns part of the credit, touching it the rest:
                # a hand that sits a millimetre off the middle of the bar presses
                # one pad in and leaves the other just clear of it.
                * (
                    0.3
                    + 0.35 * _gate(gap, 0.003, 0.0015)
                    + 0.35 * _gate(gap, 0.0005, -0.0005)
                )
            )
            clearance = clearance + (gap - 0.001).clamp(min=0.0)
        travel = self.layout.aperture - 2.0 * self.bar_half_z
        closed = 1.0 - (clearance / travel).clamp(0.0, 1.0)
        # Closing: the commanded opening against the thickness of the bar. One half
        # at 2 cm wider than the bar, 0.98 at the bar thickness. The slope spans the
        # open range, so commanding the gripper shut around the bar pays before the
        # pads arrive; a command that alternates around an open gripper cannot fake it.
        target = 0.5 * self.layout.aperture * (1.0 + command[:, 7].clamp(-1.0, 1.0))
        press = _gate(2.0 * half[2] - target, -0.02, 0.0)
        return hold * closed * press, seated

    def evaluate(
        self,
        previous: FunctionalSolverState,
        action: torch.Tensor,
        successor: FunctionalSolverState,
        task: dict[str, torch.Tensor],
    ) -> _Step:
        """Score one transition and update the measures of the pull.

        Args:
            previous: Functional state before the control step.
            action: Policy action of the control step.
            successor: Functional state after the control step.
            task: Task memory from :meth:`initial_task_state`.

        Returns:
            Reward, termination, truncation, successor task memory and info. The
            ``success`` flag is true once the drawer has passed three quarters of
            its travel with both pads clamping the handle for at least 80% of
            the pull.
        """
        cfg, layout, view = self.cfg, self.layout, self.view
        issued = action
        command, prev_command = self.command(action), self.command(task["prev_action"])
        qpos, qvel = view.qpos(successor), view.qvel(successor)
        q, v = qpos[:, self.qadr], qvel[:, self.dadr]
        drawer = qpos[:, self.drawer_qadr]
        pos, rot = self._poses(successor)
        hand_r, drawer_r = rot[:, 0], rot[:, 3]

        offset = self._offset(pos, rot)
        distance2 = offset.square().sum(1)
        distance = (distance2 + 1e-12).sqrt()
        reach2, reach_distance = distance2, distance
        if cfg.funnel:
            # The plain distance pays a hand that goes in below the bar as much as
            # one that lines up in front of it first. The first one ends with a
            # finger under the bar, which then blocks the way up. Here the point to
            # reach lies in front of the handle by this many metres per metre of
            # height error, so the hand lines up before it goes in.
            depth = (offset * drawer_r[:, :, 0]).sum(1)
            height = (offset[:, 2].square() + 1e-8).sqrt() - 1e-4
            reach2 = distance2 - depth.square() + (depth + cfg.funnel * height).square()
            reach_distance = (reach2 + 1e-12).sqrt()
        reach = (1.0 + _gate(reach_distance, 0.2, 0.0)) / (1.0 + reach2).square()
        # Approach along the drawer's inward axis with the left finger above the right one.
        z = -(hand_r[:, :, 2] * drawer_r[:, :, 0]).sum(1)
        a = ((hand_r @ self.finger_axis) * drawer_r[:, :, 2]).sum(1)
        orient = 0.5 * (z * z.abs() + a * a.abs())
        handle = pos[:, 3, 2] + layout.handle_origin[1]
        left = pos[:, 1, 2] + layout.finger_height * rot[:, 1, 2, 2]
        right = pos[:, 2, 2] + layout.finger_height * rot[:, 2, 2, 2]
        if layout.finger_y:
            left = left - layout.finger_y * rot[:, 1, 2, 1]
            right = right + layout.finger_y * rot[:, 2, 2, 1]
        half = 0.5 * layout.aperture
        around = _gate(handle - right, 0.0, half) * _gate(left - handle, 0.0, half)
        spread = 0.08 - (left - handle).abs() - (right - handle).abs()
        approach = around * spread
        grasp = _gate(distance, 0.03, 0.0) * (layout.aperture - q[:, 7] - q[:, 8])
        if cfg.between:
            # The wide gate is at 0.98 only half an opening away from the handle, so
            # it took the pay back as the fingers closed, and a gripper that shut
            # next to the bar was paid and could not slide over the bar any more.
            # This gate is at 0.98 with the fingers on the faces of the bar.
            reach_z = self.bar_half_z
            between = _gate(handle - right, 0.0, reach_z) * _gate(
                left - handle, 0.0, reach_z
            )
            near = between + around - between * around if cfg.between == 2 else between
            approach = near * spread
            grasp = between * grasp
        hold, seated = self._hold(pos, rot, command)
        with torch.no_grad():
            touching = self.pads_on_handle(successor, pos.detach(), rot.detach()).all(
                -1
            )
        # The opening terms keep their upstream sizes, measured as a fraction of
        # the travel and paid in proportion to the hold.
        grip = _touch_gated(hold, touching, cfg.touch)
        held = hold
        if cfg.facing:
            # One for a hand that points straight into the drawer front.
            facing = z.clamp(min=0.0).square()
            grip, held = grip * facing, hold * facing
        part = drawer / self.stroke
        # A drawer that moves in the opening direction without being held is
        # charged; one that springs back is not. The root keeps it smooth at rest.
        moved = (drawer - view.qpos(previous)[:, self.drawer_qadr]) / self.stroke
        moved = (moved.clamp(min=0.0).square() + 1e-7).sqrt() - 1e-7**0.5
        # Charged below the hold that counts as clamped, in full with no hold at all.
        free = (1.0 - 2.0 * hold).clamp(min=0.0)
        score = (
            2.0 * reach
            + 0.5 * orient
            + cfg.align * a
            + 5.0 * approach
            + 0.125 * around
            + 0.5 * grasp
            + 2.0 * held
            + 6.0 * grip * part
            + grip
            * (
                0.5 * _gate(part, 0.025, 1.0)
                + _gate(part, 0.5, 1.0)
                + _gate(part, 0.75, 1.0)
            )
            - 2000.0 * free.square() * moved
            + seated
            - layout.action_rate * (command - prev_command).square().sum(1)
            - (self.speed_weight * v.square()).sum(1)
        )
        if cfg.effort:
            # The arm command against where the arm is, before the command is held
            # inside the joint range. A command that presses the hand on the closed
            # drawer or lies past a joint limit changes nothing when it changes a
            # little; this slope leads back to the commands that move the arm.
            gap = self.home[:7] + layout.arm_scale * command[:, :7] - q[:, :7]
            score = score - cfg.effort * gap.square().sum(1)
        if cfg.margin < 1.0:
            past = (issued.abs() - cfg.margin).clamp(min=0.0)
            score = score - cfg.range * past.square().sum(1)
        if cfg.posture:
            score = score - cfg.posture * (q[:, :7] - self.home[:7]).square().sum(1)

        with torch.no_grad():
            opening = drawer.detach()
            clamped = touching & (hold.detach() > self.CLAMPED)
            # The pull runs from the first opening to the step that crosses the line.
            pulling = (opening > self.PULLING) & (task["crossed"] < 0.5)
            pull_steps = task["pull_steps"] + pulling.float()
            clamp_steps = task["clamp_steps"] + (pulling & clamped).float()
            peak = torch.maximum(task["peak"], opening)
            crossed = torch.maximum(task["crossed"], (opening > self.line).float())
            share = clamp_steps / pull_steps.clamp(min=1.0)
            success = (peak > self.line) & (share >= self.SHARE)
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        next_task = {
            "prev_action": action,
            "peak": peak,
            "crossed": crossed,
            "pull_steps": pull_steps,
            "clamp_steps": clamp_steps,
        }
        if self.smoothing is not None:
            next_task["arm_target"] = task["arm_target"]
        info: dict[str, Any] = {
            "opening": opening,
            "hold": hold.detach(),
            "clamped_share": share,
            "success": success,
        }
        return score / 60.0, terminated, torch.zeros_like(terminated), next_task, info

    def isaaclab_reward(
        self,
        action: torch.Tensor,
        successor: FunctionalSolverState,
        task: dict[str, torch.Tensor],
        action_rate: float = 0.01,
        joint_speed: float = 0.0001,
        arm_range: tuple[float, float] | None = None,
        arm_speed: tuple[float, float] | None = None,
    ) -> torch.Tensor:
        """Score one transition with the reward of the Isaac Lab 3.0.0 drawer task.

        The terms, weights, thresholds and hard conditions are those of Isaac
        Lab. The default weights of the action change and of the joint speeds
        are those of its OpenArm task.

        Args:
            action: Policy action of the control step.
            successor: Functional state after the control step.
            task: Task memory holding the previous action.
            action_rate: Weight of the squared action change.
            joint_speed: Weight of the squared joint speeds.
            arm_range: Share of each arm joint range that is free of charge and
                the weight of the distance past it, or ``None`` for no charge.
            arm_speed: Arm joint speed that is free of charge [rad/s] and the
                weight of the speed above it, or ``None`` for no charge.

        Returns:
            Reward of shape ``(num_envs,)``.
        """
        layout, view = self.layout, self.view
        qpos, qvel = view.qpos(successor), view.qvel(successor)
        q, v = qpos[:, self.qadr], qvel[:, self.dadr]
        drawer = qpos[:, self.drawer_qadr]
        pos, rot = self._poses(successor)
        hand_r, drawer_r = rot[:, 0], rot[:, 3]

        distance2 = self._offset(pos, rot).square().sum(1)
        distance = distance2.sqrt()
        reach = (1.0 + (distance <= 0.2).float()) / (1.0 + distance2).square()
        # Isaac Lab compares hand z with the -x axis of its handle frame and hand x
        # with the -y axis. In the drawer frame these are the y axis and the
        # downward axis.
        z = (hand_r[:, :, 2] * drawer_r[:, :, 1]).sum(1)
        x = -(hand_r[:, :, 0] * drawer_r[:, :, 2]).sum(1)
        orient = 0.5 * (z * z.abs() + x * x.abs())
        handle = pos[:, 3, 2] + layout.handle_origin[1]
        left = pos[:, 1, 2] + layout.finger_height * rot[:, 1, 2, 2]
        right = pos[:, 2, 2] + layout.finger_height * rot[:, 2, 2, 2]
        if layout.finger_y:
            left = left - layout.finger_y * rot[:, 1, 2, 1]
            right = right + layout.finger_y * rot[:, 2, 2, 1]
        around = ((right < handle) & (left > handle)).float()
        approach = around * (0.08 - (left - handle).abs() - (right - handle).abs())
        grasp = (distance <= 0.03).float() * (2.0 * layout.opening - q[:, 7] - q[:, 8])
        stages = 0.5 * (drawer > 0.01).float() + around * (
            (drawer > 0.2).float() + (drawer > 0.3).float()
        )
        score = (
            2.0 * reach
            + 0.5 * orient
            + 5.0 * approach
            + 0.125 * around
            + 0.5 * grasp
            + 7.5 * (1.0 + around) * drawer
            + stages
            - action_rate * (action - task["prev_action"]).square().sum(1)
            - joint_speed * v.square().sum(1)
        )
        if arm_range is not None:
            share, weight = arm_range
            middle = 0.5 * (self.lower + self.upper)
            free = 0.5 * share * (self.upper - self.lower)
            past = ((q[:, :7] - middle).abs() - free).clamp(min=0.0)
            score = score - weight * past.sum(1)
        if arm_speed is not None:
            limit, weight = arm_speed
            # Isaac Lab counts at most 1 rad/s above the limit per joint.
            over = (v[:, :7].abs() - limit).clamp(0.0, 1.0)
            score = score - weight * over.sum(1)
        return score / 60.0
