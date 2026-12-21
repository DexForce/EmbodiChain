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
"""Franka drawer opening with joint-position targets relative to the home pose."""

# Controller and rewards adapted from Isaac Lab v3. See models/IsaacLab_v3_LICENSE.
from __future__ import annotations

import os

import gymnasium as gym
import mujoco
import numpy as np
import torch
from torch import Tensor
import warp as wp

from ._lab_model import _model
from ._lab_reward import ORIGINAL, gate
from ._models import _ASSETS, _IntervalEnv, _rot

__all__ = ["make_env", "TASK_SPEC"]

# "hold" pays for an open drawer only while the two finger pads clamp the handle bar.
# "clamp" is the same reward with a hold that reaches one for a sound clamp: each condition
# has a tolerance band, and the squeeze is read from the commanded opening against the bar
# thickness, which a command that alternates around an open gripper cannot fake.
# "v1" is the earlier port, which pays for the opening however the drawer is moved.
REWARD = os.environ.get("LAB_DRAWER_REWARD", "hold")
# Isaac Lab 3.0.0 charges the Franka arm joints that leave the middle 90% of their range
# (joint_pos_limits, weight -10, soft_joint_pos_limit_factor 0.9).
LIMITS = os.environ.get("LAB_DRAWER_LIMITS", "0") == "1"
# Weight of the cost on the gap between the arm command and the arm position.
EFFORT = float(os.environ.get("LAB_DRAWER_EFFORT", "0"))
# Pay the closing terms only with the bar between the fingers, and in full once it is.
BETWEEN = int(os.environ.get("LAB_DRAWER_BETWEEN", "0"))
# With 2, the approach term also keeps the wide gate, so it still pays from a distance.
# Share of the action range that spans the whole command range. Below 1, an action of this
# size already asks for the end of the command range, and the rest of the range is charged.
MARGIN = float(os.environ.get("LAB_DRAWER_MARGIN", "1"))
# Weight of the charge on the part of an action beyond that share.
RANGE = float(os.environ.get("LAB_DRAWER_RANGE", "1"))
# Weight of the cost on the squared distance of the arm joints from the home posture.
POSTURE = float(os.environ.get("LAB_DRAWER_POSTURE", "0"))
# How far out of the handle the reach term wants the hand per unit of height error.
FUNNEL = float(os.environ.get("LAB_DRAWER_FUNNEL", "0"))
# With 1, the seat term pays a finger face only while both faces are on their own sides of the bar.
SEAT_BOTH = int(os.environ.get("LAB_DRAWER_SEAT_BOTH", "0"))
# The gripper takes only its two end commands, open or closed, as in the original task.
BINARY = os.environ.get("LAB_DRAWER_BINARY", "0") == "1"


def _command(action: Tensor) -> Tensor:
    """Map the policy action to the command the task uses."""
    if MARGIN < 1.0:
        action = (action / MARGIN).clamp(-1.0, 1.0)
    if BINARY:
        ends = torch.where(action[:, 7:8] < 0, -1.0, 1.0)
        action = torch.cat([action[:, :7], ends, action[:, 8:]], dim=1)
    return action


class _Drawer(_IntervalEnv):
    obs_dim = 31
    action_dim = 8
    _file = "lab_franka.xml"
    _names = ("panda_hand", "panda_leftfinger", "panda_rightfinger", "drawer_top")
    _prefix = "panda_"
    _handle = "top_handle_"
    _home_values = [0.0, -1.1, 0.0, -2.810, 0.0, 3.037, 0.741, 0.04, 0.04]
    # Upstream steps PhysX once per 1/60 s action for 8 s. This solver's contacts soften
    # with the step, so the physics takes ten 1/600 s steps per action.
    _interval = (1 / 600, 10, 480)
    _rows = 1024
    _soft = 0.5
    _opening = 0.04
    _speed_limits = [2.175] * 4 + [2.61] * 3 + [0.2] * 2 + [100.0] * 4
    _tcp = 0.1034
    _origin = (0.305, 0.01)
    _finger_height = 0.046
    _finger_y = 0.0
    _aperture = 0.08
    # Weight of the term that brings the pad faces to the depth of the handle bar (see _hold).
    _seat = 1.0
    # Radians of joint target per unit of arm action (upstream: scale 1, unbounded action).
    _arm_scale = 1.0

    def __init__(self, n: int, precision: str, seed: int) -> None:
        xml = (_ASSETS / self._file).read_text()
        m = _model(xml)
        self._bind(
            xml,
            n,
            precision,
            seed,
            dt=self._interval[0],
            repeat=self._interval[1],
            limit=self._interval[2],
            ncon=100,
            # Allow for simultaneous arm, finger and cabinet contacts.
            nj=self._rows,
            model=m,
            iterations=100,
            kinematics=True,
        )
        self.single_action_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(8,), dtype=np.float32
        )
        self._home = self._initial.new_tensor(self._home_values)
        self._limits = self._home.new_tensor(self._speed_limits)
        self._initial[:, :9] = self._home
        lo, hi = self._initial.new_tensor(m.jnt_range[:9]).unbind(1)
        self._mid = 0.5 * (lo + hi)
        self._span = self._soft * (hi - lo)
        self._lower, self._upper = lo[:7], hi[:7]
        self._hand, self._left, self._right, self._drawer = (
            m.body(name).id for name in self._names
        )
        assert (
            self.nq == self.nv == self.nu == 13
            and m.joint(self._names[-1] + "_joint").id == 9
        )
        self._passive = self._initial.new_zeros((n, 4))
        # Handle bar and finger pads, each as a box in its body frame.
        new = self._initial.new_tensor
        bar = m.geom(self._handle + "0")
        pads = [m.geom(side + "_finger_pad") for side in ("left", "right")]
        frame = lambda g: (new(g.pos), _rot(new(g.quat)[None])[0], new(g.size))
        self._bar = frame(bar)
        self._pads = [frame(g) for g in pads]
        # Direction from the right finger to the left one, in the hand frame.
        data = mujoco.MjData(m)
        data.qpos[:9] = self._home_values
        mujoco.mj_kinematics(m, data)
        apart = data.xmat[self._hand].reshape(3, 3).T @ (
            data.xpos[self._left] - data.xpos[self._right]
        )
        self._finger_axis = new(apart / np.linalg.norm(apart))
        # Centre of each pad's gripping face (the face turned to the other pad), in its body frame.
        faces = []
        for body, pad, other in zip((self._left, self._right), pads, pads[::-1]):
            axes = data.geom_xmat[pad.id].reshape(3, 3)
            across = axes.T @ (data.geom_xpos[other.id] - data.geom_xpos[pad.id])
            k = int(np.abs(across).argmax())
            normal = axes[:, k] * np.sign(across[k])
            point = data.geom_xpos[pad.id] + normal * pad.size[k]
            local = data.xmat[body].reshape(3, 3).T
            # Face centre, face normal, and the two half edges of the face.
            edges = [local @ (axes[:, i] * pad.size[i]) for i in range(3) if i != k]
            faces.append(
                tuple(
                    new(v)
                    for v in (local @ (point - data.xpos[body]), local @ normal, *edges)
                )
            )
        self._faces = faces
        # Opening counted as open: three quarters of the drawer's travel (0.3 of 0.4 m upstream).
        self._stroke = float(m.jnt_range[m.body_jntadr[self._drawer], 1])
        self._line = 0.75 * self._stroke if REWARD != "v1" else 0.3
        # Newton samples one continuous sliding coefficient per shape at startup.
        ranges = []
        for i in range(m.ngeom):
            name = m.geom(i).name
            if m.body(m.geom_bodyid[i]).name.startswith(self._prefix):
                ranges.append((0.8, 0.45))
            elif name.startswith(self._handle):
                ranges.append((1.0, 0.25))
            else:
                ranges.append((1.0, 0.0))
        self._mu_min, self._mu_span = self._initial.new_tensor(ranges).unbind(-1)
        self._mu_base = self._initial.new_tensor(m.geom_friction[:, 0])
        # Keep startup materials in the model, one row per world.
        mw = self.solver.mujoco_solver.mjw_model
        self._materials = (
            wp.to_torch(mw.geom_friction)
            .expand(n, -1, -1)
            .clone(memory_format=torch.contiguous_format)
        )
        mw.geom_friction = wp.from_torch(self._materials, dtype=wp.vec3)
        self.adjoint = type(self.adjoint)(self.solver, self.dt, config=self.adjoint_cfg)
        self.reset(seed=seed)

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> Tensor:
        delta = torch.empty((count, 9), device=self.device).uniform_(
            -0.1, 0.1, generator=self._draw_generator(generator)
        )
        q = (self._home + delta).clamp(self._mid - self._span, self._mid + self._span)
        self._reset_target = q[:, :7]
        return torch.cat((q, self._initial[:, 9:]), 1)

    def _startup_materials(self) -> Tensor:
        sample = torch.rand(
            (self.num_envs, self.mj_model.ngeom),
            generator=self._rng,
            device=self.device,
        )
        return self._mu_base * (self._mu_min + sample * self._mu_span)

    def _reset_task_buffers(self, reset_mask: Tensor | None) -> None:
        if reset_mask is None:
            self.friction = self._startup_materials()
            self._materials[:, :, 0].copy_(self.friction)
            self._target = self._reset_target
            self._issued = torch.zeros_like(self._prev_action)
        else:
            self._target = torch.where(
                reset_mask[:, None], self._reset_target, self._target
            )
            self._issued = torch.where(reset_mask[:, None], 0.0, self._issued)

    def _extra_checkpoint_tensors(self) -> tuple[Tensor, ...]:
        return (self._target,)

    def _restore_extra_checkpoint_tensors(self, extra: tuple[Tensor, ...]) -> None:
        (self._target,) = extra
        self._issued = self._prev_action

    def detach_state(self) -> Tensor:
        """End the differentiable controller history at the segment boundary."""
        self._target = self._target.detach()
        self._issued = self._prev_action.detach()
        return super().detach_state()

    def _advance(self, x: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        self._issued = action
        action = _command(action)
        # Upstream: joint position target = default pose + action, scale 1. PhysX stops a
        # joint at its limit; here a drive that is commanded past the limit pushes the joint
        # a few tenths of a radian through it, so the target stays inside the joint range.
        command = (self._home[:7] + self._arm_scale * action[:, :7]).clamp(
            self._lower, self._upper
        )
        fingers = self._fingers(action[:, 7:8], self._opening)
        ctrl = torch.cat((command, fingers, fingers, self._passive), 1)
        for _ in range(self.control_substeps):
            start = x[:, :13]
            x, contacts = self.adjoint.step(x, ctrl, None)
            # Apply the joint speed limits. The two finger joints have a drive each, as
            # upstream: each closes until it meets the handle, so the grip centres itself
            # and both forces react on the hand.
            v = x[:, 13:].clamp(-self._limits, self._limits)
            x = torch.cat((start + self.dt * v, v), 1)
        return x, contacts

    @staticmethod
    def _fingers(command: Tensor, opening: float) -> Tensor:
        """Map the gripper command to a finger target.

        Upstream switches between closed and open at zero. The shared reward setting
        interpolates between the same two targets instead.
        """
        if ORIGINAL:
            return torch.where(command < 0, 0.0, opening)
        return 0.5 * opening * (1.0 + command.clamp(-1.0, 1.0))

    def _offset(self, p: Tensor, r: Tensor) -> Tensor:
        hand = p[:, self._hand] + self._tcp * r[:, self._hand, :, 2]
        drawer = (
            p[:, self._drawer]
            + self._origin[0] * r[:, self._drawer, :, 0]
            + self._origin[1] * r[:, self._drawer, :, 2]
        )
        return drawer - hand

    def _observed_action(self) -> Tensor:
        return self._issued

    def _compute_obs(
        self, phys_state: Tensor, xpos: Tensor, xmat: Tensor, con_out: Tensor
    ) -> Tensor:
        x = phys_state
        return torch.cat(
            (
                x[:, :9] - self._home,
                x[:, 13:22],
                x[:, 9:10],
                x[:, 22:23],
                self._offset(xpos, xmat),
                self._observed_action(),
            ),
            1,
        )

    def _hold(self, xpos: Tensor, xmat: Tensor, x: Tensor, action: Tensor) -> Tensor:
        """How well the two pads clamp the handle bar, in [0, 1].

        The gripping face of the left pad has to lie on the top face of the bar and that of
        the right pad on its bottom face, with the gripper commanded tighter than it is.
        """
        pos, rot, half = self._bar
        axes = xmat[:, self._drawer] @ rot
        center = xpos[:, self._drawer] + xmat[:, self._drawer] @ pos
        hold = 1.0
        clearance = 0.0
        self._seated = 0.0
        sides, close = 1.0, 0.0
        to_bar = axes.transpose(1, 2)
        for body, (face, normal, first, second), side in zip(
            (self._left, self._right), self._faces, (1.0, -1.0)
        ):
            point = xpos[:, body] + xmat[:, body] @ face
            # Half extents of the face along the bar's depth and length, and how flat it lies.
            spread = sum(
                (to_bar @ (xmat[:, body] @ edge).unsqueeze(-1)).squeeze(-1).abs()
                for edge in (first, second)
            )
            flat = (
                (to_bar @ (xmat[:, body] @ normal).unsqueeze(-1))
                .squeeze(-1)[:, 2]
                .square()
            )
            # Face centre in the bar frame: depth, length, height.
            offset = (axes.transpose(1, 2) @ (point - center).unsqueeze(-1)).squeeze(-1)
            height = side * offset[:, 2]
            gap = height - half[2]
            if self._seat:
                # How close the face centre is to the bar in depth and, past its ends, in
                # length, for a face on its own side of the bar that has not closed below
                # the level of the bar surface. The hold only starts to pay where the face
                # overlaps the bar and the reach term is flat within 3 cm of the handle;
                # this slope reaches a few centimetres out. A gripper shut tighter than
                # the bar in front of it cannot slide over the bar, and loses the term
                # until it opens again.
                past = (offset[:, 1].abs() - half[1]).clamp(min=0.0)
                own = gate(height, 0.0, 0.5 * half[2])
                near = gate(gap, -0.002, 0.0) / (
                    1.0 + (offset[:, 0].square() + past.square()) / 0.02**2
                )
                self._seated = self._seated + 0.5 * own * near
                # Paying each face on its own drew the lower finger to the bar while the
                # upper one was still below it, and that pay was lost again on the way
                # out, so the hand stayed with a finger under the bar. With SEAT_BOTH
                # the faces are paid only once the bar is between them.
                sides, close = sides * own, close + 0.5 * near
                if SEAT_BOTH and side < 0:
                    self._seated = sides * close
            # On its side of the bar, overlapping it, lying flat on it and touching it: a pad
            # that is tilted, or hangs a few millimetres off the bar while the other one drags
            # it, is not a hold.
            if REWARD == "clamp":
                # The gates are logistic, so each one gets a band in which it is above
                # 0.995: the face centre no further from the bar centre than half of
                # their joint half extents (the gate is at 0.02 where they stop
                # overlapping), within 13 degrees of flat (0.005 at 30 degrees) and
                # within a millimetre of the bar (0.5 at 3 mm).
                reach = (half[:2] + spread[:, :2]).square()
                hold = (
                    hold
                    * gate(height, 0.0, 0.5 * half[2])
                    * gate(
                        offset[:, 0].square(), 0.678 * reach[:, 0], 0.356 * reach[:, 0]
                    )
                    * gate(
                        offset[:, 1].square(), 0.678 * reach[:, 1], 0.356 * reach[:, 1]
                    )
                    * gate(flat, 0.85, 0.925)
                    # Near the surface earns part of the credit, touching it the rest:
                    # the fingers move as one, so a hand that sits a millimetre off
                    # the middle of the bar presses one pad in and leaves the other
                    # just clear of it.
                    * (
                        0.3
                        + 0.35 * gate(gap, 0.003, 0.0015)
                        + 0.35 * gate(gap, 0.0005, -0.0005)
                    )
                )
                clearance = clearance + (gap - 0.001).clamp(min=0.0)
            else:
                hold = (
                    hold
                    * gate(height, 0.0, half[2])
                    * gate(
                        offset[:, 0].square(), (half[0] + spread[:, 0]).square(), 0.0
                    )
                    * gate(
                        offset[:, 1].square(), (half[1] + spread[:, 1]).square(), 0.0
                    )
                    * gate(flat, 0.75, 1.0)
                    * (0.3 + 0.7 * gate(gap, 0.002, 0.0))
                )
                clearance = clearance + gap.clamp(min=0.0)
            if getattr(self, "record_terms", False):
                self.parts = getattr(self, "parts", {})
                self.parts["left" if side > 0 else "right"] = (
                    1000.0 * torch.stack((offset[:, 0], offset[:, 1], gap), 1).detach()
                )
        travel = self._aperture - 2.0 * half[2]
        closed = 1.0 - (clearance / travel).clamp(0.0, 1.0)
        # Pressing: the commanded finger opening is below the measured one.
        target = 0.5 * self._aperture * (1.0 + action[:, 7].clamp(-1.0, 1.0))
        if REWARD == "clamp":
            # Closing: the commanded opening against the thickness of the bar. One half at
            # 2 cm wider than the bar, 0.98 at the bar thickness, above 0.995 from 8 mm
            # below it. The slope spans the open range, so commanding the gripper shut
            # around the bar pays before the pads arrive; the pads only reach the bar
            # faces once the command is at the bar thickness or tighter.
            press = gate(2.0 * half[2] - target, -0.02, 0.0)
        else:
            press = gate(x[:, 7] + x[:, 8] - target, 0.0, 0.01)
        if getattr(self, "record_terms", False):
            self.parts["press_mm"] = 1000.0 * (x[:, 7] + x[:, 8] - target).detach()
        return hold * closed * press

    def _cost(self, x: Tensor, action: Tensor, prev_action: Tensor) -> Tensor:
        # Upstream weights: action rate 0.01, joint velocity 0.0001.
        return 0.01 * (action - prev_action).square().sum(1) + 0.0001 * x[
            :, 13:22
        ].square().sum(1)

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
        issued = action
        action, prev_action = _command(action), _command(prev_action)
        x = next_state
        drawer = x[:, 9]
        offset = self._offset(xpos, xmat)
        distance2 = offset.square().sum(1)
        distance = (distance2 + 1e-12).sqrt()
        reach2, reach_distance = distance2, distance
        if FUNNEL:
            # The plain distance pays a hand that goes in below the bar as much as one that
            # lines up in front of it first. The first one ends with a finger under the
            # bar, which then blocks the way up, and a gradient step cannot back out of
            # that. Here the point to reach lies in front of the handle by this many
            # metres per metre of height error, so the hand lines up before it goes in.
            outward = xmat[:, self._drawer, :, 0]
            depth = (offset * outward).sum(1)
            height = (offset[:, 2].square() + 1e-8).sqrt() - 1e-4
            reach2 = distance2 - depth.square() + (depth + FUNNEL * height).square()
            reach_distance = (reach2 + 1e-12).sqrt()
        reach = (1.0 + gate(reach_distance, 0.2, 0.0)) / (1.0 + reach2).square()
        if REWARD == "v1":
            # Upstream: handle frame xyzw (0.5, -0.5, -0.5, 0.5) relative to the drawer,
            # gripper z against its -x and gripper x against its -y. That is a hand lying
            # along the bar with the fingers in front of and behind it.
            z = (xmat[:, self._hand, :, 2] * xmat[:, self._drawer, :, 1]).sum(1)
            a = -(xmat[:, self._hand, :, 0] * xmat[:, self._drawer, :, 2]).sum(1)
        else:
            # The pose the finger terms and the hold ask for: approach along the drawer's
            # inward axis with the left finger above the right one.
            z = -(xmat[:, self._hand, :, 2] * xmat[:, self._drawer, :, 0]).sum(1)
            a = (
                (xmat[:, self._hand] @ self._finger_axis) * xmat[:, self._drawer, :, 2]
            ).sum(1)
        orient = 0.5 * (z * z.abs() + a * a.abs())
        handle = xpos[:, self._drawer, 2] + self._origin[1]
        left = xpos[:, self._left, 2] + self._finger_height * xmat[:, self._left, 2, 2]
        right = (
            xpos[:, self._right, 2] + self._finger_height * xmat[:, self._right, 2, 2]
        )
        if self._finger_y:
            left = left - self._finger_y * xmat[:, self._left, 2, 1]
            right = right + self._finger_y * xmat[:, self._right, 2, 1]
        half = 0.5 * self._aperture
        around = gate(handle - right, 0.0, half) * gate(left - handle, 0.0, half)
        approach = around * (0.08 - (left - handle).abs() - (right - handle).abs())
        grasp = gate(distance, 0.03, 0.0) * (self._aperture - x[:, 7] - x[:, 8])
        if BETWEEN:
            # Upstream pays the fingers for closing on the handle whenever the handle is
            # between them, however near they are, and pays a closed gripper anywhere within
            # 3 cm of the handle, which its on/off gripper and PPO get away with. The soft
            # gate above is at 0.98 only half an opening away from the handle, so it took
            # the pay back as the fingers closed; and a gripper that shut next to the bar
            # was paid, could not slide over the bar any more and stayed there. This gate
            # is at 0.98 with the fingers on the faces of the bar, and both closing terms
            # use it.
            reach_z = self._bar[2][2]
            between = gate(handle - right, 0.0, reach_z) * gate(
                left - handle, 0.0, reach_z
            )
            near = between + around - between * around if BETWEEN == 2 else between
            approach = near * (0.08 - (left - handle).abs() - (right - handle).abs())
            grasp = between * grasp
        hold = self._hold(xpos, xmat, x, action)
        terms = {
            "reach": 2.0 * reach,
            "orient": 0.5 * orient,
            "approach": 5.0 * approach,
            "around": 0.125 * around,
            "grasp": 0.5 * grasp,
        }
        if REWARD == "v1":
            terms["open"] = 7.5 * (1.0 + around) * drawer
            terms["stages"] = 0.5 * gate(drawer, 0.01, 0.4) + around * (
                gate(drawer, 0.2, 0.4) + gate(drawer, 0.3, 0.4)
            )
        else:
            # The opening terms keep their upstream sizes for the 0.4 m drawer, measured as a
            # fraction of the travel and paid in proportion to the hold.
            part = drawer / self._stroke
            terms["hold"] = 2.0 * hold
            terms["open"] = 6.0 * hold * part
            terms["stages"] = hold * (
                0.5 * gate(part, 0.025, 1.0)
                + gate(part, 0.5, 1.0)
                + gate(part, 0.75, 1.0)
            )
            # A drawer that moves without being held: moving it the whole travel costs about
            # half of what the opening terms pay over an episode. The root keeps it smooth at rest.
            moved = (next_state[:, 9] - prev_state[:, 9]) / self._stroke
            if REWARD == "clamp":
                # Only the opening direction: a drawer that springs back is not charged.
                moved = moved.clamp(min=0.0)
            moved = (moved.square() + 1e-7).sqrt() - 1e-7**0.5
            if REWARD == "clamp":
                # Charged below the hold that counts as clamped in the evaluation (0.5), in
                # full with no hold at all. Charging every hold short of 1 put a clamped
                # pull in a valley: the hold of a two-finger pull is 0.45 to 0.6 while the
                # drawer moves, and the charge was larger than what the opening paid.
                free = (1.0 - 2.0 * hold).clamp(min=0.0)
            else:
                free = 1.0 - hold
            terms["slip"] = -2000.0 * free.square() * moved
            if self._seat:
                terms["seat"] = self._seat * self._seated
        terms["cost"] = -self._cost(x, action, prev_action)
        if EFFORT:
            # The arm command against where the arm is, before the command is held inside
            # the joint range. A command that presses the hand on the closed drawer, asks a
            # drive for more than its force limit or lies past a joint limit changes nothing
            # when it changes a little, so the other terms are flat in it. This slope leads
            # back to the commands that move the arm.
            gap = self._home[:7] + self._arm_scale * action[:, :7] - x[:, :7]
            terms["effort"] = -EFFORT * gap.square().sum(1)
        if MARGIN < 1.0:
            # A bounded actor reaches the end of its range only with its output squashed flat,
            # and an unbounded one can leave the range altogether; either way nothing it
            # changes there shows in the task, and it cannot come back. The whole command
            # range is reached at this share of the action range instead, and the part of an
            # action beyond it, which has no effect, is charged, so the slope leads back.
            past = (issued.abs() - MARGIN).clamp(min=0.0)
            terms["range"] = -RANGE * past.square().sum(1)
        if POSTURE:
            # Seven joints reach the handle in many postures and the other terms pay the same
            # for all of them, also for those from which the pull ends at a joint limit.
            # This prefers the postures that move the fewest joints away from home.
            terms["posture"] = -POSTURE * (x[:, :7] - self._home[:7]).square().sum(1)
        if LIMITS:
            past = (x[:, :7] - self._mid[:7]).abs() - 0.45 * (self._upper - self._lower)
            terms["limits"] = -10.0 * past.clamp(min=0.0).sum(1)
        if getattr(self, "record_terms", False):
            self.terms = {k: v.detach() for k, v in terms.items()}
        timeout = step_count >= self.max_episode_steps
        return (
            sum(terms.values()) / 60.0,
            torch.zeros_like(timeout),
            timeout,
            {
                "success": drawer > self._line,
                "metrics": {"opening": drawer.detach(), "hold": hold.detach()},
            },
        )


TASK_SPEC = {"hidden": (256, 128)}


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> _Drawer:
    """Build the Franka joint-position drawer environment.

    Args:
        num_envs: Number of parallel worlds.
        precision_mode: Suite adjoint precision preset.
        seed: Random seed for startup and reset.

    Returns:
        The vectorized drawer environment.
    """
    return _Drawer(num_envs, precision_mode, seed)
