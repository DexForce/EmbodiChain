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

import gymnasium as gym
import numpy as np
import torch
from torch import Tensor
import warp as wp

from ._lab_model import _model
from ._lab_reward import ORIGINAL, gate
from ._models import _ASSETS, _IntervalEnv

__all__ = ["make_env", "TASK_SPEC"]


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
        self._hand, self._left, self._right, self._drawer = (
            m.body(name).id for name in self._names
        )
        assert (
            self.nq == self.nv == self.nu == 13
            and m.joint(self._names[-1] + "_joint").id == 9
        )
        self._passive = self._initial.new_zeros((n, 4))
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
        # Upstream: joint position target = default pose + action, scale 1.
        command = self._home[:7] + action[:, :7]
        fingers = self._fingers(action[:, 7:8], self._opening)
        ctrl = torch.cat((command, fingers, fingers, self._passive), 1)
        for _ in range(self.control_substeps):
            start = x[:, :13]
            x, contacts = self.adjoint.step(x, ctrl, None)
            # Apply the joint speed limits and project the equal-mass mimic sliders.
            v = x[:, 13:].clamp(-self._limits, self._limits)
            q = start + self.dt * v
            qfinger = 0.5 * (q[:, 7:8] + q[:, 8:9])
            vfinger = 0.5 * (v[:, 7:8] + v[:, 8:9])
            x = torch.cat(
                (
                    q[:, :7],
                    qfinger,
                    qfinger,
                    q[:, 9:13],
                    v[:, :7],
                    vfinger,
                    vfinger,
                    v[:, 9:],
                ),
                1,
            )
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
        x = next_state
        drawer = x[:, 9]
        distance2 = self._offset(xpos, xmat).square().sum(1)
        distance = (distance2 + 1e-12).sqrt()
        reach = (1.0 + gate(distance, 0.2, 0.0)) / (1.0 + distance2).square()
        # Handle frame xyzw (0.5, -0.5, -0.5, 0.5) relative to the drawer.
        z = (xmat[:, self._hand, :, 2] * xmat[:, self._drawer, :, 1]).sum(1)
        a = -(xmat[:, self._hand, :, 0] * xmat[:, self._drawer, :, 2]).sum(1)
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
        stages = 0.5 * gate(drawer, 0.01, 0.4) + around * (
            gate(drawer, 0.2, 0.4) + gate(drawer, 0.3, 0.4)
        )
        score = (
            2.0 * reach
            + 0.5 * orient
            + 5.0 * approach
            + 0.125 * around
            + 0.5 * grasp
            + 7.5 * (1.0 + around) * drawer
            + stages
        )
        cost = self._cost(x, action, prev_action)
        timeout = step_count >= self.max_episode_steps
        return (
            (score - cost) / 60.0,
            torch.zeros_like(timeout),
            timeout,
            {"success": drawer > 0.3, "metrics": {"opening": drawer.detach()}},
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
