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
"""World-model interfaces for the Isaac Lab tasks, sharing their real step equations."""

from __future__ import annotations

import copy

import torch
from torch import Tensor
from torch.nn.functional import normalize

from .supermimic.arx5_base import (
    quat_conj_wxyz,
    quat_mul_wxyz,
    quat_to_rotvec_wxyz,
    rotvec_to_quat_wxyz,
)
from .tasks._lab_walk import _Walk
from .tasks.lab_arl import _ARL
from .tasks.lab_arl_nav import _ARLNav
from .tasks.lab_cartpole import _LabCartpole
from .tasks.lab_cartpole_camera import _LabCartpoleCamera
from .tasks.lab_franka import _Drawer
from .tasks.lab_openarm import _OpenArm
from .tasks.lab_pendulum import _LabPendulum


class _LabWM:
    """Predict dynamic coordinates only. Carry the clock and per-episode parameters."""

    @property
    def wm_state_dim(self) -> int:
        return self.extract_wm_state(self._phys_state).shape[1]

    @property
    def wm_delta_dim(self) -> int:
        return self._dynamic_dim - int(self._free)

    @property
    def _free(self) -> bool:
        return self.nq == self.nv + 1

    @property
    def _dynamic_dim(self) -> int:
        extra = 0
        if isinstance(self, _Walk):
            extra = self._wrench.shape[1]
        elif isinstance(self, _ARL):
            extra = 4
        elif isinstance(self, _Drawer) and not isinstance(self, _OpenArm):
            extra = 7
        return self.nq + self.nv + extra

    def _pack(self, x: Tensor, count: Tensor) -> Tensor:
        parts = [x]
        if isinstance(self, _Walk):
            parts.append(self._wrench)
        elif isinstance(self, _ARL):
            # Use 1e-5 units for the small motor coefficients.
            parts.extend((self._thrust, self._tau, self._coef * 1e5, self.target))
        elif isinstance(self, _Drawer):
            if not isinstance(self, _OpenArm):
                parts.append(self._target)
            parts.append(self.friction)
        parts.append(count[:, None].float())
        return torch.cat(parts, dim=1)

    def extract_wm_state(self, phys_state: Tensor) -> Tensor:
        """Snapshot all dynamic and fixed inputs for the current batch."""
        return self._pack(phys_state, self._step_count)

    def wm_targets(self, s: Tensor, s1: Tensor) -> Tensor:
        """Return position, velocity and auxiliary differences with a tangent rotation."""
        n = self._dynamic_dim
        d = s1[:, :n] - s[:, :n]
        if not self._free:
            return d
        rel = quat_mul_wxyz(s1[:, 3:7], quat_conj_wxyz(s[:, 3:7]))
        rot = quat_to_rotvec_wxyz(rel)
        if isinstance(self, _ARL):
            # Fast spins can exceed pi in a 100 ms interval. ARL observes the
            # signed quaternion, so select its lift instead of flipping q1.
            axis = normalize(rot, dim=1)
            rot = torch.where(rel[:, :1] < 0, rot - 2 * torch.pi * axis, rot)
        return torch.cat((d[:, :3], rot, d[:, 7:]), 1)

    def wm_integrate(self, s: Tensor, delta: Tensor) -> Tensor:
        """Integrate one non-reset transition, including the deterministic clock."""
        n = self._dynamic_dim
        if self._free:
            q = quat_mul_wxyz(rotvec_to_quat_wxyz(delta[:, 3:6]), s[:, 3:7])
            parts = [
                s[:, :3] + delta[:, :3],
                normalize(q, dim=1),
                s[:, 7:n] + delta[:, 6:],
            ]
        else:
            parts = [s[:, :n] + delta]
        return torch.cat((*parts, s[:, n:-1], s[:, -1:] + 1), 1)

    def _view(self, s1: Tensor, a: Tensor):
        # Do not assign replay data to live simulation buffers. The pendulum
        # also writes a streak counter used only for the discarded info field.
        view = copy.copy(self)
        n = self.nq + self.nv
        view._issued = a
        if isinstance(view, _Walk):
            view._wrench = s1[:, n : self._dynamic_dim]
        elif isinstance(view, _ARL):
            view.target = s1[:, -4:-1].contiguous()
        elif isinstance(view, _LabPendulum):
            view._upright = torch.zeros_like(s1[:, -1], dtype=torch.long)
        # Match the physical step's strides. In these two tasks _advance
        # returns the transposed solver output directly. Reduction order
        # in the reward depends on this layout in single precision.
        x = s1[:, :n]
        if isinstance(self, _ARL) or (isinstance(self, _Walk) and self.ant):
            x = x.T.contiguous().T
        else:
            x = x.contiguous()
        p, r = view.fk.forward(x[:, : self.nq])
        # These task functions never read the contact array. Foot forces are
        # transition outputs, not reconstructible from endpoint q and v.
        obs = view._compute_obs(x, p, r, None)
        return view, x, p, r, obs

    def _transition(self, s: Tensor, a: Tensor, prev_a: Tensor, s1: Tensor):
        view, x, p, r, obs = self._view(s1, a)
        reward, term, trunc, _ = view._compute_reward_and_done(
            s[:, : self.nq + self.nv].contiguous(),
            x,
            p,
            r,
            a,
            prev_a,
            None,
            s1[:, -1].long(),
        )
        return obs, reward, term, trunc

    def wm_obs_and_reward(
        self,
        s: Tensor,
        a: Tensor,
        prev_a: Tensor,
        s1: Tensor,
        *,
        reset_state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute the pre-reset transition, optionally applying a real reset draw.

        In imagination a terminal row is masked by the trainer. For step parity
        tests a supplied post-reset state reproduces the vector API observation.
        """
        obs, reward, term, trunc = self._transition(s, a, prev_a, s1)
        done = term | trunc
        if reset_state is not None:
            first = self._view(reset_state, torch.zeros_like(a))[-1]
            obs = torch.where(done[:, None], first, obs)
        return obs, reward, done


class _CartWM(_LabWM, _LabCartpole):
    pass


class _CartCameraWM(_LabWM, _LabCartpoleCamera):
    pass


class _PendulumWM(_LabWM, _LabPendulum):
    pass


class _WalkWM(_LabWM, _Walk):
    pass


class _DroneWM(_LabWM, _ARL):
    pass


class _NavWM(_LabWM, _ARLNav):
    """Carry the controller gains, obstacle layout and goal with every state."""

    def _pack(self, x: Tensor, count: Tensor) -> Tensor:
        layout = (
            self._kv,
            self._kr,
            self._kw,
            self.level[:, None].float(),
            self._box_pos.flatten(1),
            self._box_rot.flatten(1),
            self._box_on.float(),
        )
        motor = (self._thrust, self._tau, self._coef * 1e5)
        return torch.cat((x, *motor, *layout, self.target, count[:, None].float()), 1)

    def _view(self, s1: Tensor, a: Tensor):
        view = copy.copy(self)
        n = self.nq + self.nv
        boxes = self._box_pos.shape[1]
        layout = s1[:, n + 12 : -4]
        view._issued = a
        view.target = s1[:, -4:-1].contiguous()
        view._kv, view._kr, view._kw = layout[:, :3], layout[:, 3:6], layout[:, 6:9]
        view.level = layout[:, 9].long()
        view._box_pos = layout[:, 10 : 10 + 3 * boxes].reshape(-1, boxes, 3)
        view._box_rot = layout[:, 10 + 3 * boxes : 10 + 12 * boxes].reshape(
            -1, boxes, 3, 3
        )
        view._box_on = layout[:, 10 + 12 * boxes :] > 0.5
        x = s1[:, :n].T.contiguous().T
        p, r = view.fk.forward(x[:, : self.nq])
        return view, x, p, r, view._compute_obs(x, p, r, None)


class _FrankaWM(_LabWM, _Drawer):
    pass


class _OpenArmWM(_LabWM, _OpenArm):
    pass


def make_wm_env(
    task: str, num_envs: int, seed: int, precision: str = "fp32_refined"
) -> _LabWM:
    """Create the unmodified task with its world-model interface."""
    args = (num_envs, precision, seed)
    if task in ("cartpole", "cartpole_showcase"):
        return _CartWM(*args, showcase=task == "cartpole_showcase")
    if task in ("ant", "humanoid"):
        return _WalkWM(*args, task)
    return {
        "cartpole_camera": _CartCameraWM,
        "arl_nav": _NavWM,
        "arl": _DroneWM,
        "pendulum": _PendulumWM,
        "franka": _FrankaWM,
        "openarm": _OpenArmWM,
    }[task](*args)
