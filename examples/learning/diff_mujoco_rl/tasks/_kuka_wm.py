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
"""State interface to the unchanged SuperMimic trainer for Kuka lift and reorient."""

from __future__ import annotations
import torch
from torch import Tensor
from ._lab_dex import xyzw, rotate, mul, conj
from ._lab_kuka import Kuka
from ._kuka_reward import measure, returns, outcome
from ..supermimic.arx5_base import quat_to_rotvec_wxyz, rotvec_to_quat_wxyz

__all__ = ["KukaWM"]

# State includes the instantaneous physical and sensor variables, four *prior*
# frames, surface samples and physics parameters. The current observation and
# reward are always recomputed. No done bit, reward or value in the state.
# 0:59 x, 59:71 forces, 71:106 site poses, 106:113 goal, 113 timer,
# 114 curriculum, 115:138 previous controls, 138:415 noise, 415:417 records,
# 417 step, 418:1694 old history, 1694:1886 local cloud, 1886: parameters.
SPLIT = (4, 7, 23, 23, 23, 35, 12, 192)


class KukaWM(Kuka):
    diagnostic = False

    @property
    def wm_state_dim(self) -> int:
        return 1886 + 1 + 1 + 16 + 46 + self.mj_model.ngeom

    @property
    def wm_delta_dim(self) -> int:
        return 416

    def _dynamic(self, x: Tensor) -> Tensor:
        b = self.num_envs
        pose = torch.cat([self.xpos[:, self.sites], xyzw(self.quat[:, self.sites])], -1)
        return torch.cat(
            (
                x,
                self.force.flatten(1),
                pose.flatten(1),
                self.goal,
                self.countdown[:, None],
                self.difficulty.expand(b, 1),
                self._prev_action,
            ),
            1,
        )

    def _fixed(self) -> Tensor:
        p = self._fields
        return torch.cat(
            [
                self.points.flatten(1),
                self.gravity[:, 2:3],
                p["body_mass"][:, self.obj : self.obj + 1],
                p["dof_armature"][:, 7:23],
                p["actuator_gainprm"][:, :, 0],
                p["actuator_biasprm"][:, :, 2],
                p["geom_friction"][:, :, 0],
            ],
            1,
        )

    @staticmethod
    def _noiseless(dyn: Tensor, pts: Tensor) -> Tensor:
        q = dyn[:, 26:30]
        cloud = rotate(q[:, None], pts.reshape(-1, 64, 3)) + dyn[:, None, 23:26]
        return torch.cat(
            (xyzw(q), dyn[:, :23], dyn[:, 30:53], dyn[:, 71:106], cloud.flatten(1)), 1
        )

    def _pack(self, x: Tensor, prior: Tensor, frame: Tensor) -> Tensor:
        dyn = self._dynamic(x)
        clean = self._noiseless(dyn, self.points)
        noisy = torch.cat((frame[:, :4], frame[:, 34:115], frame[:, 127:]), 1)
        # Actual stochastic increments (also after observation clipping).
        noise = noisy - clean
        best = torch.where(torch.isinf(self.best), -1.0, self.best)
        return torch.cat(
            (
                dyn,
                noise,
                best,
                self._step_count[:, None].float(),
                prior.flatten(1),
                self._fixed(),
            ),
            1,
        )

    def extract_wm_state(self, phys_state: Tensor) -> Tensor:
        return self._pack(phys_state, self.history[:, :4], self.history[:, -1])

    def observe(self, reset, terminal=False):
        obs = super().observe(reset, terminal)
        if terminal and self.diagnostic:
            chunks = obs.split([5 * k for k in SPLIT], dim=1)
            frame = torch.cat([a[:, -k:] for a, k in zip(chunks, SPLIT)], 1)
            self.terminal_state = self._pack(
                self._phys_state, self.history[:, 1:], frame
            )
        return obs

    def wm_targets(self, s: Tensor, s1: Tensor) -> Tensor:
        rel = mul(s1[:, 26:30], conj(s[:, 26:30]))
        rot = quat_to_rotvec_wxyz(rel)
        # Keep the sign of the quaternion used in the observation.
        axis = torch.nn.functional.normalize(rot, dim=1)
        rot = torch.where(rel[:, :1] < 0, rot - 2 * torch.pi * axis, rot)
        d = s1[:, :417] - s[:, :417]
        return torch.cat([d[:, :26], rot, d[:, 30:417]], 1)

    def _frame(self, s: Tensor, a: Tensor) -> Tensor:
        clean = self._noiseless(s, s[:, 1694:1886])
        rot, q, v, pose, cloud = (clean + s[:, 138:415]).split((4, 23, 23, 35, 192), 1)
        return torch.cat(
            [
                rot,
                s[:, 106:109],
                xyzw(s[:, 109:113]),
                a,
                q,
                v,
                pose.clamp(-2, 2),
                s[:, 59:71].clamp(-20, 20),
                cloud.clamp(-2, 2),
            ],
            1,
        )

    def wm_integrate(self, s: Tensor, delta: Tensor) -> Tensor:
        q = mul(rotvec_to_quat_wxyz(delta[:, 26:29]), s[:, 26:30])
        q = torch.nn.functional.normalize(q, dim=1)
        prev = self._frame(s, s[:, 115:138])
        return torch.cat(
            (
                s[:, :26] + delta[:, :26],
                q,
                s[:, 30:417] + delta[:, 29:416],
                s[:, 417:418] + 1,
                s[:, 737:1694],
                prev,
                s[:, 1694:],
            ),
            1,
        )

    def _obs(self, s: Tensor, a: Tensor) -> Tensor:
        f = self._frame(s, a)
        h = torch.cat([s[:, 418:1694], f], 1).reshape(-1, 5, 319)
        return torch.cat([c.flatten(1) for c in h.split(SPLIT, 2)], 1)

    def _transition(self, s: Tensor, a: Tensor, s1: Tensor) -> tuple:
        m = measure(
            s1[:, :59],
            s1[:, 71:106].reshape(-1, 5, 7)[:, :, :3],
            s1[:, 59:71].reshape(-1, 4, 3),
            s[:, 106:113],
            self.limits,
        )
        best = torch.where(s[:, 415:417] < 0, torch.inf, s[:, 415:417])
        r, _, _ = returns(self.reorient, a, m, best, self.threshold)
        t, tr, _ = outcome(
            s1[:, :59], self.limits, s[:, 114], s1[:, 417], self.max_episode_steps
        )
        return self._obs(s1, a), r, t, tr

    def wm_obs_and_reward(
        self,
        s: Tensor,
        a: Tensor,
        prev_a: Tensor,
        s1: Tensor,
        reset_state: Tensor | None = None,
    ) -> tuple:
        obs, r, t, tr = self._transition(s, a, s1)
        done = t | tr
        if reset_state is not None:
            obs = torch.where(
                done[:, None], self._obs(reset_state, torch.zeros_like(a)), obs
            )
        return obs, r, done
