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
"""Direct Shadow Hand reorientation using local Gym hand geometry.

Joint PD receives the other joint's angle as negative feedback on both
branches of each coupled motor. This implements a common length error
without requiring tendon constraints in the forest adjoint.
"""

from __future__ import annotations

import math
import numpy as np
import gymnasium as gym
import torch
import torch.nn.functional as F
import warp as wp
import mujoco_warp as mjw

from ._lab_port_dex import PortDex
from ._lab_dex import T, angle, choose, conj, mul, rotate, xyzw, _capacity
from ._lab_reward import gate
from ._lab_shadow_model import model_xml, DIRECT, COUPLED, TIPS
from ..supermimic.arx5_base import quat_to_rotvec_wxyz, rotvec_to_quat_wxyz

TASK_SPEC = {"hidden": (256, 128)}


__all__: list[str] = ["Hand", "TASK_SPEC", "make_env"]


def goal_bonus(before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
    """Both angles use the goal in force at the start of the transition."""
    post = torch.where(after <= 0.1, 1.0, gate(after, 0.2, 0.1))
    return 250.0 * (post - gate(before, 0.2, 0.1))


def _log_change(q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    rel = mul(r, conj(q))
    v = quat_to_rotvec_wxyz(rel)
    return torch.where(rel[:, :1] < 0, v - 2 * math.pi * F.normalize(v, dim=1), v)


def _exp_change(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return F.normalize(mul(rotvec_to_quat_wxyz(v), q), dim=1)


class Hand(PortDex):
    obs_dim = 157
    action_dim = 20
    max_episode_steps = 600
    control_substeps = 4
    dt = 1 / 240
    hands = 1
    record = False
    differentiable = False

    def __init__(self, n: int, precision: str, seed: int) -> None:
        self.xml = model_xml(self.hands == 2)
        self.bind(self.xml, n, precision, seed)
        self.action_dim = 20 * self.hands
        self.single_action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(self.action_dim,), dtype=np.float32
        )
        self._prev_action = self.q.new_zeros(n, self.action_dim)
        self._targets = self.q.new_zeros(n, self.nu)
        # Warp owns the forward graph. Torch cannot retain the controller's
        # temporary tensors inside that graph's memory pool, so keep these
        # buffers alive until the environment itself is destroyed.
        self._paired_pos = torch.empty_like(self._targets)
        self._paired_vel = torch.empty_like(self._targets)
        self._drive = T(self.d.ctrl)
        self._mid, self._span = (self.lo + self.hi) / 2, (self.hi - self.lo) / 2
        self._tip_tables()
        self._transmission()
        self.home_pos = self.initial[self.nu : self.nu + 3]
        self.fixed_pos = self.q.new_tensor([0.0, -0.39, 0.56])
        self.goal = self.q.new_zeros(n, 4)
        self.progress = self.q.new_zeros(n, 1)
        self._extra_init()
        self.reset(seed=seed)

    def _extra_init(self) -> None:
        pass

    def _tip_tables(self) -> None:
        """Five chains per hand, batched across fingertips at each depth."""
        m = self.mj_model
        self._tips = [
            m.body(pre + t).id for pre in ("", "left_")[: self.hands] for t in TIPS
        ]
        self.tips = torch.as_tensor(self._tips, device=self.device)
        paths = []
        for b in self._tips:
            path = []
            while b:
                path.append(int(b))
                b = m.body_parentid[b]
            paths.append(path[::-1])
        lengths = [len(p) for p in paths]
        self.tables = []
        new = self.q.new_tensor
        for k in range(max(lengths)):
            ids = [p[k] if k < len(p) else 0 for p in paths]
            js = m.body_jntadr[ids]
            idx = np.maximum(js, 0)
            assert not np.any(m.jnt_pos[idx])
            self.tables.append(
                (
                    new(m.body_pos[ids])[None],
                    new(m.body_quat[ids])[None],
                    new(idx, dtype=torch.long),
                    new(m.jnt_axis[idx])[None],
                    new(js >= 0)[None, :, None],
                )
            )
        self.ipos = new(m.body_ipos[self._tips])[None]
        self.rootq = new([1.0, 0.0, 0.0, 0.0])[None, None]

    def tip_kinematics(
        self, q: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        p = q.new_zeros(q.shape[0], len(self._tips), 3)
        r = self.rootq.expand(*p.shape[:2], 4)
        lin = ang = p
        for offset, turn, idx, axis, on in self.tables:
            dr = rotate(r, offset.expand_as(p))
            p = p + dr
            lin = lin + torch.linalg.cross(ang, dr)
            r = mul(r, turn.expand_as(r))
            ang = ang + rotate(r, axis.expand_as(p)) * (
                v.index_select(1, idx).unsqueeze(-1) * on
            )
            h = 0.5 * q.index_select(1, idx).unsqueeze(-1) * on
            r = mul(r, torch.cat((h.cos(), h.sin() * axis), -1))
        return (
            p,
            r,
            lin + torch.linalg.cross(ang, rotate(r, self.ipos.expand_as(p))),
            ang,
        )

    def _transmission(self) -> None:
        i, sibling, scale = np.zeros((3, self.nu), dtype=int)
        ids = []
        for side in range(self.hands):
            base = 24 * side
            for j, k in enumerate(DIRECT):
                ids.append(base + k)
                i[base + k] = 20 * side + j
            for j, k in enumerate(COUPLED):
                ids.append(base + k)
                pair = slice(base + k, base + k + 2)
                i[pair] = 20 * side + 16 + j
                sibling[pair] = (base + k + 1, base + k)
                scale[pair] = 1
        self.motor = self.q.new_tensor(i, dtype=torch.long)
        self.sibling = self.q.new_tensor(sibling, dtype=torch.long)
        self.coupled = self.q.new_tensor(scale)
        lo, hi = self.lo[ids].clone(), self.hi[ids].clone()
        hi.view(self.hands, 20)[:, 16:] = 3.1415
        self.center, self.radius = (lo + hi) / 2, (hi - lo) / 2

    def _action_to_ctrl(self, a: torch.Tensor) -> torch.Tensor:
        return (self.center + self.radius * a.clamp(-1, 1)).index_select(1, self.motor)

    def ctrl(
        self, target: torch.Tensor, q: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        # k=.5, tendon damping=.05: the partner velocity contributes
        # -.05 v_other, with own velocity handled implicitly by the drive.
        return target - self.coupled * (
            q.index_select(1, self.sibling) + 0.1 * v.index_select(1, self.sibling)
        )

    def physics(self) -> None:
        for _ in range(self.control_substeps):
            torch.index_select(self.q, 1, self.sibling, out=self._paired_pos)
            torch.index_select(self.v, 1, self.sibling, out=self._paired_vel)
            self._paired_vel.mul_(0.1)
            self._paired_pos.add_(self._paired_vel).mul_(self.coupled)
            torch.sub(self._targets, self._paired_pos, out=self._drive)
            self.d.qacc_warmstart.zero_()
            mjw.step(self.w, self.d)
            wp.launch(
                _capacity,
                dim=self.num_envs,
                inputs=[self.d.nefc, self.d.overflow, self.d.nacon, self.counters],
            )

    def evolve(self, targets: torch.Tensor) -> torch.Tensor:
        self._targets.copy_(targets)
        # Keep the Torch controller and Warp step on the same captured stream.
        self.sim_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.sim_stream):
            self.launch("shadow", self.physics)
        torch.cuda.current_stream().wait_stream(self.sim_stream)
        return torch.cat((self.q, self.v), 1)

    def random(self, *shape: int) -> torch.Tensor:
        rng = None if self.graph_capture_mode else self.rng
        return torch.rand((self.num_envs, *shape), generator=rng, device=self.device)

    def random_quat(self) -> torch.Tensor:
        x, y = ((self.random(2) - 0.5) * math.pi).unbind(1)
        return torch.stack(
            (
                x.cos() * y.cos(),
                x.sin() * y.cos(),
                x.cos() * y.sin(),
                x.sin() * y.sin(),
            ),
            1,
        )

    def fresh(self) -> torch.Tensor:
        joint = 0.2 * (self.lo + self.random(self.nu) * (self.hi - self.lo))
        pos = self.home_pos + 0.02 * self.random(3) - 0.01
        return torch.cat((joint, pos, self.random_quat(), torch.zeros_like(self.v)), 1)

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[torch.Tensor, dict[str, object]]:
        if seed is not None:
            self.rng.manual_seed(seed)
        self.goal = self.random_quat()
        self.progress = torch.zeros_like(self.progress)
        self._step_count.zero_()
        self._prev_action = torch.zeros_like(self._prev_action)
        self._x = self.fresh()
        self.q.copy_(self._x[:, : self.nq])
        self.v.copy_(self._x[:, self.nq :])
        self.obs = self.features(self._x, self._prev_action, self.goal, self.progress)
        return self.obs, {}

    def position(self, progress: torch.Tensor) -> torch.Tensor:
        return self.fixed_pos.expand(progress.shape[0], 3)

    def features(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        goal: torch.Tensor,
        progress: torch.Tensor,
    ) -> torch.Tensor:
        j = self.nu
        q, v = x[:, : self.nq], x[:, self.nq :]
        p, r, u, w = self.tip_kinematics(q, v)
        obj = q[:, j + 3 : j + 7]
        common = torch.cat(
            (
                q[:, j : j + 3],
                xyzw(obj),
                v[:, j : j + 3],
                0.2 * rotate(obj, v[:, j + 3 : j + 6]),
                self.position(progress),
                xyzw(goal),
                xyzw(mul(obj, conj(goal))),
            ),
            1,
        )
        state = (q[:, :j] - self._mid) / self._span
        vel = v[:, :j] * 0.2
        tip = torch.cat((u, w), 2)
        if self.hands == 1:
            return torch.cat(
                (
                    state,
                    vel,
                    common,
                    p.flatten(1),
                    xyzw(r).flatten(1),
                    tip.flatten(1),
                    a,
                ),
                1,
            )
        blocks = (state, vel, p, xyzw(r), tip, a)
        hp = torch.cat([b.reshape(x.shape[0], 2, -1) for b in blocks], 2)
        return torch.cat((hp.flatten(1), common), 1)

    def transition_outcome(
        self,
        previous: torch.Tensor,
        x: torch.Tensor,
        a: torch.Tensor,
        goal: torch.Tensor,
        progress: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        # Handover retains its original, state-only reward.
        if self.hands == 2:
            return self.outcome(x, a, goal, progress)
        j = self.nu
        before = angle(previous[:, j + 3 : j + 7], goal)
        theta = angle(x[:, j + 3 : j + 7], goal)
        d = (x[:, j : j + 3] - self.fixed_pos).norm(dim=1)
        reward = (
            -10 * d
            + 1 / (theta + 0.1)
            - 0.0002 * a.square().sum(1)
            + goal_bonus(before, theta)
        )
        hit = theta <= 0.1
        return reward, d >= 0.24, hit, progress, theta, d

    def next_goal(
        self, goal: torch.Tensor, hit: torch.Tensor, done: torch.Tensor
    ) -> torch.Tensor:
        return choose(done | hit, self.random_quat(), goal)

    def transition_features(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        goal: torch.Tensor,
        progress: torch.Tensor,
    ) -> torch.Tensor:
        return self.features(x, a, goal, progress)

    def reset_features(
        self, fresh: torch.Tensor, done: torch.Tensor, terminal: torch.Tensor
    ) -> torch.Tensor:
        return self.features(
            fresh, torch.zeros_like(self._prev_action), self.goal, self.progress
        )

    def step(
        self, action: torch.Tensor
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]
    ]:
        a = action.to(dtype=torch.float32, device=self.device)
        previous = self._x
        x = self.evolve(self._action_to_ctrl(a))
        count = self._step_count + 1
        reward, term, hit, progress, err, dist = self.transition_outcome(
            previous, x, a, self.goal, self.progress
        )
        trunc = count >= self.max_episode_steps - 1
        done = term | trunc
        # Preserve the pre-reset transition, including any newly drawn target.
        goal = self.next_goal(self.goal, hit, torch.zeros_like(done))
        terminal = self.transition_features(x, a, goal, progress)
        details = {"terminal_observation": terminal}
        if self.record:
            details.update(
                state=x.detach(),
                goal=self.goal,
                target=self.position(self.progress),
                hit=hit,
                error=err,
                distance=dist,
                progress=progress,
                post=self.pack(x, goal, progress, count),
            )
        with torch.no_grad():
            self.goal = choose(done, self.random_quat(), goal)
            self.progress = choose(done, torch.zeros_like(progress), progress)
            self._step_count = torch.where(done, 0, count)
            fresh = self.fresh()
        self._x = choose(done, fresh, x)
        self._prev_action = choose(done, torch.zeros_like(a), a)
        if not self.differentiable:
            self.q.copy_(self._x[:, : self.nq])
            self.v.copy_(self._x[:, self.nq :])
        # Reuse the two feature batches instead of recomputing FK on live lanes.
        with torch.no_grad():
            reset_obs = self.reset_features(fresh, done, terminal)
        obs = choose(done, reset_obs, terminal)
        return self.finish(reward, term, trunc, obs, details)

    @property
    def _phys_state(self) -> torch.Tensor:
        return self._x

    @_phys_state.setter
    def _phys_state(self, value: torch.Tensor) -> None:
        self._x = value

    def detach_state(self) -> torch.Tensor:
        self._x = self._x.detach()
        self._prev_action = self._prev_action.detach()
        self.obs = self.features(self._x, self._prev_action, self.goal, self.progress)
        return self.obs

    @property
    def wm_state_dim(self) -> int:
        return self.nq + self.nv + 6

    @property
    def wm_delta_dim(self) -> int:
        return self.nq + self.nv - 1 + (3 if self.hands == 1 else 0)

    def pack(
        self,
        x: torch.Tensor,
        goal: torch.Tensor,
        progress: torch.Tensor,
        count: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat((x, goal, progress, count[:, None].float()), 1)

    def extract_wm_state(self, phys_state: torch.Tensor) -> torch.Tensor:
        return self.pack(phys_state, self.goal, self.progress, self._step_count)

    def wm_targets(self, s: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        k = self.nu + 3
        diff = s1 - s
        parts = [
            diff[:, :k],
            _log_change(s[:, k : k + 4], s1[:, k : k + 4]),
            diff[:, k + 4 : -6],
        ]
        if self.hands == 1:
            parts.append(_log_change(s[:, -6:-2], s1[:, -6:-2]))
        return torch.cat(parts, 1)

    def wm_integrate(self, s: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        k, n = self.nu + 3, self.nq + self.nv
        quat = _exp_change(s[:, k : k + 4], delta[:, k : k + 3])
        x = torch.cat(
            (s[:, :k] + delta[:, :k], quat, s[:, k + 4 : n] + delta[:, k + 3 : n - 1]),
            1,
        )
        goal, progress = s[:, -6:-2], s[:, -2:-1]
        if self.hands == 1:
            goal = choose(
                angle(quat, goal) <= 0.1, _exp_change(goal, delta[:, n - 1 :]), goal
            )
        else:
            progress = self.next_progress(x, progress)[0]
        return torch.cat((x, goal, progress, s[:, -1:] + 1), 1)

    def wm_obs_and_reward(
        self, s: torch.Tensor, a: torch.Tensor, prev_a: torch.Tensor, s1: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        x = s1[:, :-6]
        obs = self.features(x, a, s1[:, -6:-2], s1[:, -2:-1])
        reward, term, *_ = self.transition_outcome(
            s[:, :-6], x, a, s[:, -6:-2], s[:, -2:-1]
        )
        return obs, reward, term | (s1[:, -1] >= self.max_episode_steps - 1)


def make_env(num_envs: int, precision_mode: str = "fp32", seed: int = 0) -> Hand:
    return Hand(num_envs, precision_mode, seed)
