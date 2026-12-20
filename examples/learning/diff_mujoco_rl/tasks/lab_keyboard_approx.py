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
"""SO-101 full ANSI typing with a six-axis DexUni arm and 108 moving keys."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import warp as wp
from ._lab_port_dex import PortDex
from ._lab_dex_grad import GradEnv
from ._lab_dex import T, choose, rotate, conj
from ._lab_reward import gate
from ._lab_key_physics import arm_xml, KeyPhysics

TASK_SPEC = {"hidden": (256, 128)}
__all__ = ["Keyboard", "TASK_SPEC", "make_env"]


class Keyboard(KeyPhysics, GradEnv, PortDex):
    obs_dim = 1422
    action_dim = 6
    hands = 0
    max_episode_steps = 150
    dt = 0.005
    control_substeps = 8
    nconmax = 16
    njmax = 128
    record = False
    # Arm positions + velocities, 108 key positions + velocities, maximum
    # normal force, target[5], typed[5], max/min prefix, board[4], step.
    wm_state_dim = 246
    wm_delta_dim = 229

    def __init__(self, n: int, precision: str, seed: int) -> None:
        self.xml = arm_xml()
        self.bind(self.xml, n, precision, seed)
        self.setup_keys()
        self._last_con_out = self.q.new_zeros(n, 1, 1)
        self.refresh()
        self.reset(seed=seed)

    def _bind_chain(self) -> None:
        pass

    @property
    def _phys_state(self) -> torch.Tensor:
        return self._x

    @_phys_state.setter
    def _phys_state(self, value: torch.Tensor) -> None:
        self._x = value

    def prefix(self, target: torch.Tensor, typed: torch.Tensor) -> torch.Tensor:
        match = (target == typed) & (target >= 0)
        return match.float().cumprod(1).sum(1, keepdim=True)

    def random_start(self, n: int, rng: torch.Generator) -> torch.Tensor:
        def rand(k):
            return torch.rand((n, k), device=self.device, generator=rng)

        def keys():
            index = (107 * rand(5)).floor()
            return index + (index >= self.backspace).float()

        layout = torch.cat(
            (
                (19 * rand(1)).floor(),
                0.025 + 0.035 * rand(1),
                0.75 * rand(1),
                0.2 * rand(1) - 0.1,
            ),
            1,
        )
        length = 1 + (rand(1) * 5).floor()
        typed_len = (rand(1) * 6).floor()
        target = torch.where(self.id5 < length, keys(), -1.0)
        candidate = torch.where((rand(5) < 0.5) & (target >= 0), target, keys())
        # No instant solution at reset, including a one-letter command.
        bad = (typed_len == length) & (self.id5 == length - 1) & (candidate == target)
        alt = (candidate + 1).remainder(108)
        candidate = torch.where(bad, alt + (alt == self.backspace).float(), candidate)
        typed = torch.where(self.id5 < typed_len, candidate, -1.0)
        pre = self.prefix(target, typed)
        nxt = target.gather(1, pre.long().clamp_max(4))
        nxt = torch.where(typed_len > pre, self.backspace, nxt).long()
        centers = self.geometry(layout)[2]
        hover = (
            centers.gather(1, nxt[:, :, None].expand(-1, 1, 3)).squeeze(1) + self.hover
        )
        q = (0.5 * rand(6) - 0.25).clamp(self.lo, self.hi)
        q = self.ik(q, hover, 1 + (rand(1) * 4).floor())
        return torch.cat(
            (
                q,
                q.new_zeros(n, 223),
                target,
                typed,
                pre,
                pre,
                layout,
                q.new_zeros(n, 1),
            ),
            1,
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[torch.Tensor, dict[str, object]]:
        with torch.no_grad():
            if seed is not None:
                self.rng.manual_seed(seed)
            self.bank = self.random_start(8192, self.rng)
            self._x = self.random_start(self.num_envs, self.rng)
            self._step_count.zero_()
            self._prev_action = torch.zeros_like(self._prev_action)
            self.obs = self.features(self._x, self._prev_action)
            return self.obs, {}

    def features(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        target, typed = s[:, 229:234], s[:, 234:239]
        board = self.geometry(s[:, 241:245])
        p = board[2] + board[5][:, None] * s[:, 12:120, None]
        local = rotate(
            conj(self.base_r)[:, None, :].expand_as(torch.cat((p, p[:, :, :1]), -1)),
            p - self.base_p,
        )
        words = (
            (torch.cat((target, typed), 1).unsqueeze(2) == self.id108)
            .flatten(1)
            .float()
        )
        return torch.cat((words, a, s[:, :12], local.flatten(1).clamp(-2, 2)), 1)

    def read_keys(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        target, typed = s[:, 229:234], s[:, 234:239]
        keys = self.boards.index_select(0, s[:, 241].long())
        level = (keys[:, :, 11] + keys[:, :, 12]) * 0.5
        pressed = (x[:, 12:120] < level) & (s[:, 12:120] >= level) & (s[:, 245:246] > 0)
        length = (typed >= 0).sum(1, keepdim=True)
        length = (
            length - pressed[:, self.backspace : self.backspace + 1].long()
        ).clamp_min(0)
        buf = torch.where(self.id5 < length, typed, -1.0)
        letters = pressed & (self.id108 != self.backspace)
        index = length + letters.long().cumsum(1) - 1
        dest = torch.where(letters & (index < 5), index, 5)
        # All overflow writes go to a discarded padding column.
        buf = F.pad(buf, (0, 1), value=-1.0).scatter(
            1, dest, self.id108.expand_as(dest).float()
        )[:, :5]
        pre = self.prefix(target, buf)
        return torch.cat(
            (
                x,
                target,
                buf,
                torch.maximum(pre, s[:, 239:240]),
                torch.minimum(pre, s[:, 240:241]),
                s[:, 241:245],
                s[:, 245:246] + 1,
            ),
            1,
        )

    @staticmethod
    def _onset(
        q0: torch.Tensor, q1: torch.Tensor, level: torch.Tensor, low: torch.Tensor
    ) -> torch.Tensor:
        # For hard switches relu(down_1 - down_0) is exactly the rising edge.
        # Take the difference of the two softened switches *before* smoothing
        # the positive part. Multiplying their probabilities instead pays for
        # a stationary key at every step, especially near the threshold.
        delta = gate(q1, level, low) - gate(q0, level, low)
        return 0.5 * (delta + (delta.square() + 1.0e-16).sqrt())

    def outcome(
        self, s: torch.Tensor, a: torch.Tensor, nxt: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        target, typed = s[:, 229:234], s[:, 234:239]
        nt = (target >= 0).sum(1)
        have = (typed >= 0).sum(1)
        pre = self.prefix(target, typed).squeeze(1)
        key = (
            target.gather(1, pre.long().clamp_max(4)[:, None])
            .squeeze(1)
            .long()
            .clamp_min(0)
        )
        k = self.boards.index_select(0, s[:, 241].long())
        low = k[:, :, 11]
        level = (low + k[:, :, 12]) * 0.5
        # Soft onset of the next edit. The actual typing machine processes
        # every key in order, independently of the smooth training reward.
        on = self._onset(s[:, 12:120], nxt[:, 12:120], level, low)
        on = on * (s[:, 245:246] > 0)
        letter = on.gather(1, key[:, None]).squeeze(1) * ((pre == have) & (pre < nt))
        erase = on[:, self.backspace]
        progress = letter * (pre == s[:, 239]) - erase * (
            (pre == s[:, 240]) & (pre == have) & (have > 0)
        )
        bonus = letter * (pre + 1 == nt) + erase * ((pre == nt) & (have == nt + 1))
        v = nxt[:, 6:12]
        tau = (self.kp * (s[:, :6] + 0.02 * a - nxt[:, :6]) - self.kd * v).clamp(
            -self.force_limit, self.force_limit
        )
        power = ((tau * v).square() + 1e-12).sqrt().sum(1)
        speed = v.abs().amax(1)
        reward = 0.04 * (
            2 * progress
            + 50 * bonus
            - 0.0005 * power
            - 10 * gate(speed / 30.0, 1.0, 1.1)
        )
        hit = (target == nxt[:, 234:239]).all(1)
        abnormal = (speed > 30) | (nxt[:, 228] > 20)
        return reward, hit | abnormal, hit

    def advance_keys(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = s[:, :229]
        target = s[:, :6] + 0.02 * a
        scene = self.geometry(s[:, 241:245])
        warm = T(self.d.qacc_warmstart)
        for _ in range(self.control_substeps):
            wrench, z, zd, load = self.key_contact(x, scene)
            warm.zero_()
            arm, _ = self.adjoint.step(
                x[:, :12].contiguous(), target, wrench, params=self._params
            )
            self._invalid.add_(1.0 - self.adjoint.last_adjoint_valid.float())
            if torch.cuda.current_stream() == self.adjoint.capture_stream:
                with wp.ScopedStream(
                    self.adjoint._warp_stream, sync_enter=False, sync_exit=False
                ):
                    self._count()
            else:
                self.launch("capacity", self._count)
            x = torch.cat((arm, z, zd, load), 1)
        return x

    def step(
        self, action: torch.Tensor
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]
    ]:
        s = self._x
        a = action.float()
        x = self.advance_keys(s, a)
        post = self.read_keys(s, x)
        r, term, hit = self.outcome(s, a, post)
        trunc = post[:, 245] >= 150
        done = term | trunc
        info = {"terminal_observation": self.features(post, a)}
        if self.record:
            target = post[:, 229:234]
            typed = post[:, 234:239]
            prefix = self.prefix(target, typed).squeeze(1)
            distance = (target >= 0).sum(1) + (typed >= 0).sum(1) - 2 * prefix
            info.update(
                state=post,
                post=post,
                target=target,
                goal=typed,
                hit=hit,
                error=prefix,
                distance=distance,
            )
        idx = torch.randint(
            8192,
            (self.num_envs,),
            generator=None if self.graph_capture_mode else self.rng,
            device=self.device,
        )
        self._x = choose(done, self.bank.index_select(0, idx), post)
        self._step_count = self._x[:, 245].long()
        self._prev_action = choose(done, torch.zeros_like(a), a)
        self.obs = self.features(self._x, self._prev_action)
        return self.obs, r, term, trunc, info

    def detach_state(self) -> torch.Tensor:
        self._x = self._x.detach()
        self._prev_action = self._prev_action.detach()
        self.obs = self.features(self._x, self._prev_action)
        return self.obs

    def restore_checkpoint_state(
        self, state_tensors: tuple[torch.Tensor, ...], metadata: dict[str, object]
    ) -> torch.Tensor:
        self._x, self._prev_action, self._last_con_out = state_tensors
        self._step_count = metadata["step_count"].clone()
        return self.features(self._x, self._prev_action)

    def extract_wm_state(self, phys_state: torch.Tensor) -> torch.Tensor:
        return phys_state

    def wm_targets(self, s: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        return s1[:, :229] - s[:, :229]

    def wm_integrate(self, s: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return self.read_keys(s, s[:, :229] + delta)

    def wm_obs_and_reward(
        self, s: torch.Tensor, a: torch.Tensor, prev_a: torch.Tensor, s1: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        r, t, _ = self.outcome(s, a, s1)
        return self.features(s1, a), r, t | (s1[:, 245] >= 150)


def make_env(num_envs: int, precision_mode: str = "fp32", seed: int = 0) -> Keyboard:
    return Keyboard(num_envs, precision_mode, seed)
