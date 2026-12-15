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

"""Common continuous-action desktop Lift environment and world-model adapter."""

from __future__ import annotations

import numpy as np
import torch

from ..core.base_env import DiffMuJoCoBaseEnv
from .lift_models import build, reference

__all__ = ["TableLift"]


def _lift_status(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    goal: torch.Tensor,
    next_state: torch.Tensor,
    con: torch.Tensor,
    held: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Require simultaneous contacts near both pads for each consecutive hold step."""
    lifted = c[:, 2] > 0.055
    reached = (c - goal).norm(dim=1) < 0.05
    near = ((a - c).norm(dim=1) < 0.044) & ((b - c).norm(dim=1) < 0.044)
    closed = next_state[:, 7:9].sum(1) < 0.055
    hit = (con[:, :, 16] > 0.05) & (
        (con[:, :, 1:4] - c[:, None, :]).abs().amax(2) < 0.030
    )
    contact = [
        (hit & ((con[:, :, 1:4] - v[:, None, :]).norm(dim=2) < 0.022)).any(1)
        for v in (a, b)
    ]
    fingers = contact[0] & contact[1] & near & closed
    valid = lifted & reached & fingers
    held = torch.where(valid, held + 1, 0)
    return lifted, reached, fingers, held


class TableLift(DiffMuJoCoBaseEnv):
    """Grasp a free cube with physical fingers and hold it until the horizon."""

    use_end_contacts = True
    action_dim = 8
    obs_dim = 31 + 3 + 3 + 3 + 8 + 1
    wm_state_dim = 32
    wm_delta_dim = 31

    def __init__(
        self,
        robot: str,
        num_envs: int = 256,
        precision_mode: str = "fp32_refined",
        seed: int = 0,
        device: str = "cuda:0",
        curriculum_steps: int = 0,
    ) -> None:
        self.robot = robot
        self.hz = 30 if robot == "panda" else 50
        sub = 8 if robot == "panda" else 5
        super().__init__(
            xml=build(robot),
            num_envs=num_envs,
            dt=1 / (sub * self.hz),
            control_substeps=sub,
            max_episode_steps=360 if robot == "panda" else 250,
            device=device,
            precision_mode=precision_mode,
            nconmax=32,
            enable_multiccd=False,
            njmax=160,
            seed=seed,
        )
        ref = reference(robot)
        assert self.nq == 16 and self.nv == 15 and self.nu == 9
        m = self.mj_model
        assert np.array_equal(m.actuator_trnid[:, 0], np.arange(9))
        assert (
            all(m.joint(i).name.endswith("joint" + str(i + 1)) for i in range(7))
            and "cube" in m.joint(9).name
        )
        self.pads = [
            next(k for k in self.fk.geom_names if side + "_finger_pad" in k)
            for side in ("left", "right")
        ]
        self.knots = torch.tensor(ref["knots"], device=device, dtype=torch.float32)
        self.goal = torch.tensor([*ref["xy"], 0.155], device=device)
        self.init = torch.tensor(
            ref["knots"][0][:7]
            + [0.038, 0.038]
            + ref["xy"]
            + [0.025, 1.0, 0.0, 0.0, 0.0]
            + [0.0] * 15,
            device=device,
        )
        self.center = self.knots[:, 7:].mean(0)
        self.scale = (self.knots[:, 7:] - self.center).abs().amax(0) + 0.06
        self.ranges = torch.tensor(
            m.actuator_ctrlrange, device=device, dtype=torch.float32
        )
        self.held = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.spread = 0.012
        self._current = None
        self._reset_rng = torch.Generator(device=device).manual_seed(seed + 100000)
        self.curriculum_steps = curriculum_steps
        self.interactions = 0
        self.counts = torch.zeros((4, 2), dtype=torch.long, device=self.device)
        self.graph_capture_mode = False

    def _sample_initial_state(self, count, generator=None):
        x = self.init.repeat(count, 1)
        x[:, 9:11] += (
            torch.rand(
                count, 2, device=self.device, generator=generator or self._reset_rng
            )
            * 2
            - 1
        ) * self.spread
        if self.curriculum_steps:
            stage = min(3, 5 * self.interactions // self.curriculum_steps)
            # Keep the cube on the table and the fingers open. Only the initial
            # arm posture changes. The final 40% uses the normal table reset.
            rnd = torch.rand(
                count, 2, device=self.device, generator=generator or self._reset_rng
            )
            mask = rnd[:, 0] < (3 - stage) * 0.25
            index = 16 - (rnd[:, 1] * 3).long()
            x[:, :7] = torch.where(mask[:, None], self.knots[index, :7], x[:, :7])
            self.counts[stage, 0] += mask.sum()
            self.counts[stage, 1] += count
        return x

    def reset(self, **kwargs: object) -> tuple[torch.Tensor, dict]:
        """Start a new training schedule only on an explicit batch reset."""
        self.interactions = 0
        self.counts.zero_()
        return super().reset(**kwargs)

    def _reset_task_buffers(self, reset_mask):
        self.held = (
            torch.zeros_like(self.held)
            if reset_mask is None
            else torch.where(reset_mask, 0, self.held)
        )

    def _extra_checkpoint_tensors(self):
        return (
            self.held,
            self._reset_rng.get_state(),
            self.counts.clone(),
            torch.tensor(self.interactions),
        )

    def _restore_extra_checkpoint_tensors(self, extra):
        self.held = extra[0]
        self._reset_rng.set_state(extra[1].cpu())
        self.counts.copy_(extra[2])
        self.interactions = int(extra[3])

    def _action_to_ctrl(self, action):
        target = self.center + self.scale * action[:, :7]
        finger = 0.022 + 0.019 * action[:, 7:8]
        return torch.cat((target, finger, finger), 1).clamp(
            self.ranges[:, 0], self.ranges[:, 1]
        )

    def scripted(self) -> torch.Tensor:
        """Return an open-loop positive control without using cube coordinates."""
        t = self._step_count.float() / self.hz
        u = (t / 0.8).clamp(0, 1) - ((t - 1.3) / 0.9).clamp(0, 1)
        k = (u * 16).long().clamp(0, 15)
        q = torch.lerp(self.knots[k, 7:], self.knots[k + 1, 7:], (u * 16 - k)[:, None])
        f = 0.038 - 0.022 * ((t - 0.85) / 0.25).clamp(0, 1)
        return torch.cat(
            ((q - self.center) / self.scale, ((f - 0.022) / 0.019)[:, None]), 1
        )

    def _parts(self, st, xpos, xmat):
        a, b = [self.fk.geom_world_pos(xpos, xmat, k) for k in self.pads]
        cube = st[:, 9:12]
        return a, b, cube

    def _observe(self, st, parts, history, tick):
        a, b, c = parts
        return torch.cat(
            (
                st,
                a - c,
                b - c,
                self.goal - c,
                history,
                tick[:, None] / self.max_episode_steps,
            ),
            1,
        )

    def _compute_obs(self, phys_state, xpos, xmat, con_out):
        parts = self._parts(phys_state, xpos, xmat)
        if self._current is not None:
            return self._observe(phys_state, parts, self._current, self._step_count + 1)
        return self._observe(phys_state, parts, self._prev_action, self._step_count)

    def _reward(self, prev, st, parts, act, pa):
        a, b, c = parts
        dist = ((a + b) * 0.5 - c).norm(dim=1)
        error = (self.goal - c).norm(dim=1)
        progress = (self.goal - prev[:, 9:12]).norm(dim=1) - error
        close = torch.exp(-25 * dist)
        width = (a - b).norm(dim=1)
        grip = torch.exp(-1200 * (width - 0.057).square()) * close
        return (
            1.5 * close
            + grip
            + 4 * (c[:, 2] - 0.025).clamp(0, 0.13) / 0.13
            + 3 * torch.exp(-18 * error)
            + 15 * progress
            - 0.012 * (act - pa).square().sum(1)
            - 0.0003 * st[:, 16:23].square().sum(1)
        )

    def step(
        self, action: torch.Tensor
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]
    ]:
        """Use the latest action in the terminal observation, zero history after reset."""
        self.interactions += self.num_envs
        self._current = action
        try:
            out = super().step(action)
        finally:
            self._current = None
        obs, r, end, tr, info = out
        obs = torch.cat(
            (
                obs[:, :-9],
                self._prev_action,
                self._step_count[:, None] / self.max_episode_steps,
            ),
            1,
        )
        return obs, r, end, tr, info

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
        parts = self._parts(next_state, xpos, xmat)
        a, b, c = parts
        r = self._reward(prev_state, next_state, parts, action, prev_action)
        lifted, reached, fingers, self.held = _lift_status(
            a, b, c, self.goal, next_state, con_out, self.held
        )
        timeout = step_count >= self.max_episode_steps
        info = dict(
            success=timeout & (self.held >= self.hz // 2),
            lifted=lifted,
            near=fingers,
            reached=reached,
            height=c[:, 2],
            finite=torch.isfinite(next_state).all(1),
        )
        return r, torch.zeros_like(timeout), timeout, info

    def extract_wm_state(self, x: torch.Tensor) -> torch.Tensor:
        """Append control time to the physical state."""
        return torch.cat((x, self._step_count[:, None].float()), 1)

    def wm_targets(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Learn physical increments. Time advances deterministically."""
        return y[:, :31] - x[:, :31]

    def wm_integrate(self, x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """Normalize the free body's quaternion after integration."""
        z = x[:, :31] + d
        q = torch.nn.functional.normalize(z[:, 12:16], dim=1)
        return torch.cat((z[:, :12], q, z[:, 16:], x[:, 31:] + 1), 1)

    def wm_obs_and_reward(
        self, s: torch.Tensor, act: torch.Tensor, prev: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply the physical observation and reward to the world-model prediction."""
        xp, xm = self.fk.forward(y[:, :16])
        p = self._parts(y, xp, xm)
        return (
            self._observe(y[:, :31], p, act, y[:, 31]),
            self._reward(s[:, :31], y[:, :31], p, act, prev),
            y[:, 31] >= self.max_episode_steps,
        )
