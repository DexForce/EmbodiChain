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
"""Free pin with two physical finger pads and learned Cartesian insertion commands."""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from ..core.base_env import DiffMuJoCoBaseEnv
from .pin_model import CLEARANCE, pin_reference, pin_scene

__all__ = ["PandaPin", "make_env"]


def _pin_status(
    st: torch.Tensor,
    con: torch.Tensor,
    target: torch.Tensor,
    peak: torch.Tensor,
    held: torch.Tensor,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Reject a seated pin if a previous wall strike exceeded radial clearance."""
    above = (con[:, :, 3] > 0.02505) & (con[:, :, 16] > 0.01)
    dy = con[:, :, 2] - st.detach()[:, 10:11]
    both = (above & (dy > 0.002)).any(1) & (above & (dy < -0.002)).any(1)
    depth = 0.05 - st[:, 11]
    xy = (st[:, 9:11] - target[:2]).norm(dim=1)
    tilt = st[:, 13:15].norm(dim=1)
    aligned = xy < 0.0025
    seated = (depth >= 0.024) & (depth <= 0.0251) & aligned
    valid = seated & both & (peak <= CLEARANCE * 1e6) & (tilt < 0.00872654)
    held = torch.where(valid, held + 1, 0)
    return both, aligned, seated, depth, xy, held


class PandaPin(DiffMuJoCoBaseEnv):
    """Use a gravity-compensated PD reference. The policy must produce the advance itself."""

    action_dim = 4
    obs_dim = 42
    wm_state_dim = 33
    wm_delta_dim = 32
    robot = "pin"
    record_pin_geoms = False

    def __init__(
        self,
        num_envs: int = 256,
        precision_mode: str = "fp32_refined",
        seed: int = 0,
        device: str = "cuda:0",
        *,
        cylinder: bool = False,
    ) -> None:
        xml = pin_scene(cylinder=cylinder)
        super().__init__(
            xml=xml,
            num_envs=num_envs,
            dt=0.0005,
            control_substeps=28,
            max_episode_steps=150,
            nconmax=96,
            njmax=384,
            enable_multiccd=True,
            precision_mode=precision_mode,
            seed=seed,
            device=device,
        )
        if (self.nq, self.nv, self.nu) != (
            16,
            15,
            9,
        ) or "pin" not in self.mj_model.joint(9).name:
            raise ValueError("Unexpected Panda pin model layout")
        self._reset_rng = torch.Generator(device=self.device).manual_seed(seed + 100000)
        self.interactions = 0
        start, knots = pin_reference()

        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float32, device=self.device)

        self.initial = tensor(start)
        self.knots = tensor(knots)
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        d.qpos[:] = start[:16]
        mujoco.mj_forward(m, d)
        jac = np.zeros((6, m.nv))
        mujoco.mj_jacSite(m, d, jac[:3], jac[3:], m.site("tcp").id)
        self.lateral = tensor(np.linalg.pinv(jac[:, :7])[:, :2].T)
        self.target = tensor([0.47, 0.0, 0.025])
        self.scale = tensor([1000.0, 1000.0, 40.0])
        self.ranges = tensor(self.mj_model.actuator_ctrlrange)
        self.held = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self.peak = torch.zeros(num_envs, device=self.device)
        self.feed = torch.zeros(num_envs, device=self.device)

    def _sample_initial_state(self, count, generator=None):
        r = (
            torch.rand(
                count, 2, device=self.device, generator=generator or self._reset_rng
            )
            * 2
            - 1
        )
        x = self.initial.repeat(count, 1)
        x[:, 9] += r[:, 0] * 0.0003
        # Vary hand and peg together along the closing axis to avoid initial overlap.
        y = r[:, 1] * 0.0002
        x[:, 10] += y
        x[:, :7] += y[:, None] * self.lateral[1]
        return x

    def _reset_task_buffers(self, reset_mask):
        mask = (
            torch.ones_like(self.held, dtype=torch.bool)
            if reset_mask is None
            else reset_mask
        )
        self.held = torch.where(mask, 0, self.held)
        self.peak = torch.where(mask, 0.0, self.peak)
        self.feed = torch.where(mask, 0.0, self.feed)

    def reset(self, **kw: object) -> tuple[torch.Tensor, dict]:
        """Reset clocks and independent generators."""
        self.interactions = 0
        return super().reset(**kw)

    def _extra_checkpoint_tensors(self):
        return (
            self.held,
            self.peak,
            self.feed,
            self._reset_rng.get_state(),
            torch.tensor(self.interactions),
        )

    def _restore_extra_checkpoint_tensors(self, extra):
        self.held, self.peak, self.feed = extra[:3]
        self._reset_rng.set_state(extra[3].cpu())
        self.interactions = int(extra[4])

    def detach_state(self) -> torch.Tensor:
        """Detach the controller integrator at truncated BPTT boundaries."""
        self.feed = self.feed.detach()
        return super().detach_state()

    def _cmd(self, a):
        return (self.feed + 0.45 * a[:, 2]).clamp(0, 26.6)

    def _action_to_ctrl(self, action):
        a = action.clamp(-1, 1)
        u = self._cmd(a) * 10
        k = u.long().clamp(0, 265)
        ref = torch.lerp(self.knots[k], self.knots[k + 1], (u - k)[:, None])
        q = ref + 0.0006 * a[:, :2] @ self.lateral
        f = 0.00225 + 0.00075 * a[:, 3:4]
        return torch.cat([q, f, f], 1).clamp(self.ranges[:, 0], self.ranges[:, 1])

    def _obs(self, x, feed, t, prev):
        return torch.cat(
            [
                x[:, :31],
                feed[:, None] / 26.6,
                prev,
                t[:, None] / 150,
                (x[:, 9:12] - self.target) * self.scale,
                x[:, 13:15] * 20,
            ],
            1,
        )

    def _compute_obs(self, phys_state, xpos, xmat, con_out):
        return self._obs(phys_state, self.feed, self._step_count, self._prev_action)

    def _reward(self, x, z, a, prev):
        p = z[:, 9:12] - self.target
        lateral = p[:, :2].norm(dim=1) * 1000
        tilt = z[:, 13:15].norm(dim=1)
        depth = (0.05 - z[:, 11]) * 1000
        xy = torch.exp(-2 * lateral)
        hold = torch.exp(-800 * (z[:, 7:9] - 0.003993).abs().sum(1))
        progress = (x[:, 11] - z[:, 11]) * 1000
        return (
            2 * xy
            + 1.5 * hold
            + 1.5 * torch.exp(-80 * tilt)
            + 5 * (depth / 25).clamp(-0.15, 1) * xy
            + 6 * torch.exp(-(depth - 25).abs()) * hold * xy
            + 2 * progress.clamp(-1, 1) * xy
            - 0.08 * (a - prev).square().sum(1)
            - 0.03 * a[:, :2].square().sum(1)
        )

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
        raise RuntimeError("PandaPin.step aggregates contacts before scoring")

    def _control_reward(self, x, st, a, prev, contacts):
        return self._reward(x, st, a, prev)

    def _load_metrics(self, samples: torch.Tensor) -> dict[str, torch.Tensor]:
        return {}

    def step(self, action: torch.Tensor) -> tuple:
        """Track wall penetration at 2 kHz, score contact at control boundaries before reset."""
        self.interactions += self.num_envs
        # Preserve the sampled action for PPO. Record the applied action in
        # the observation, temporal penalty, checkpoint and gradient replay.
        a = action.clamp(-1, 1)
        audit = getattr(self, "study_trace", None)
        if audit is not None:
            audit.start(self, a)
        ctrl = self._action_to_ctrl(a)
        if audit is not None:
            audit.watch("ctrl", ctrl)
        x = self._phys_state
        st = x
        forces = []
        for _ in range(self.control_substeps):
            st, c = self.adjoint.step(st, ctrl)
            if audit is not None:
                audit.observe(self.adjoint, st, c, None)
            if self.validity_trace is not None:
                self.validity_trace.append(self.adjoint.last_adjoint_valid)
            sample = (c[:, :, 0], c[:, :, 3], c[:, :, 16])
            if self.record_pin_geoms:
                sample += self.adjoint.last_contact_geoms.unbind(-1)
            forces.append(torch.stack(sample, dim=2).detach())
        C = torch.stack(forces)
        wall = (
            (C[:, :, :, 1] > 0.001) & (C[:, :, :, 1] < 0.02505) & (C[:, :, :, 2] > 0.01)
        )
        pen = torch.where(wall, -C[:, :, :, 0], 0.0).amax((0, 2)) * 1e6
        self.peak = torch.maximum(self.peak, pen)
        loads = self._load_metrics(C)
        con = c.detach()
        both, aligned, seated, depth, xy, self.held = _pin_status(
            st, con, self.target, self.peak, self.held
        )
        tick = self._step_count + 1
        done = tick >= self.max_episode_steps
        feed = self._cmd(a)
        obs = self._obs(st, feed, tick, a)
        info = dict(
            terminal_observation=obs,
            near=both,
            lifted=aligned,
            reached=seated,
            success=done & (self.held >= 8),
            height=depth,
            finite=torch.isfinite(st).all(1),
            peak_um=self.peak,
            error_mm=xy * 1000,
            **loads,
        )
        reward = self._control_reward(x, st, a, self._prev_action, c)
        self._phys_state = st
        self._prev_action = a
        self.feed = feed
        self._step_count = tick
        self._last_con_out = con
        if bool(done.any()):
            mask = done[:, None]
            self._phys_state = torch.where(
                mask, self._sample_initial_state(self.num_envs), st
            )
            self._prev_action = torch.where(mask, 0.0, a)
            self._last_con_out = torch.where(mask[:, :, None], 0.0, con)
            self._step_count = torch.where(done, 0, tick)
            self._reset_task_buffers(done)
            obs = self._compute_obs(self._phys_state, None, None, None)
        return obs, reward, torch.zeros_like(done), done, info

    def extract_wm_state(self, x: torch.Tensor) -> torch.Tensor:
        """Include the axial position command and control clock."""
        return torch.cat([x, self.feed[:, None], self._step_count[:, None].float()], 1)

    def wm_targets(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Target physical and integrated command changes."""
        return y[:, :32] - x[:, :32]

    def wm_integrate(self, x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """Restore unit quaternion and exact time."""
        z = x[:, :32] + d
        return torch.cat(
            [
                z[:, :12],
                torch.nn.functional.normalize(z[:, 12:16], dim=1),
                z[:, 16:31],
                z[:, 31:32].clamp(0, 26.6),
                x[:, 32:] + 1,
            ],
            1,
        )

    def wm_obs_and_reward(
        self, s: torch.Tensor, act: torch.Tensor, prev: torch.Tensor, y: torch.Tensor
    ) -> tuple:
        """Apply physical features, reward and timeout to imagined states."""
        return (
            self._obs(y, y[:, 31], y[:, 32], act.clamp(-1, 1)),
            self._reward(s, y, act.clamp(-1, 1), prev),
            y[:, 32] >= 150,
        )


def make_env(
    num_envs: int = 256,
    precision_mode: str = "fp32_refined",
    seed: int = 0,
    device: str = "cuda:0",
) -> PandaPin:
    """Build the free-pin insertion environment."""
    return PandaPin(num_envs, precision_mode, seed, device)
