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

from collections.abc import Callable

import numpy as np
import torch

from ..core.base_env import DiffMuJoCoBaseEnv
from .lift_models import build, reference

__all__ = ["TableLift"]

_PRECISION_REWARDS = ("precision", "precision_geometry")


@torch.no_grad()
def _pad_candidates(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    con: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match this substep's contact positions to nearby pads and the cube."""
    pos = con[..., 1:4]
    on_cube = (pos - c[:, None, :]).abs().amax(2) < 0.030
    left = on_cube & ((pos - a[:, None, :]).norm(dim=2) < 0.022)
    right = on_cube & ((pos - b[:, None, :]).norm(dim=2) < 0.022)
    return left, right


def _side_masks(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    con: torch.Tensor,
    candidates: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Pool live normal forces by pad, independently of contact slot order.

    The 17-channel adjoint output has no geom IDs. Route each contact to at
    most one side of the cube, excluding table contacts and normals transverse
    to the closing axis. Only the discrete assignment is outside autograd.
    """
    with torch.no_grad():
        axis = (a - b)[:, None, :]
        side = ((con[..., 1:4] - c[:, None, :]) * axis).sum(-1)
        normal = (con[..., 4:7] * axis).sum(-1).abs()
        lateral = (con[..., 3] > 0.002) & (normal > 0.5 * axis.norm(dim=-1))
        left, right = candidates
        masks = torch.stack(
            (left & lateral & (side > 0), right & lateral & (side < 0)), -1
        )
    return masks


def _pad_loads(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    con: torch.Tensor,
    candidates: tuple[torch.Tensor, torch.Tensor],
    *,
    masks: torch.Tensor | None = None,
    ordered: bool = False,
) -> torch.Tensor:
    """Keep the solver force path differentiable after discrete assignment."""
    if masks is None:
        masks = _side_masks(a, b, c, con, candidates)
    per_slot = torch.where(masks, con[..., 16:17], 0.0)
    if ordered:
        # Contact slots are allocated in parallel even with sorted constraints.
        per_slot = per_slot.sort(dim=1).values
    force = per_slot.sum(dim=1)
    # A bounded input to both reward paths. A 2 N load gives half response.
    return force / (force + 2.0)


@torch.no_grad()
def _lift_status(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    goal: torch.Tensor,
    next_state: torch.Tensor,
    con: torch.Tensor,
    held: torch.Tensor,
    candidates: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Require simultaneous contacts near both pads for each consecutive hold step."""
    lifted = c[:, 2] > 0.055
    reached = (c - goal).norm(dim=1) < 0.05
    near = ((a - c).norm(dim=1) < 0.044) & ((b - c).norm(dim=1) < 0.044)
    closed = next_state[:, 7:9].sum(1) < 0.055
    hit = con[..., 16] > 0.05
    contact = [(hit & pad).any(1) for pad in candidates]
    fingers = contact[0] & contact[1] & near & closed
    valid = lifted & reached & fingers
    held = torch.where(valid, held + 1, 0)
    return lifted, reached, fingers, held


class TableLift(DiffMuJoCoBaseEnv):
    """Grasp a free cube with physical fingers and hold it until the horizon."""

    use_end_contacts = True
    action_dim = 8
    obs_dim = 31 + 3 + 3 + 3 + 8 + 1
    nodes = 1
    bottom = 0.026
    contacts = 32
    panda_substeps = 8

    def _scene(self, robot: str) -> str:
        return build(robot)

    def _clear_table(self, state: torch.Tensor) -> torch.Tensor:
        return state[:, 11] > 0.055

    def __init__(
        self,
        robot: str,
        num_envs: int = 256,
        precision_mode: str = "fp32_refined",
        seed: int = 0,
        device: str = "cuda:0",
        curriculum_steps: int = 0,
        lift_reward: str = "precision",
    ) -> None:
        if lift_reward not in (*_PRECISION_REWARDS, "contact", "legacy"):
            raise ValueError(f"Unknown lift reward: {lift_reward}")
        self.lift_reward = lift_reward
        # Legacy models predict just the physical state. Keep time last in both layouts.
        self.wm_delta_dim = 31 if lift_reward == "legacy" else 33
        self.wm_state_dim = self.wm_delta_dim + 1
        self.robot = robot
        self.hz = 30 if robot == "panda" else 50
        sub = self.panda_substeps if robot == "panda" else 5
        super().__init__(
            xml=self._scene(robot),
            num_envs=num_envs,
            dt=1 / (sub * self.hz),
            control_substeps=sub,
            max_episode_steps=360 if robot == "panda" else 250,
            device=device,
            precision_mode=precision_mode,
            nconmax=self.contacts,
            enable_multiccd=False,
            njmax=5 * self.contacts,
            seed=seed,
        )
        ref = reference(robot, self.bottom)
        assert (self.nq, self.nv, self.nu) == (
            9 + 7 * self.nodes,
            9 + 6 * self.nodes,
            9,
        )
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
        self.goal = self.knots.new_tensor([*ref["xy"], 0.155])
        self.init = self.knots.new_tensor(
            ref["knots"][0][:7]
            + [0.038, 0.038]
            + ref["xy"]
            + [0.025, 1.0, 0.0, 0.0, 0.0]
            + [0.0] * 15,
        )
        self.center = self.knots[:, 7:].mean(0)
        self.scale = (self.knots[:, 7:] - self.center).abs().amax(0) + 0.06
        self.low = (self.knots[-1, 7:] - self.center) / self.scale
        self.high = (self.knots[0, 7:] - self.center) / self.scale
        self.ranges = torch.tensor(
            m.actuator_ctrlrange, device=device, dtype=torch.float32
        )
        self.held = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.opposed_held = torch.zeros_like(self.held)
        self._loads = self.init.new_zeros((num_envs, self.wm_delta_dim - 31))
        self.spread = 0.012
        self._current = None
        self.record_observation: Callable[[torch.Tensor, torch.Tensor], None] | None = (
            None
        )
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
        self._loads = (
            torch.zeros_like(self._loads)
            if reset_mask is None
            else torch.where(reset_mask[:, None], 0.0, self._loads)
        )
        self.opposed_held = (
            torch.zeros_like(self.opposed_held)
            if reset_mask is None
            else torch.where(reset_mask, 0, self.opposed_held)
        )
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
            self._loads,
            self.opposed_held,
        )

    def _restore_extra_checkpoint_tensors(self, extra):
        self.held = extra[0]
        self._reset_rng.set_state(extra[1].cpu())
        self.counts.copy_(extra[2])
        self.interactions = int(extra[3])
        self._loads = extra[4]
        self.opposed_held = extra[5]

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

    def _reward(self, prev, st, parts, act, pa, loads):
        a, b, c = parts
        dist = ((a + b) * 0.5 - c).norm(dim=1)
        error = (self.goal - c).norm(dim=1)
        progress = (self.goal - prev[:, 9:12]).norm(dim=1) - error
        close = torch.exp(-25 * dist)
        width = (a - b).norm(dim=1)
        if self.lift_reward == "legacy":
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

        if self.lift_reward in _PRECISION_REWARDS:
            offset = (a + b) * 0.5 - c
            approach = 2 * close + torch.exp(-800 * offset[:, :2].square().sum(1))
            # 8 N per side saturates the load response.
            u = (loads / 0.8).clamp(0, 1)
            grip = (u.square() * (3 - 2 * u)).prod(1)
            score = (1 - grip) * approach
            if self.lift_reward == "precision_geometry":
                # Learn to acquire the cube first. The clock is the global
                # interaction budget, never a target trajectory within a lift.
                weight = 1.0
                if self.curriculum_steps:
                    fraction = self.interactions / self.curriculum_steps
                    weight = min(1.0, max(0.0, 4 * fraction - 1))
                if weight > 0:
                    # Keep a pad-distance signal after load saturation. No
                    # proximity credit for hovering or a single loaded side.
                    radii = torch.stack(((a - c).norm(dim=1), (b - c).norm(dim=1)), 1)
                    proximity = torch.sigmoid((0.044 - radii) / 0.006).prod(1)
                    score = score + (2 * weight) * grip * proximity
            speed_sq = st[:, 25:28].square().sum(1)
            precise = torch.exp(-(error / 0.042).square())
            still = torch.exp(-speed_sq / 0.10**2)
            # Both the coarse and fine scales penalize horizontal drift,
            # undershoot and overshoot, including above the target height.
            transport = (
                3
                + 5 * torch.exp(-10 * error)
                + 12 * progress
                + 4 * precise
                + 3 * precise * still
            )
            return (
                score
                + grip * transport
                - 0.04 * (act - pa).square().sum(1)
                - 0.0003 * st[:, 16:23].square().sum(1)
            )

        # Provide gradients before first contact. Request an open approach,
        # then bring the pads together as their midpoint reaches the cube.
        aligned = torch.sigmoid((0.035 - dist) / 0.008)
        desired = 0.082 - 0.025 * aligned
        approach = 1.5 * close + torch.exp(-1200 * (width - desired).square()) * close

        # Only bilateral load earns transport or holding credit. Every control
        # step at the goal earns more when the free cube is moving slowly.
        bilateral = loads[:, 0] * loads[:, 1]
        height = ((c[:, 2] - 0.025) / 0.13).clamp(0, 1)
        speed_sq = st[:, 25:28].square().sum(1)
        hold = torch.exp(-(error / 0.05).square() - speed_sq / 0.15**2)
        return (
            approach
            + bilateral
            * (
                0.75
                + 4 * height
                + 3 * torch.exp(-18 * error)
                + 15 * progress
                + 3 * hold
            )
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
        if self.lift_reward in _PRECISION_REWARDS:
            # Out-of-place: the collector retains the raw sample for log-probs.
            action = action.clamp(-1, 1)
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
        if self.record_observation is not None:
            self.record_observation(obs.detach(), self._loads)
        return obs, r, end, tr, info

    def _reward_loads(self, parts, st, con, default):
        return default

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
        candidates = _pad_candidates(a, b, c, con_out)
        loads = self._loads
        masks = _side_masks(a, b, c, con_out, candidates)
        if self.lift_reward != "legacy":
            loads = _pad_loads(
                a,
                b,
                c,
                con_out,
                candidates,
                masks=masks,
                ordered=self.lift_reward in _PRECISION_REWARDS,
            )
            # Only the world-model supervision buffer is detached.
            self._loads = loads.detach()
        r = self._reward(
            prev_state,
            next_state,
            parts,
            action,
            prev_action,
            self._reward_loads(parts, next_state, con_out, loads),
        )
        lifted, reached, fingers, self.held = _lift_status(
            a, b, c, self.goal, next_state, con_out, self.held, candidates
        )
        if self.nodes > 1:
            lifted = self._clear_table(next_state)
            self.held = torch.where(lifted, self.held, 0)
        # Keep the historical metric intact. Audit its contact predicate
        # against distinct load-bearing contacts on opposite sides.
        sides = (masks & (con_out[..., 16:17] > 0.05)).any(1)
        delta = ((a + b) * 0.5 - c).detach()
        timeout = step_count >= self.max_episode_steps
        opposed = fingers & sides.all(1)
        self.opposed_held = torch.where(
            lifted & reached & opposed, self.opposed_held + 1, 0
        )
        proximity_success = timeout & (self.held >= self.hz // 2)
        opposed_success = timeout & (self.opposed_held >= self.hz // 2)
        info = dict(
            success=(
                opposed_success
                if self.lift_reward in _PRECISION_REWARDS
                else proximity_success
            ),
            proximity_success=proximity_success,
            opposed_success=opposed_success,
            lifted=lifted,
            near=fingers,
            left_loaded=sides[:, 0],
            right_loaded=sides[:, 1],
            opposed=opposed,
            aperture=next_state[:, 7:9].detach().sum(1),
            vertical=delta[:, 2],
            horizontal=delta[:, :2].norm(dim=1),
            goal_error=(self.goal - c.detach()).norm(dim=1),
            reached=reached,
            height=c[:, 2],
            finite=torch.isfinite(next_state).all(1),
        )
        return r, torch.zeros_like(timeout), timeout, info

    def extract_wm_state(self, x: torch.Tensor) -> torch.Tensor:
        """Append optional measured pad loads and the control clock."""
        return torch.cat((x, self._loads, self._step_count[:, None].float()), 1)

    def wm_targets(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Predict absolute bounded loads in precision mode to avoid integrated drift."""
        delta = y[:, :-1] - x[:, :-1]
        if self.lift_reward in _PRECISION_REWARDS:
            return torch.cat((delta[:, :31], y[:, 31:33]), 1)
        return delta

    def wm_fit_error(
        self, target: torch.Tensor, prediction: torch.Tensor, raw: torch.Tensor
    ) -> torch.Tensor:
        """Supervise unbounded load outputs even outside the integration clamp."""
        return torch.cat(
            (prediction[:, :31] - target[:, :31], raw[:, 31:33] - target[:, 31:33]), 1
        )

    def wm_integrate(self, x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """Normalize the free body's quaternion after integration."""
        z = x[:, :-1] + d
        loads = d[:, 31:] if self.lift_reward in _PRECISION_REWARDS else z[:, 31:]
        q = torch.nn.functional.normalize(z[:, 12:16], dim=1)
        return torch.cat(
            (z[:, :12], q, z[:, 16:31], loads.clamp(0, 1), x[:, -1:] + 1), 1
        )

    def wm_obs_and_reward(
        self, s: torch.Tensor, act: torch.Tensor, prev: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply the physical observation and reward to the world-model prediction."""
        xp, xm = self.fk.forward(y[:, :16])
        p = self._parts(y, xp, xm)
        return (
            self._observe(y[:, :31], p, act, y[:, -1]),
            self._reward(s[:, :31], y[:, :31], p, act, prev, y[:, 31:-1]),
            y[:, -1] >= self.max_episode_steps,
        )
