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

"""FORGE insertion with a free chamfered pin, physical pads and a 32-wall socket."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch
from torch import Tensor

from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.gym.utils.registration import register_env
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.lab.sim.objects import Robot

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffForgePinEnv"]

_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "assembly"
_JOINTS = tuple(f"joint{i}" for i in range(1, 8)) + ("pad_left", "pad_right")
_Memory = dict[str, Tensor]


def _contact_peaks(z: Tensor, distance: Tensor, force: Tensor) -> tuple[Tensor, Tensor]:
    """Reduce one 0.5 ms sample. Only loaded wall contacts count for penetration."""
    fixture = z <= 0.02505
    wall = (z > 0.001) & (z < 0.02505) & (force > 0.01)
    penetration = torch.where(wall, -distance, 0.0).amax(1).clamp_min(0) * 1e6
    load = torch.where(fixture, force, 0.0).sort(1).values.sum(1)
    return penetration, load


def _pin_status(
    depth: Tensor, error: Tensor, tilt: Tensor, grip: Tensor, peak: Tensor, held: Tensor
) -> Tensor:
    """Count uninterrupted valid control steps and reject earlier wall strikes."""
    valid = (
        (depth >= 0.024)
        & (depth <= 0.0251)
        & (error < 0.0025)
        & (tilt < 0.00872654)
        & grip
        & (peak <= 57.0)
    )
    return torch.where(valid, held + 1, 0)


@register_env("DiffForgePin-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffForgePinEnv(DifferentiableEnv):
    """Learn Cartesian insertion while respecting a per-episode 5–10 N limit.

    The policy commands a feed increment, two offsets and the pad opening.
    The free pin is held by friction alone. The base validator checks the last
    eight control steps. The safe score also checks every 2 kHz force sample.
    """

    _reference_folder = "diff_forge_pin"
    _obs_width = 44
    _supports_replay = True
    _interval_control = True

    @staticmethod
    def _component_seed(name: str, seed: int) -> int:
        return (
            seed
            if name == "differentiation"
            else DifferentiableEnv._component_seed(name, seed)
        )

    def _declare_robot(self, **kwargs: Any) -> Robot:
        cfg = self.cfg.robot
        if (
            not self._managed
            or self.cfg.differentiation.mode != "dynamics"
            or not isinstance(cfg, RobotCfg)
            or cfg.source is not None
            or cfg.urdf_cfg is not None
            or cfg.fpath
        ):
            raise ValueError(
                "The pin task requires managed dynamics and its packaged Panda arm."
            )
        cfg.fpath = str(_CONFIG / "diff_gear" / "arm.urdf")
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        self.active_joint_ids = list(range(self.robot.dof))
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, (self._obs_width,), dtype=np.float32
        )
        return self.robot

    def _setup_differentiation(self) -> None:
        view = self.dynamics_view
        self._arm_q = view.joint_qpos_indices(_JOINTS)
        self._arm_v = view.joint_dof_indices(_JOINTS)
        self._pin_q, self._pin_v, _ = view.free_joint_addresses()
        self._origin = view.world_origins()
        with np.load(
            _CONFIG / self._reference_folder / "reference.npz", allow_pickle=False
        ) as pack:
            arrays = {
                k: torch.as_tensor(pack[k], device=self.device, dtype=torch.float32)
                for k in pack.files
            }
        self._knots = arrays["knots"]
        self._initial = arrays["initial"]
        self._lateral = arrays["lateral"]
        self._lo, self._hi = arrays["limits"].unbind(1)
        self._goal = self._initial.new_tensor([0.47, 0.0, 0.025])
        self._scale = self._initial.new_tensor([1000.0, 1000.0, 40.0])
        self._force_scale = self._initial.new_tensor([1.0, 1.0, 3.0])

    def _initial_physical_state(
        self, ids: Tensor, rng: torch.Generator | None, base: FunctionalSolverState
    ) -> FunctionalSolverState:
        noise = (
            torch.rand((self.num_envs, 2), generator=rng, device=self.device) * 2 - 1
        )
        x = self.dynamics_view.empty_mujoco_state()
        arm = self._initial[:9].expand(self.num_envs, -1).clone()
        # Along the closing axis move the hand with the pin to avoid overlap.
        dy = noise[:, 1] * 0.0002
        arm[:, :7] += dy[:, None] * self._lateral[1]
        x[:, self._arm_q] = arm
        p = self._pin_q
        x[:, p : p + 3] = self._initial[9:12] + self._origin
        x[:, p] += noise[:, 0] * 0.0003
        x[:, p + 1] += dy
        x[:, p + 3] = 1.0
        return self._functional_state_from_mujoco(x)

    def _initial_task_state(self, ids: Tensor, rng: torch.Generator | None) -> _Memory:
        n = ids.numel()
        zero = self._initial.new_zeros(n)
        return dict(
            steps=torch.zeros_like(ids),
            held=torch.zeros_like(ids),
            feed=zero,
            load=zero,
            peak=zero,
            overloaded=zero.bool(),
            limit=5 + 5 * torch.rand(n, generator=rng, device=self.device),
            previous=self._initial.new_zeros(n, 4),
            target=self._initial.new_zeros(n, 9),
        )

    def _physical(self, state: FunctionalSolverState) -> Tensor:
        view = self.dynamics_view
        q, v = view.qpos(state), view.qvel(state)
        p, d = self._pin_q, self._pin_v
        return torch.cat(
            (
                q[:, self._arm_q],
                q[:, p : p + 3] - self._origin,
                q[:, p + 3 : p + 7],
                v[:, self._arm_v],
                v[:, d : d + 6],
            ),
            1,
        )

    def _observe(self, state: FunctionalSolverState, task: _Memory) -> Tensor:
        x = self._physical(state)
        return torch.cat(
            (
                x,
                task["feed"][:, None] / 26.6,
                task["previous"],
                task["steps"][:, None] / 150,
                (x[:, 9:12] - self._goal) * self._scale,
                x[:, 13:15] * 20,
                torch.stack((task["load"], task["limit"]), 1) / 10,
            ),
            1,
        )

    def _samples(self, state: FunctionalSolverState) -> tuple[Tensor, Tensor, Tensor]:
        c = self.dynamics_view.contacts(state)
        return c.pos - self._origin[:, None], c.dist, c.normal_force

    def _record(
        self, task: _Memory, position: Tensor, distance: Tensor, force: Tensor
    ) -> _Memory:
        with torch.no_grad():
            peak, load = _contact_peaks(position[..., 2], distance, force)
            return {
                **task,
                "peak": torch.maximum(task["peak"], peak),
                "load": torch.maximum(task["load"], load),
            }

    def _map_interval_action(
        self, state: FunctionalSolverState, action: Tensor, task: _Memory, interval: int
    ) -> tuple[_Memory, _Memory]:
        if interval == 0:
            a = action.clamp(-1, 1)
            feed = (task["feed"] + 0.45 * a[:, 2]).clamp(0, 26.6)
            u = feed * 10
            k = u.long().clamp(0, 265)
            ref = torch.lerp(self._knots[k], self._knots[k + 1], (u - k)[:, None])
            q = ref + 0.0006 * a[:, :2] @ self._lateral
            f = 0.00225 + 0.00075 * a[:, 3:4]
            target = torch.cat((q, f, f), 1).clamp(self._lo, self._hi)
            task = {
                **task,
                "feed": feed,
                "load": torch.zeros_like(feed),
                "target": target,
            }
        else:
            # The state at the start of interval i is the result of i-1.
            task = self._record(task, *self._samples(state))
        return {"target": task["target"]}, task

    def _evaluate_transition(
        self,
        previous: FunctionalSolverState,
        action: Tensor,
        successor: FunctionalSolverState,
        task: _Memory,
    ) -> tuple[Tensor, Tensor, Tensor, _Memory, dict[str, Any]]:
        pos, dist, force = self._samples(successor)
        task = self._record(task, pos, dist, force)
        x, z = self._physical(previous), self._physical(successor)
        a = action.clamp(-1, 1)
        height = pos[..., 2]
        dy = pos[..., 1] - z[:, 10:11]
        above = height > 0.02505
        left, right = above & (dy > 0.002), above & (dy < -0.002)
        both = (left & (force > 0.01)).any(1) & (right & (force > 0.01)).any(1)
        wall = (height > 0.001) & (height < 0.02505)
        mask = torch.stack((left, right, wall), 2)
        loads = torch.where(mask, force[..., None], 0.0).sort(dim=1).values.sum(1)
        support = loads / (loads + self._force_scale)
        grip = support[:, 0] * support[:, 1]
        error = (z[:, 9:11] - self._goal[:2]).norm(dim=1)
        tilt = z[:, 13:15].norm(dim=1)
        depth = 0.05 - z[:, 11]
        held = _pin_status(depth, error, tilt, both, task["peak"], task["held"])
        tick = task["steps"] + 1
        done = tick >= self.max_episode_steps
        overloaded = task["overloaded"] | (task["load"] > task["limit"])
        coverage = done & (held >= 8)
        info = dict(
            coverage=coverage,
            overloaded=overloaded,
            success=coverage & ~overloaded,
            load_n=task["load"],
            limit_n=task["limit"],
            peak_um=task["peak"],
            depth=depth.detach(),
            error_mm=error.detach() * 1000,
            near=both,
        )
        # Track the detached interval maximum, but keep the final sample differentiable.
        end = torch.where(height <= 0.02505, force, 0.0).sort(1).values.sum(1)
        overload = (task["load"] - task["limit"]).relu() + (end - task["limit"]).relu()
        xy = torch.exp(-2000 * error)
        hold = torch.exp(-800 * (z[:, 7:9] - 0.003993).abs().sum(1))
        seat = xy * torch.exp(-(depth * 1000 - 25).abs())
        progress = (x[:, 11] - z[:, 11]) * 1000
        reward = (
            2 * xy
            + 1.5 * hold
            + 1.5 * torch.exp(-80 * tilt)
            + 5 * (depth / 0.025).clamp(-0.15, 1) * xy
            + 6 * seat * hold
            + 2 * progress.clamp(-1, 1) * xy
            - 0.08 * (a - task["previous"]).square().sum(1)
            - 0.03 * a[:, :2].square().sum(1)
            + (0.35 + 1.5 * seat) * grip
            - 0.40 * support[:, 2]
            - 0.1 * overload
        )
        return (
            reward,
            torch.zeros_like(done),
            done,
            {
                **task,
                "steps": tick,
                "held": held,
                "overloaded": overloaded,
                "previous": a,
            },
            info,
        )
