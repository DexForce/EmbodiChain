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

"""Functional, joint-controlled lifts with a single free object."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch
from torch import Tensor

from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.lab.sim.objects import Robot
from embodichain.utils.math import quat_apply, quat_apply_inverse

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["JointLiftEnv", "TableLiftEnv"]

_CONFIGS = (
    Path(__file__).resolve().parent.parent / "configs" / "free_object_manipulation"
)


class JointLiftEnv(DifferentiableEnv):
    """Common URDF binding and named coordinates for a seven-axis lift arm."""

    _supports_replay = True
    _model: str
    _observation_dim: int
    _action_limit = 1.0
    _joints = tuple(f"joint{i}" for i in range(1, 8)) + (
        "pad_slider1",
        "pad_slider2",
    )

    def _declare_robot(self, **kwargs: Any) -> Robot:
        cfg = self.cfg.robot
        if not isinstance(cfg, RobotCfg) or cfg.fpath or cfg.source or cfg.urdf_cfg:
            raise ValueError("The lift task supplies its own arm URDF.")
        cfg.fpath = str(_CONFIGS / self._model)
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        self.active_joint_ids = list(range(self.robot.dof))
        self.single_action_space = gym.spaces.Box(
            -self._action_limit, self._action_limit, shape=(8,), dtype=np.float32
        )
        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(self._observation_dim,), dtype=np.float32
        )
        return self.robot

    def _setup_differentiation(self) -> None:
        view = self.dynamics_view
        self._origins = view.world_origins()
        self._q = view.joint_qpos_indices(self._joints)
        self._v = view.joint_dof_indices(self._joints)
        self._object_q, self._object_v, _ = view.free_joint_addresses()
        self._evaluation = bool(
            (self.cfg.extensions or {}).get("lift", {}).get("evaluation", False)
        )

    @contextmanager
    def evaluation_mode(self) -> Iterator[None]:
        """Use ordinary resets and the original evaluation weights."""
        previous = self._evaluation
        try:
            self._evaluation = True
            yield
        finally:
            self._evaluation = previous

    @staticmethod
    def _component_seed(name: str, seed: int) -> int:
        # Preserve the benchmark's supplied seed for the initial physical batch.
        return (
            seed
            if name == "differentiation"
            else DifferentiableEnv._component_seed(name, seed)
        )

    def _set_seed(self, seed: int) -> int:
        # Only an explicit, seeded training reset restarts the curriculum.
        # Selective and automatic row resets never reseed the Gym host.
        seed = super()._set_seed(seed)
        if getattr(self, "_started", False) and not self._evaluation:
            self._task_state["training_ticks"] = torch.zeros_like(
                self._task_state["training_ticks"]
            )
        return seed

    def _reset_state(self, q: Tensor, object_pos: Tensor) -> FunctionalSolverState:
        x = self.dynamics_view.empty_mujoco_state()
        x[:, self._q] = q
        start = self._object_q
        x[:, start : start + 3] = object_pos + self._origins
        x[:, start + 3] = 1.0  # MuJoCo free-joint quaternion is scalar first.
        return self._functional_state_from_mujoco(x)

    def _object_position(self, state: FunctionalSolverState) -> Tensor:
        start = self._object_q
        return self.dynamics_view.qpos(state)[:, start : start + 3] - self._origins

    def _training_ticks(self) -> Tensor:
        # Keep the global training clock in checkpointed task memory. Auto-resets
        # start a new episode without restarting the interaction curriculum.
        if self._started:
            return self._task_state["training_ticks"]
        return torch.zeros(self.num_envs, dtype=torch.long, device=self.device)


def _pad_contacts(
    left: Tensor, right: Tensor, obj: Tensor, pos: Tensor, normal: Tensor, force: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Return differentiable side loads and the historical two contact tests."""
    with torch.no_grad():
        relative = pos - obj[:, None]
        on_object = relative.abs().amax(-1) < 0.030
        candidates = (
            torch.stack(
                (
                    (pos - left[:, None]).norm(dim=-1) < 0.022,
                    (pos - right[:, None]).norm(dim=-1) < 0.022,
                ),
                -1,
            )
            & on_object[..., None]
        )
        axis = (left - right)[:, None]
        side = (relative * axis).sum(-1)
        lateral = (normal * axis).sum(-1).abs() > 0.5 * axis.norm(dim=-1)
        masks = candidates & (lateral & (pos[..., 2] > 0.002))[..., None]
        masks = masks & torch.stack((side > 0, side < 0), -1)
        active = force[..., None] > 0.05
        nearby = (candidates & active).any(1).all(1)
        loaded = (masks & active).any(1)
    # Sort before reduction so that contact slot allocation does not change
    # roundoff. Only slot membership is discrete; the force VJP stays live.
    total = torch.where(masks, force[..., None], 0.0).sort(dim=1).values.sum(1)
    return total / (total + 2.0), nearby, loaded


class TableLiftEnv(JointLiftEnv):
    """Carry an object with opposed pad contact through the last half second."""

    _observation_dim = 49
    _home: tuple[float, ...]
    _starts: tuple[tuple[float, ...], ...]
    _center: tuple[float, ...]
    _scale: tuple[float, ...]
    _pad_offset: tuple[float, float, float]
    _pad_half: float
    _spread: float
    _hold_steps: int
    _shift_z: float = 0.0

    def _setup_differentiation(self) -> None:
        super()._setup_differentiation()
        view = self.dynamics_view
        self._pads = view.body_local_indices(("left_finger", "right_finger"))
        self._limits = view.position_actuator_limits(self._joints)
        obj = self.cfg.rigid_object[0]
        self._start = torch.tensor(
            obj.init_pos, device=self.device, dtype=torch.float32
        )
        self._goal = self._start.clone()
        self._goal[2] = 0.155
        self._extent = self._start.new_tensor(obj.shape.size) * 0.5
        self._shift = self._start.new_tensor((0.0, 0.0, self._shift_z))
        self._offset = self._start.new_tensor(self._pad_offset)
        self._initial = self._start.new_tensor((*self._home, 0.038, 0.038))
        self._near_starts = self._start.new_tensor(self._starts)
        self._bias = self._start.new_tensor((*self._center, 0.022, 0.022))
        self._gain = self._start.new_tensor((*self._scale, 0.019, 0.019))
        self._budget = int(
            (self.cfg.extensions or {}).get("lift", {}).get("curriculum_steps", 0)
        )

    def _initial_physical_state(
        self, ids: Tensor, rng: torch.Generator | None, base: FunctionalSolverState
    ) -> FunctionalSolverState:
        u = torch.rand((self.num_envs, 2), generator=rng, device=self.device)
        position = self._start.expand(self.num_envs, -1).clone()
        position[:, :2] += (2.0 * u - 1.0) * self._spread
        q = self._initial.expand(self.num_envs, -1)
        if self._budget and not self._evaluation:
            stage = (
                5 * self._training_ticks() * self.num_envs // self._budget
            ).clamp_max(3)
            draw = torch.rand((self.num_envs, 2), generator=rng, device=self.device)
            use_low = draw[:, 0] < (3 - stage) * 0.25
            arm = self._near_starts[(draw[:, 1] * 3).long()]
            q = torch.cat((torch.where(use_low[:, None], arm, q[:, :7]), q[:, 7:]), -1)
        return self._reset_state(q, position)

    def _initial_task_state(
        self, ids: Tensor, rng: torch.Generator | None
    ) -> dict[str, Tensor]:
        ticks = self._training_ticks()[ids]
        return dict(
            training_ticks=ticks,
            steps=torch.zeros_like(ticks),
            held=torch.zeros_like(ticks),
            opposed_held=torch.zeros_like(ticks),
            prev_action=self._start.new_zeros((ids.numel(), 8)),
        )

    def _map_action(
        self, state: FunctionalSolverState, action: Tensor
    ) -> dict[str, Tensor]:
        a = action.clamp(-1.0, 1.0)
        target = self._bias + self._gain * torch.cat((a, a[:, 7:8]), dim=1)
        return {"target": target.clamp(*self._limits)}

    def _parts(self, state: FunctionalSolverState) -> tuple[Tensor, Tensor, Tensor]:
        p, q = self.dynamics_view.body_poses(state, self._pads, origin=self._origins)
        pads = p + quat_apply(q, self._offset.expand_as(p))
        return pads[:, 0], pads[:, 1], self._object_position(state)

    def _observe(self, state: FunctionalSolverState, task: dict[str, Tensor]) -> Tensor:
        view = self.dynamics_view
        q, v = view.qpos(state), view.qvel(state)
        oq, ov = self._object_q, self._object_v
        left, right, obj = self._parts(state)
        return torch.cat(
            (
                q[:, self._q],
                obj,
                q[:, oq + 3 : oq + 7],
                v[:, self._v],
                v[:, ov : ov + 6],
                left - obj,
                right - obj,
                self._goal - obj,
                task["prev_action"],
                task["steps"][:, None] / self.max_episode_steps,
            ),
            dim=1,
        )

    def _reward(
        self,
        old: Tensor,
        obj: Tensor,
        quat: Tensor,
        left: Tensor,
        right: Tensor,
        velocity: Tensor,
        action_delta: Tensor,
        loads: Tensor,
    ) -> Tensor:
        axis = torch.nn.functional.normalize(left - right, dim=1)
        # The plate uses a normalized rotation for its projected support.
        # Its accessible contact patch is at the bottom of each pad.
        if self._shift_z:
            quat = torch.nn.functional.normalize(quat, dim=1)
        local = quat_apply_inverse(torch.cat((quat[:, 1:], quat[:, :1]), -1), axis)
        if self._shift_z:
            radius = (local.abs() * self._extent).sum(1) + self._pad_half
            left, right = left - self._shift, right - self._shift
            axis = torch.nn.functional.normalize(left - right, dim=1)
        else:
            radius = local.abs().sum(1) * self._extent[0] + self._pad_half
        offset = axis * radius[:, None]
        gaps = torch.stack((left - obj - offset, right - obj + offset), 1)
        pair = (gaps.square().sum(2).mean(1) + 1e-8).sqrt()
        center = (left + right) * 0.5 - obj
        shortfall = (radius - 0.5 * (left - right).norm(dim=1)).relu()
        over = torch.sigmoid((center[:, 2] - 0.018) / 0.006)
        approach = (
            2 * torch.exp(-18 * pair)
            + 1.5 * torch.exp(-65 * pair)
            - 1.5 * over * torch.tanh(shortfall / 0.012)
        )
        error = (self._goal - obj).norm(dim=1)
        advance = (self._goal - old).norm(dim=1) - error
        height = ((obj[:, 2] - self._start[2]) / (0.155 - self._start[2])).clamp(0, 1)
        precise = torch.exp(-(error / 0.042).square())
        v = self._object_v
        still = torch.exp(-velocity[:, v : v + 3].square().sum(1) / 0.01)
        slip = (center.square().sum(1) / 0.030**2).clamp(max=2.0)
        carry = (
            height * (3.0 + 2.0 * torch.exp(-32 * pair))
            + 4 * torch.exp(-10 * error)
            + precise * (5.0 + 3.0 * still)
        )
        return (
            approach
            + loads[:, 0] * loads[:, 1] * (0.6 + carry + 30.0 * advance - 0.3 * slip)
            - 0.04 * action_delta.square().sum(1)
            - 0.0003 * velocity[:, self._v[:7]].square().sum(1)
        )

    def _evaluate_transition(
        self,
        previous: FunctionalSolverState,
        action: Tensor,
        successor: FunctionalSolverState,
        task: dict[str, Tensor],
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor], dict[str, Any]]:
        view = self.dynamics_view
        left, right, obj = self._parts(successor)
        con = view.contacts(successor)
        loads, nearby, loaded = _pad_contacts(
            left,
            right,
            obj,
            con.pos.detach() - self._origins[:, None],
            con.normal,
            con.normal_force,
        )
        q, v = view.qpos(successor), view.qvel(successor)
        a = action.clamp(-1.0, 1.0)
        reward = self._reward(
            self._object_position(previous),
            obj,
            q[:, self._object_q + 3 : self._object_q + 7],
            left,
            right,
            v,
            a - task["prev_action"],
            loads,
        )
        steps = task["steps"] + 1
        timeout = steps >= self.max_episode_steps
        with torch.no_grad():
            aperture = q[:, self._q[7:]].sum(1)
            near = ((left - obj).norm(dim=1) < 0.044) & (
                (right - obj).norm(dim=1) < 0.044
            )
            fingers = nearby & near & (aperture < 0.055)
            opposed = fingers & loaded.all(1)
            error = (obj - self._goal).norm(dim=1)
            lifted, reached = obj[:, 2] > 0.055, error < 0.05
            valid = lifted & reached & fingers
            opposed_lift = lifted & reached & opposed
            held = torch.where(valid, task["held"] + 1, 0)
            opposed_held = torch.where(opposed_lift, task["opposed_held"] + 1, 0)
            success = timeout & (opposed_held >= self._hold_steps)
            delta = 0.5 * (left + right) - obj
            info = dict(
                success=success,
                opposed_success=success,
                opposed_lift=opposed_lift,
                proximity_success=timeout & (held >= self._hold_steps),
                lifted=lifted,
                reached=reached,
                near=fingers,
                opposed=opposed,
                left_loaded=loaded[:, 0],
                right_loaded=loaded[:, 1],
                aperture=aperture,
                horizontal=delta[:, :2].norm(dim=1),
                vertical=delta[:, 2],
                goal_error=error,
                height=obj[:, 2].detach(),
                finite=torch.isfinite(view.mujoco_state(successor)).all(1),
            )
        new_task = dict(
            training_ticks=task["training_ticks"] + int(not self._evaluation),
            steps=steps,
            held=held,
            opposed_held=opposed_held,
            prev_action=a,
        )
        return reward, torch.zeros_like(timeout), timeout, new_task, info
