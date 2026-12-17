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

"""Create suite environments with the task's original MuJoCo model and timing."""

from __future__ import annotations

from typing import Any
from pathlib import Path

import gymnasium as gym
import mujoco
import mujoco_warp as mjw
import newton
import numpy as np
import torch
from torch import Tensor
import warp as wp

from dexsim.engine.newton_physics import DexUniSolverCfg
from dexsim.engine.newton_physics._pure_mujoco_forest_gpu import (
    PureMuJoCoForestGPUAdjoint,
)
from dexsim.engine.newton_physics.newton_backend import _build_solver

from ..core.base_env import DiffMuJoCoBaseEnv, make_adjoint_config
from ..core.fk import BatchedMuJoCoFK

__all__: list[str] = []

_ASSETS = Path(__file__).with_name("models")


def _rot(q: Tensor) -> Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        1,
    ).view(-1, 3, 3)


class _Coordinates:
    """These tasks consume generalized coordinates and need no link transforms."""

    @staticmethod
    def forward(qpos: Tensor) -> tuple[Tensor, Tensor]:
        return qpos[:, :0], qpos[:, :0]


class _ModelEnv(DiffMuJoCoBaseEnv):
    """Bind the supplied dynamics to the same rollout and checkpoint interfaces."""

    def _bind(
        self,
        xml: str,
        n: int,
        precision: str,
        seed: int,
        *,
        dt: float,
        repeat: int,
        limit: int,
        ncon: int = 32,
        nj: int = 256,
        ground: bool = False,
        self_collision: bool = False,
        model: mujoco.MjModel | None = None,
        kinematics: bool = False,
        iterations: int = 50,
    ) -> None:
        # Use complete blocks of 16 constraint rows for both solver allocations.
        nj = ((nj + 15) // 16) * 16
        wp.init()
        self.device = torch.device("cuda:0")
        self.num_envs = n
        self.dt = dt
        self.control_substeps = repeat
        self.max_episode_steps = limit
        self._seed = seed
        self.graph_capture_mode = False
        self.precision_mode = precision
        self._rng = torch.Generator(device=self.device).manual_seed(seed)
        src = newton.ModelBuilder()
        src.add_mjcf(
            xml, enable_self_collisions=self_collision, parse_mujoco_options=False
        )
        batch = newton.ModelBuilder()
        batch.replicate(src, n)
        if ground:
            batch.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=1.0))
        descriptor = batch.finalize(device="cuda:0")
        cfg = DexUniSolverCfg(
            mujoco_joints=tuple(range(batch.joint_count)),
            request_body_acceleration=False,
            mujoco_options=dict(
                integrator="implicitfast",
                iterations=iterations,
                tolerance=1e-10,
                njmax=nj,
                nconmax=ncon,
            ),
        )
        self.solver = _build_solver(descriptor, cfg, builder=batch)
        inner = self.solver.mujoco_solver
        if model is not None:
            # Preserve the source compiler's body inertia, contact parameters and actuators.
            model.opt.timestep = dt
            inner.mj_model = model
            inner.mjw_model = mjw.put_model(model)
            inner.mjw_data = mjw.make_data(model, nworld=n, nconmax=ncon, njmax=nj)
        m = self.mj_model = inner.mj_model
        m.opt.timestep = dt
        self.nq, self.nv, self.nu, self.nb_mov = m.nq, m.nv, m.nu, m.nbody - 1
        self.adjoint_cfg = make_adjoint_config(precision)
        self.adjoint = PureMuJoCoForestGPUAdjoint(
            self.solver, dt, config=self.adjoint_cfg
        )
        self.fk = BatchedMuJoCoFK(m, self.device) if kinematics else _Coordinates()
        self._phys_state = torch.zeros((n, m.nq + m.nv), device=self.device)
        self._step_count = torch.zeros(n, dtype=torch.long, device=self.device)
        self._prev_action = self._phys_state.new_zeros((n, self.action_dim))
        self._last_con_out = self._phys_state.new_zeros(
            (n, self.adjoint.max_contacts, 17)
        )
        self._initial = self._phys_state.clone()
        self._initial[:, : m.nq] = self._initial.new_tensor(m.qpos0)
        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.single_action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(self.action_dim,), dtype=np.float32
        )

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> Tensor:
        return self._initial.clone()

    def _action_to_ctrl(self, action: Tensor) -> None:
        self._held = action

    def _draw_generator(
        self, generator: torch.Generator | None
    ) -> torch.Generator | None:
        if generator is not None:
            self._rng.manual_seed(generator.initial_seed())
        return None if self.graph_capture_mode else self._rng


class _IntervalEnv(_ModelEnv):
    """Integrate an interval whose actuator targets or integration stages vary within a control step."""

    def _advance(self, x: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        raise NotImplementedError

    def step(
        self, action: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Any]]:
        """Step every world and preserve its terminal state before selective reset.

        Args:
            action: One control command per world.

        Returns:
            Observation, reward, termination, truncation and terminal metrics.
        """
        prev = self._phys_state
        state, contacts = self._advance(prev, action)
        count = self._step_count + 1
        pos, rot = self.fk.forward(state[:, : self.nq])
        obs = self._compute_obs(state, pos, rot, contacts)
        reward, term, trunc, info = self._compute_reward_and_done(
            prev_state=prev,
            next_state=state,
            xpos=pos,
            xmat=rot,
            action=action,
            prev_action=self._prev_action,
            con_out=contacts,
            step_count=count,
        )
        trunc = trunc | ((count >= self.max_episode_steps) & ~term)
        done = term | trunc
        info["terminal_observation"] = obs
        info["terminal_observation_mask"] = trunc & ~term
        if not self.graph_capture_mode:
            info["contact_impulse"] = torch.quantile(
                contacts[:, :, 16].detach().abs().sum(-1), 0.95
            )
        fresh = self._sample_initial_state(self.num_envs).detach()
        self._reset_task_buffers(done)
        self._phys_state = torch.where(done[:, None], fresh, state)
        self._prev_action = torch.where(done[:, None], 0.0, action)
        self._step_count = torch.where(done, 0, count)
        self._last_con_out = torch.where(done[:, None, None], 0.0, contacts)
        p0, r0 = self.fk.forward(fresh[:, : self.nq])
        first = self._compute_obs(fresh, p0, r0, torch.zeros_like(contacts)).detach()
        return torch.where(done[:, None], first, obs), reward, term, trunc, info
