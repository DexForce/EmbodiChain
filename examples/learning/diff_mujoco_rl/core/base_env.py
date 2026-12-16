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

"""Differentiable MuJoCo RL base environment implementing PR #1378 & PPO contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import gymnasium as gym
from embodichain.lab.differentiation import DifferentiationSpec
import mujoco
import numpy as np
import torch

from .fk import BatchedMuJoCoFK

if TYPE_CHECKING:
    from dexsim.engine.newton_physics._pure_mujoco_forest_gpu import (
        PureMuJoCoForestGPUConfig,
    )


def build_pure_mujoco_solver(
    xml: str,
    *,
    worlds: int,
    dt: float = 0.005,
    nconmax: int = 32,
    njmax: int = 128,
    device: str = "cuda:0",
    solver_iterations: int = 60,
    enable_multiccd: bool | None = None,
    dense_contacts: bool = False,
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
) -> Any:
    """Build a DexUni pure_mujoco GPU solver from an MJCF XML string."""
    import newton
    import warp as wp
    from dexsim.engine.newton_physics import DexUniSolverCfg
    from dexsim.engine.newton_physics.newton_backend import _build_solver

    wp.init()
    builder = newton.ModelBuilder(gravity=gravity)
    builder.add_mjcf(xml)
    if worlds > 1:
        batch = newton.ModelBuilder(gravity=gravity)
        batch.replicate(builder, copy_count=worlds)
        builder = batch
    model = builder.finalize(device=device)
    solver = _build_solver(
        model,
        DexUniSolverCfg(
            mujoco_joints=tuple(range(builder.joint_count)),
            request_body_acceleration=False,
            mujoco_options={
                "solver": "newton",
                "integrator": "implicitfast",
                "iterations": int(solver_iterations),
                "tolerance": 1e-10,
                "use_mujoco_contacts": True,
                **({"jacobian": "dense"} if dense_contacts else {}),
                **(
                    {"enable_multiccd": enable_multiccd}
                    if enable_multiccd is not None
                    else {}
                ),
                "update_data_interval": 1,
                "nconmax": int(nconmax),
                "njmax": int(njmax),
            },
        ),
        builder=builder,
    )
    solver.mujoco_solver.mj_model.opt.timestep = float(dt)
    return solver


def make_adjoint_config(
    precision_mode: str = "fp32_refined",
) -> PureMuJoCoForestGPUConfig:
    """Create RL-tuned PureMuJoCoForestGPUConfig."""
    from dexsim.engine.newton_physics._pure_mujoco_forest_gpu import (
        PureMuJoCoForestGPUConfig,
    )

    if precision_mode == "fp32":
        return PureMuJoCoForestGPUConfig.nabla_like(check_residual=False)
    if precision_mode == "fp32_refined":
        return PureMuJoCoForestGPUConfig.experimental_refined(check_residual=False)
    if precision_mode == "mixed":
        return PureMuJoCoForestGPUConfig.experimental_mixed(check_residual=False)
    if precision_mode == "fp64":
        return PureMuJoCoForestGPUConfig.high_precision(check_residual=False)
    raise ValueError(f"Unknown precision_mode: {precision_mode!r}")


class DiffMuJoCoBaseEnv(ABC):
    """Base vectorized environment backed by PureMuJoCoForestGPUAdjoint.

    Simultaneously satisfies:
    - ``DifferentiableEnvProtocol`` (for APG / APGActorCritic / SHAC / AHAC)
    - ``CheckpointedDifferentiableEnvProtocol`` (PR #1378 Checkpointed BPTT)
    - Same-source no-grad execution for ``SyncCollector`` + ``PPO``
    """

    # Use instantaneous contacts for grasp scoring. Observations keep substep averages.
    use_end_contacts = False
    dense_contacts = False

    def __init__(
        self,
        *,
        xml: str,
        num_envs: int,
        dt: float = 0.005,
        control_substeps: int = 2,
        max_episode_steps: int = 128,
        nconmax: int = 32,
        njmax: int = 128,
        precision_mode: str = "fp32_refined",
        device: str | torch.device = "cuda:0",
        solver_iterations: int = 60,
        gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
        seed: int = 0,
        enable_multiccd: bool | None = None,
    ) -> None:
        from dexsim.engine.newton_physics._pure_mujoco_forest_gpu import (
            PureMuJoCoForestGPUAdjoint,
        )

        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.dt = float(dt)
        self.control_substeps = int(control_substeps)
        self.max_episode_steps = int(max_episode_steps)
        self.precision_mode = str(precision_mode)
        self._seed = int(seed)
        self.graph_capture_mode: bool = False
        self.validity_trace: list[torch.Tensor] | None = None

        self.solver = build_pure_mujoco_solver(
            xml,
            worlds=self.num_envs,
            dt=self.dt,
            nconmax=nconmax,
            njmax=njmax,
            device=str(self.device),
            solver_iterations=solver_iterations,
            gravity=gravity,
            enable_multiccd=enable_multiccd,
            dense_contacts=self.dense_contacts,
        )
        self.mj_model: mujoco.MjModel = self.solver.mujoco_solver.mj_model
        self.nq = int(self.mj_model.nq)
        self.nv = int(self.mj_model.nv)
        self.nu = int(self.mj_model.nu)
        self.nb_mov = int(self.mj_model.nbody - 1)
        self.adjoint_cfg = make_adjoint_config(precision_mode)
        self.adjoint = PureMuJoCoForestGPUAdjoint(
            self.solver, self.dt, config=self.adjoint_cfg
        )
        self.fk = BatchedMuJoCoFK(self.mj_model, self.device)

        self._phys_state = torch.zeros(
            (self.num_envs, self.nq + self.nv), dtype=torch.float32, device=self.device
        )
        self._step_count = torch.zeros(
            self.num_envs, dtype=torch.int64, device=self.device
        )
        self._prev_action = torch.zeros(
            (self.num_envs, self.action_dim), dtype=torch.float32, device=self.device
        )
        self._last_con_out = torch.zeros(
            (self.num_envs, self.adjoint.max_contacts, 17),
            dtype=torch.float32,
            device=self.device,
        )

        self.single_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.single_action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32
        )

    @property
    def differentiation_spec(self) -> DifferentiationSpec:
        """Declare same-step differentiable MuJoCo dynamics semantics for PR #1378."""
        return DifferentiationSpec(
            mode="dynamics",
            lifecycle="same_step",
            step_dt=float(self.dt * self.control_substeps),
            recurrent_grad=True,
            terminal_batch=True,
            checkpoint_replay=True,
            physics_params=False,
        )

    @property
    @abstractmethod
    def obs_dim(self) -> int: ...

    @property
    @abstractmethod
    def action_dim(self) -> int: ...

    @abstractmethod
    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Return detached initial physical states `(count, nq + nv)`."""
        ...

    @abstractmethod
    def _action_to_ctrl(self, action: torch.Tensor) -> torch.Tensor:
        """Map normalized policy action `(B, action_dim)` -> MuJoCo ctrl `(B, nu)`."""
        ...

    def _step_wrench(self, phys_state: torch.Tensor) -> torch.Tensor | None:
        """Optional external wrench `(B, nb_mov, 6)` applied each substep."""
        del phys_state
        return None

    def _step_params(self) -> Mapping[str, torch.Tensor] | None:
        """Optional differentiable physics parameters dict passed to adjoint.step."""
        return None

    @abstractmethod
    def _compute_obs(
        self,
        phys_state: torch.Tensor,
        xpos: torch.Tensor,
        xmat: torch.Tensor,
        con_out: torch.Tensor,
    ) -> torch.Tensor:
        """Compute differentiable observation `(B, obs_dim)`."""
        ...

    @abstractmethod
    def _compute_reward_and_done(
        self,
        prev_state: torch.Tensor,
        next_state: torch.Tensor,
        xpos: torch.Tensor,
        xmat: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        con_out: torch.Tensor,
        step_count: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Return `(reward, terminated, truncated, metrics_dict)`."""
        ...

    def _reset_task_buffers(self, reset_mask: torch.Tensor | None) -> None:
        """Override if the task keeps extra per-env state (e.g. target poses)."""
        del reset_mask

    def _extra_checkpoint_tensors(self) -> tuple[torch.Tensor, ...]:
        """Override to include extra differentiable task state tensors in checkpointing."""
        return ()

    def _restore_extra_checkpoint_tensors(
        self, extra: tuple[torch.Tensor, ...]
    ) -> None:
        del extra

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del options
        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))
        self._phys_state = self._sample_initial_state(self.num_envs, gen).detach()
        self._step_count.zero_()
        self._prev_action = torch.zeros(
            (self.num_envs, self.action_dim), dtype=torch.float32, device=self.device
        )
        self._last_con_out.zero_()
        self._reset_task_buffers(None)
        xpos, xmat = self.fk.forward(self._phys_state[:, : self.nq])
        obs = self._compute_obs(self._phys_state, xpos, xmat, self._last_con_out)
        return obs, {}

    def step(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        action = action.to(device=self.device, dtype=torch.float32)
        prev_state = self._phys_state
        ctrl = self._action_to_ctrl(action)
        params = self._step_params()

        st = prev_state
        con_accum = None
        for _ in range(self.control_substeps):
            wrench = self._step_wrench(st)
            st, con_out = self.adjoint.step(st, ctrl, wrench, params=params)
            if self.validity_trace is not None:
                self.validity_trace.append(self.adjoint.last_adjoint_valid)
            con_accum = con_out if con_accum is None else (con_accum + con_out)
        assert con_accum is not None
        con_avg = con_accum / float(self.control_substeps)

        next_step_count = self._step_count + 1
        xpos, xmat = self.fk.forward(st[:, : self.nq])
        pre_reset_obs = self._compute_obs(st, xpos, xmat, con_avg)
        reward, terminated, truncated, task_metrics = self._compute_reward_and_done(
            prev_state=prev_state,
            next_state=st,
            xpos=xpos,
            xmat=xmat,
            action=action,
            prev_action=self._prev_action,
            # Keep the native contact VJP live for force-based rewards.
            con_out=con_out if self.use_end_contacts else con_avg,
            step_count=next_step_count,
        )
        truncated = truncated | (next_step_count >= self.max_episode_steps)
        done = terminated | truncated

        info: dict[str, Any] = {
            "terminal_observation": pre_reset_obs,
            **task_metrics,
        }
        if not self.graph_capture_mode:
            # Batch p95 contact normal force for AHAC online event cutting (avoids single-env outlier cuts).
            con_fn_per_env = con_avg[:, :, 16].abs().sum(dim=-1)
            info["contact_impulse"] = torch.quantile(con_fn_per_env.detach(), 0.95)

        # Graph-safe per-env auto-reset: done envs get fresh detached states while
        # surviving envs retain their intact autograd graph.
        if self.graph_capture_mode or bool(done.any()):
            fresh_st = self._sample_initial_state(self.num_envs).detach()
            done_f = done.unsqueeze(-1)
            next_st_live = torch.where(done_f, fresh_st, st)
            next_prev_act = torch.where(done_f, torch.zeros_like(action), action)
            next_con_live = torch.where(
                done[:, None, None], torch.zeros_like(con_avg), con_avg
            )
            self._step_count = torch.where(
                done, torch.zeros_like(next_step_count), next_step_count
            )
            self._reset_task_buffers(done)
            xpos_r, xmat_r = self.fk.forward(fresh_st[:, : self.nq])
            fresh_obs = self._compute_obs(
                fresh_st, xpos_r, xmat_r, torch.zeros_like(con_avg)
            ).detach()
            obs = torch.where(done_f, fresh_obs, pre_reset_obs)
        else:
            next_st_live = st
            next_prev_act = action
            next_con_live = con_avg
            self._step_count = next_step_count
            obs = pre_reset_obs

        self._phys_state = next_st_live
        self._prev_action = next_prev_act
        self._last_con_out = next_con_live
        return obs, reward, terminated, truncated, info

    def detach_state(self) -> torch.Tensor:
        self._phys_state = self._phys_state.detach()
        self._prev_action = self._prev_action.detach()
        self._last_con_out = self._last_con_out.detach()
        xpos, xmat = self.fk.forward(self._phys_state[:, : self.nq])
        return self._compute_obs(self._phys_state, xpos, xmat, self._last_con_out)

    # -- CheckpointedDifferentiableEnvProtocol (PR #1378) -- #
    def capture_checkpoint_state(self) -> tuple[tuple[torch.Tensor, ...], Any]:
        tensors = (
            self._phys_state,
            self._prev_action,
            self._last_con_out,
        ) + self._extra_checkpoint_tensors()
        meta = {"step_count": self._step_count.clone()}
        return tensors, meta

    def restore_checkpoint_state(
        self, state_tensors: tuple[torch.Tensor, ...], metadata: Any
    ) -> torch.Tensor:
        self._phys_state = state_tensors[0]
        self._prev_action = state_tensors[1]
        self._last_con_out = state_tensors[2]
        if len(state_tensors) > 3:
            self._restore_extra_checkpoint_tensors(state_tensors[3:])
        self._step_count = metadata["step_count"].clone()
        xpos, xmat = self.fk.forward(self._phys_state[:, : self.nq])
        return self._compute_obs(self._phys_state, xpos, xmat, self._last_con_out)

    def close(self) -> None:
        return None
