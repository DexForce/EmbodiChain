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

"""Scene-bound transitions for isolated differentiable Gym trajectories."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch

from embodichain.lab.differentiation import DifferentiationCfg
from embodichain.lab._mujoco_parameters import DiffMuJoCoParamBinding
from ._newton_fk import _newton_fk

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from embodichain.lab.sim import SimulationManager

__all__: list[str] = []


def _world_to_env_map(
    scene: Any,
    arenas: tuple[str, ...],
    body_world: torch.Tensor,
) -> torch.Tensor:
    """Resolve Newton world indices back to Spawn environment rows."""
    num_envs = len(arenas)
    handles = getattr(scene, "handles", None)
    if not handles:
        return torch.arange(num_envs, dtype=torch.long, device=body_world.device)
    arena_to_env = {name: idx for idx, name in enumerate(arenas)}
    body_world_list = body_world.detach().cpu().tolist()
    env_to_world: dict[int, int] = {}
    for handle in handles.values():
        arena_name = getattr(handle, "arena_name", None)
        if arena_name not in arena_to_env:
            continue
        binding = getattr(handle, "_physics_binding", None)
        if binding is None:
            continue
        world: int | None = None
        raw_world = getattr(binding, "world_index", None)
        if raw_world is not None:
            world = int(raw_world)
        else:
            root_link = getattr(binding, "root_link", None)
            if root_link is not None and hasattr(root_link, "body_id"):
                world = int(body_world_list[int(root_link.body_id)])
        if world is None:
            continue
        env_idx = arena_to_env[arena_name]
        existing = env_to_world.get(env_idx)
        if existing is not None and existing != world:
            raise ValueError(
                f"Arena {arena_name!r} maps to multiple Newton worlds "
                f"({existing} and {world})."
            )
        env_to_world[env_idx] = world
    if not env_to_world:
        return torch.arange(num_envs, dtype=torch.long, device=body_world.device)
    if len(env_to_world) != num_envs or set(env_to_world.values()) != set(
        range(num_envs)
    ):
        raise ValueError(
            "Kinematics per-row reset requires a one-to-one mapping between "
            "Spawn arenas and Newton worlds."
        )
    world_to_env = [0] * num_envs
    for env_idx, world in env_to_world.items():
        world_to_env[world] = env_idx
    return torch.tensor(world_to_env, dtype=torch.long, device=body_world.device)


class _SceneTransition:
    """Own a fixed layout and a detached reset template, never live state views."""

    def __init__(
        self, sim: SimulationManager, cfg: DifferentiationCfg, intervals: int
    ) -> None:
        self.sim = sim
        self.scene = scene = sim.spawn_result
        self.revision = scene.topology_revision
        self.arenas = sim._spawn_scene.arena_names
        self.intervals = intervals
        self.dt = float(sim.sim_config.physics_dt)
        self.mode = cfg.mode
        self.binding = None
        self.service = None
        self._target_indices = None
        self._compute_impulse = (
            self.mode == "dynamics" and sim.sim_config.physics_cfg.num_substeps == 1
        )
        meta = scene.dynamics_metadata()
        if meta["world_count"] != sim.num_envs or len(self.arenas) != sim.num_envs:
            raise ValueError(
                "Differentiable control requires one Newton world per environment."
            )
        if meta["particle_count"]:
            raise ValueError(
                "Differentiable Gym transitions currently require rigid scenes."
            )
        if cfg.mode == "kinematics":
            if meta["solver_type"] != "semi_implicit":
                raise ValueError(
                    "Functional kinematics requires the semi_implicit solver."
                )
            self.model = sim.differentiable_runtime.model
            snapshot = scene.dynamics_snapshot()
            self.initial = self._fk(
                snapshot, {k: snapshot.physical[k] for k in ("joint_q", "joint_qd")}
            )
            raw_world: dict[str, torch.Tensor] = {}
            for key in ("joint_q", "joint_qd"):
                raw_world[key] = torch.repeat_interleave(
                    meta["joint_world"].long(),
                    meta[key + "_start"].diff().long(),
                    output_size=self.initial.physical[key].shape[0],
                )
            body_world = meta["body_world"].long()
            raw_world["body_q"] = raw_world["body_qd"] = body_world
            if any(
                bool(((index < 0) | (index >= sim.num_envs)).any())
                for index in raw_world.values()
            ):
                raise ValueError(
                    "Per-row FK reset cannot address global bodies or joints."
                )
            world_to_env = _world_to_env_map(scene, tuple(self.arenas), body_world)
            self._world = {
                key: world_to_env.to(index.device)[index].to(
                    self.initial.physical[key].device
                )
                for key, index in raw_world.items()
            }
            return

        # Older Scene APIs expose functional stepping and reset for providers
        # without exposing the provider itself. Only DexUni needs direct access.
        self.service = getattr(scene, "functional_dynamics", None)
        if cfg.mode == "dynamics":
            if self.service is None:
                raise RuntimeError(
                    "dynamics requires a DexSim build with the DexUni MuJoCo adjoint."
                )
            from dexsim.engine.newton_physics import PureMuJoCoFunctionalDynamics

            if not isinstance(self.service, PureMuJoCoFunctionalDynamics):
                raise ValueError("dynamics requires the DexUni pure_mujoco adjoint.")
            self.binding = DiffMuJoCoParamBinding(self.service, cfg)
            # The task explicitly declares target column order. No implicit DOF mapping.
            names = self.service.param_spec.actuator_names
            if len(names) != len(set(names)) or set(cfg.actuator_names) != set(names):
                raise ValueError(
                    f"actuator_names must cover the exact actuator names {names}."
                )
            if names and tuple(names) != cfg.actuator_names:
                self._target_indices = torch.tensor(
                    [cfg.actuator_names.index(name) for name in names],
                    device=self.service.device,
                )
        elif cfg.mode == "ndm":
            if tuple(scene.dynamics_capabilities().supported_control_fields or ()) != (
                "joint_f",
            ):
                raise ValueError(
                    "ndm requires a functional effort provider with joint_f controls."
                )
        else:
            raise ValueError(f"Unknown differentiation mode {cfg.mode!r}.")
        self.initial = scene.create_functional_state()

    def check_current(self) -> None:
        if (
            self.sim.spawn_result is not self.scene
            or self.scene.topology_revision != self.revision
        ):
            raise RuntimeError(
                "Differentiable scene changed. Recreate the environment."
            )
        if (
            self.service is not None
            and self.scene.functional_dynamics is not self.service
        ):
            raise RuntimeError("Functional provider changed. Recreate the environment.")
        if (
            self.mode == "kinematics"
            and self.sim.differentiable_runtime.model is not self.model
        ):
            raise RuntimeError("Newton model changed. Recreate the environment.")

    def _fk(
        self, state: FunctionalSolverState, control: Mapping[str, torch.Tensor]
    ) -> FunctionalSolverState:
        if set(control) != {"joint_q", "joint_qd"}:
            raise ValueError("Kinematics expects full Newton joint_q and joint_qd.")
        q, qd = control["joint_q"], control["joint_qd"]
        body, velocity = _newton_fk(self.model, q, qd)
        return type(state)(
            physical=dict(joint_q=q, joint_qd=qd, body_q=body, body_qd=velocity)
        )

    def advance(
        self, state: FunctionalSolverState, control: Mapping[str, torch.Tensor]
    ) -> tuple[FunctionalSolverState, dict[str, torch.Tensor]]:
        self.check_current()
        if self.mode == "kinematics":
            return self._fk(state, control), {}
        if self.mode == "ndm" and set(control) != {"joint_f"}:
            raise ValueError("Neural dynamics expects model-order joint_f.")
        if self.mode == "dynamics" and not set(control) <= {"target", "wrench"}:
            raise ValueError("Dynamics expects target and/or wrench controls.")
        target = control.get("target")
        if self._target_indices is not None and target is not None:
            expected_actuators = int(self._target_indices.numel())
            if target.ndim < 1 or target.shape[-1] != expected_actuators:
                raise ValueError(
                    f"Dynamics target must end with {expected_actuators} actuator "
                    f"columns, got shape {tuple(target.shape)}."
                )
            control = dict(
                control, target=target.index_select(-1, self._target_indices)
            )
        parameters = (
            self.binding.build_step_params() if self.binding is not None else None
        )
        impulse = None
        for _ in range(self.intervals):
            # The provider already advances all configured solver substeps.
            state = self.scene.functional_step(
                state, control, parameters=parameters, dt=self.dt, publish=False
            )
            if self._compute_impulse:
                from dexsim.engine.newton_physics import DifferentiableContactView

                force = DifferentiableContactView.from_state(state).normal_force
                delta = force.detach().sum(-1) * self.dt
                impulse = delta if impulse is None else impulse + delta
        return state, {} if impulse is None else {"contact_impulse": impulse}

    def reset_rows(
        self, state: FunctionalSolverState, ids: torch.Tensor, rows: tuple[int, ...]
    ) -> FunctionalSolverState:
        self.check_current()
        if len(rows) == len(self.arenas):
            return type(self.initial)(
                physical={k: v.clone() for k, v in self.initial.physical.items()},
                history={k: v.clone() for k, v in self.initial.history.items()},
                valid_history_lengths=(
                    None
                    if self.initial.valid_history_lengths is None
                    else self.initial.valid_history_lengths.clone()
                ),
            )
        if self.mode != "kinematics":
            return self.scene.reset_functional_state(
                state,
                arenas=[self.arenas[i] for i in rows],
                reset_state=self.initial,
                publish=False,
            )
        selected = torch.zeros(len(self.arenas), dtype=torch.bool, device=ids.device)
        selected[ids] = True
        merged = {}
        for name, old in state.physical.items():
            mask = selected[self._world[name]].reshape((-1,) + (1,) * (old.ndim - 1))
            merged[name] = torch.where(mask, self.initial.physical[name], old)
        return type(state)(physical=merged)
