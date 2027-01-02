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

from ._mujoco_parameters import DiffMuJoCoParamBinding
from ._newton_fk import _newton_fk
from .dynamics_view import DifferentiableDynamicsView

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

    _is_dexuni: bool = True
    _always_query_contact_view: bool = False
    _supported_control_fields: tuple[str, ...] | None = None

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
        self._dynamics_view: DifferentiableDynamicsView | None = None
        self._controlled_joints: tuple[str, ...] = tuple(cfg.controlled_joints)
        self._controlled_slot_to_col: dict[int, int] | None = None
        self._controlled_num_joints: int = 0
        self._num_actuators: int = 0
        self._target_indices = None
        self._is_dexuni = False
        self._supported_control_fields: tuple[str, ...] | None = None
        self._compute_impulse = False
        self._always_query_contact_view = False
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
            self.model = sim.differentiable_runtime.model
            snapshot = scene.dynamics_snapshot()
            self.initial = self._fk(
                snapshot, {k: snapshot.physical[k] for k in ("joint_q", "joint_qd")}
            )
            self._init_world_maps(meta, strict_local=True)
            return

        # Older Scene APIs expose functional stepping and reset for providers
        # without exposing the provider itself. Only DexUni needs direct access.
        self.service = getattr(scene, "functional_dynamics", None)
        if cfg.mode == "dynamics":
            if self.service is None:
                raise RuntimeError("dynamics requires a functional dynamics provider.")
            from dexsim.engine.newton_physics import (
                FunctionalDynamics,
                PureMuJoCoFunctionalDynamics,
            )

            if not isinstance(
                self.service, (FunctionalDynamics, PureMuJoCoFunctionalDynamics)
            ):
                raise ValueError("dynamics provider must implement FunctionalDynamics.")
            self._is_dexuni = isinstance(self.service, PureMuJoCoFunctionalDynamics)
            self._always_query_contact_view = self._is_dexuni
            caps_fn = getattr(scene, "dynamics_capabilities", None)
            caps = caps_fn() if callable(caps_fn) else None
            supported_fields = (
                getattr(caps, "supported_control_fields", None)
                if caps is not None
                else None
            )
            if supported_fields is not None:
                self._supported_control_fields = tuple(supported_fields)
            if sim.sim_config.physics_cfg.num_substeps == 1 and (
                self._is_dexuni
                or callable(getattr(self.service, "contact_normal_force", None))
                or bool(getattr(caps, "functional_contacts", False))
            ):
                self._compute_impulse = True
            param_spec = getattr(self.service, "param_spec", None)
            if param_spec is not None:
                self.binding = DiffMuJoCoParamBinding(self.service, cfg)
                names = tuple(getattr(param_spec, "actuator_names", ()))
            else:
                if cfg.params:
                    raise ValueError(
                        "Dynamics provider does not expose param_spec for cfg.params."
                    )
                self.binding = None
                names = tuple(getattr(self.service, "actuator_names", ()))
            self._num_actuators = len(names)
            if cfg.controlled_joints:
                view = self.dynamics_view
                slots = view.position_actuator_indices(cfg.controlled_joints)
                self._controlled_slot_to_col = {
                    slot: col for col, slot in enumerate(slots)
                }
                self._controlled_num_joints = len(slots)
            elif self._is_dexuni or cfg.actuator_names or names:
                if len(names) != len(set(names)) or set(cfg.actuator_names) != set(
                    names
                ):
                    raise ValueError(
                        f"actuator_names must cover the exact actuator names {names}."
                    )
                if names and tuple(names) != cfg.actuator_names:
                    self._target_indices = torch.tensor(
                        [cfg.actuator_names.index(name) for name in names],
                        device=torch.device(self.service.device),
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
        self._init_world_maps(meta, strict_local=False)

    def _init_world_maps(self, meta: Mapping[str, Any], *, strict_local: bool) -> None:
        """Precompute flat element-to-env indices for branchless masked resets."""
        num_envs = self.sim.num_envs
        device = (
            next(iter(self.initial.physical.values())).device
            if self.initial.physical
            else torch.device("cpu")
        )
        self._world_to_env = torch.arange(num_envs, dtype=torch.long, device=device)
        self._world: dict[str, torch.Tensor] = {}
        self._world_valid: dict[str, torch.Tensor] = {}
        if not strict_local and "body_world" not in meta:
            return

        raw_world: dict[str, torch.Tensor] = {}
        for key in ("joint_q", "joint_qd"):
            if key in self.initial.physical and (
                strict_local or ("joint_world" in meta and (key + "_start") in meta)
            ):
                raw_world[key] = torch.repeat_interleave(
                    meta["joint_world"].long(),
                    meta[key + "_start"].diff().long(),
                    output_size=self.initial.physical[key].shape[0],
                )
        body_world = meta["body_world"].long()
        if "body_q" in self.initial.physical:
            raw_world["body_q"] = body_world
        if "body_qd" in self.initial.physical:
            raw_world["body_qd"] = body_world
        if strict_local and any(
            bool(((index < 0) | (index >= num_envs)).any())
            for index in raw_world.values()
        ):
            raise ValueError("Per-row FK reset cannot address global bodies or joints.")
        world_to_env = _world_to_env_map(self.scene, tuple(self.arenas), body_world)
        self._world_to_env = world_to_env.to(device)
        for key, index in raw_world.items():
            key_device = self.initial.physical[key].device
            w2e = world_to_env.to(index.device)
            valid = (index >= 0) & (index < num_envs)
            safe_idx = index.clamp(0, max(num_envs - 1, 0))
            self._world[key] = w2e[safe_idx].to(key_device)
            self._world_valid[key] = valid.to(key_device)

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

    @property
    def dynamics_view(self) -> DifferentiableDynamicsView:
        """Lazily construct and return the read-only differentiable dynamics view."""
        self.check_current()
        if self.mode != "dynamics" or self.service is None:
            raise RuntimeError(
                "dynamics_view requires managed dynamics mode with DexUni pure_mujoco."
            )
        if self._dynamics_view is None:
            self._dynamics_view = DifferentiableDynamicsView(
                self.service,
                self.sim.num_envs,
                controlled_joints=self._controlled_joints,
            )
        return self._dynamics_view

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
        if self.mode == "dynamics":
            supported = self._supported_control_fields
            if supported is None:
                caps_fn = getattr(self.scene, "dynamics_capabilities", None)
                supported = (
                    getattr(caps_fn(), "supported_control_fields", None)
                    if callable(caps_fn)
                    else None
                )
            if supported is not None:
                allowed = set(supported)
            elif self._is_dexuni:
                allowed = {"target", "wrench"}
            else:
                allowed = {
                    "target",
                    "wrench",
                    "joint_f",
                    "joint_target_q",
                    "joint_target_qd",
                }
            if not set(control) <= allowed:
                raise ValueError(
                    f"Dynamics expects control keys subset of {sorted(allowed)}, "
                    f"got {sorted(control)}."
                )
        target = control.get("target")
        if self._controlled_slot_to_col is not None and target is not None:
            if target.ndim < 1 or target.shape[-1] != self._controlled_num_joints:
                raise ValueError(
                    f"Dynamics target must end with {self._controlled_num_joints} "
                    f"controlled_joints columns, got shape {tuple(target.shape)}."
                )
            zero_col = torch.zeros_like(target[..., 0])
            cols = [
                (
                    target[..., self._controlled_slot_to_col[slot]]
                    if slot in self._controlled_slot_to_col
                    else zero_col
                )
                for slot in range(self._num_actuators)
            ]
            control = dict(control, target=torch.stack(cols, dim=-1))
        elif self._target_indices is not None and target is not None:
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
                force = None
                if "contacts" in state.history or self._always_query_contact_view:
                    from dexsim.engine.newton_physics import DifferentiableContactView

                    force = DifferentiableContactView.from_state(state).normal_force
                elif callable(getattr(self.service, "contact_normal_force", None)):
                    force = self.service.contact_normal_force(state)
                if force is not None:
                    delta = force.detach().sum(-1) * self.dt
                    impulse = delta if impulse is None else impulse + delta
        return state, {} if impulse is None else {"contact_impulse": impulse}

    def functional_state_from_mujoco(
        self, mj_state: torch.Tensor
    ) -> FunctionalSolverState:
        """Convert batched MuJoCo ``(num_envs, nq + nv)`` state to ``FunctionalSolverState``."""
        self.check_current()
        if self.mode != "dynamics" or self.service is None:
            raise RuntimeError(
                "functional_state_from_mujoco requires dynamics mode with DexUni pure_mujoco."
            )
        with torch.no_grad():
            mj_detached = mj_state.detach()
            direct_builder = getattr(self.service, "state_from_generalized", None)
            if callable(direct_builder):
                return direct_builder(mj_detached)
            if hasattr(self.service, "mujoco_to_newton"):
                joint_q, joint_qd, body_q, body_qd = self.service.mujoco_to_newton(
                    mj_detached
                )
            elif hasattr(self.service, "_codec"):
                joint_q, joint_qd, body_q, body_qd = (
                    self.service._codec.mujoco_to_newton(mj_detached)
                )
            else:
                raise RuntimeError(
                    "Dynamics provider does not expose mujoco_to_newton conversion."
                )
            history = {
                key: (
                    mj_detached.clone()
                    if key == "mujoco_state"
                    else val.detach().clone()
                )
                for key, val in self.initial.history.items()
            }
            lengths = (
                None
                if self.initial.valid_history_lengths is None
                else self.initial.valid_history_lengths.clone()
            )
            return type(self.initial)(
                physical={
                    "joint_q": joint_q,
                    "joint_qd": joint_qd,
                    "body_q": body_q,
                    "body_qd": body_qd,
                },
                history=history,
                valid_history_lengths=lengths,
            )

    def reset_rows(
        self,
        state: FunctionalSolverState,
        ids: torch.Tensor,
        rows: tuple[int, ...],
        *,
        reset_state: FunctionalSolverState | None = None,
    ) -> FunctionalSolverState:
        self.check_current()
        template = self.initial if reset_state is None else reset_state
        if len(rows) == len(self.arenas):
            return type(template)(
                physical={k: v.detach().clone() for k, v in template.physical.items()},
                history={k: v.detach().clone() for k, v in template.history.items()},
                valid_history_lengths=(
                    None
                    if template.valid_history_lengths is None
                    else template.valid_history_lengths.clone()
                ),
            )
        if self.mode != "kinematics":
            return self.scene.reset_functional_state(
                state,
                arenas=[self.arenas[i] for i in rows],
                reset_state=template,
                publish=False,
            )
        selected = torch.zeros(len(self.arenas), dtype=torch.bool, device=ids.device)
        selected[ids] = True
        merged = {}
        for name, old in state.physical.items():
            mask = selected[self._world[name]].reshape((-1,) + (1,) * (old.ndim - 1))
            merged[name] = torch.where(mask, template.physical[name].detach(), old)
        return type(state)(physical=merged)

    def reset_rows_branchless(
        self,
        state: FunctionalSolverState,
        done_mask: torch.Tensor,
        *,
        reset_state: FunctionalSolverState | None = None,
    ) -> FunctionalSolverState:
        """Reset done rows purely on-device with zero CPU-GPU syncs."""
        self.check_current()
        template = self.initial if reset_state is None else reset_state
        merged_physical: dict[str, torch.Tensor] = {}
        for name, old in state.physical.items():
            if name not in template.physical:
                continue
            fresh = template.physical[name].detach()
            if old.numel() == 0:
                merged_physical[name] = fresh.clone()
                continue
            row_mask = done_mask[self._world[name]] & self._world_valid[name]
            mask = row_mask.reshape((-1,) + (1,) * (old.ndim - 1))
            merged_physical[name] = torch.where(mask, fresh, old)

        world_done = done_mask[self._world_to_env]
        merged_history: dict[str, torch.Tensor] = {}
        for name, old in state.history.items():
            fresh = template.history[name].detach()
            mask = world_done.reshape((len(self.arenas),) + (1,) * (old.ndim - 1))
            merged_history[name] = torch.where(mask, fresh, old)

        lengths = state.valid_history_lengths
        if lengths is not None and template.valid_history_lengths is not None:
            lmask = world_done.reshape((len(self.arenas),) + (1,) * (lengths.ndim - 1))
            lengths = torch.where(
                lmask, template.valid_history_lengths.detach(), lengths
            )
        return type(state)(
            physical=merged_physical,
            history=merged_history,
            valid_history_lengths=lengths,
        )
