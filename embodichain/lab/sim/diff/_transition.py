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
from typing import TYPE_CHECKING

import torch

from embodichain.lab.differentiation import DifferentiationCfg
from embodichain.lab._mujoco_parameters import (
    DiffMuJoCoParamBinding,
    adjoint_contacts_valid,
)
from ._newton_fk import _newton_fk

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from embodichain.lab.sim import SimulationManager

__all__: list[str] = []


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
        self._explicit_adjoint_valid = False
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
            self._world = {}
            for key in ("joint_q", "joint_qd"):
                self._world[key] = torch.repeat_interleave(
                    meta["joint_world"].long(),
                    meta[key + "_start"].diff().long(),
                    output_size=self.initial.physical[key].shape[0],
                )
            self._world["body_q"] = self._world["body_qd"] = meta["body_world"].long()
            if any(bool((index < 0).any()) for index in self._world.values()):
                raise ValueError(
                    "Per-row FK reset cannot address global bodies or joints."
                )
            return

        self.service = scene.functional_dynamics
        if cfg.mode == "dynamics":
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
        elif tuple(scene.dynamics_capabilities().supported_control_fields) != (
            "joint_f",
        ):
            raise ValueError(
                "ndm requires a functional effort provider with joint_f controls."
            )
        self.initial = scene.create_functional_state()
        self._explicit_adjoint_valid = (
            self.mode == "dynamics"
            and isinstance(self.initial.history, Mapping)
            and "adjoint_valid" in self.initial.history
        )

    @property
    def signals(self) -> frozenset[str]:
        if self.mode != "dynamics":
            return frozenset()
        names: set[str] = set()
        if self._compute_impulse:
            names.add("contact_impulse")
            names.add("adjoint_valid")
        if self._explicit_adjoint_valid:
            names.add("adjoint_valid")
        return frozenset(names)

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
            self.service is None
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
        if self._target_indices is not None:
            control = dict(
                control, target=control["target"].index_select(-1, self._target_indices)
            )
        parameters = (
            self.binding.build_step_params() if self.binding is not None else None
        )
        impulse = valid = None
        for _ in range(self.intervals):
            # The provider already advances all configured solver substeps.
            state = self.scene.functional_step(
                state, control, parameters=parameters, dt=self.dt, publish=False
            )
            usable = None
            history = getattr(state, "history", None)
            if isinstance(history, Mapping) and "adjoint_valid" in history:
                usable = history["adjoint_valid"].detach().to(dtype=torch.bool)
            if self._compute_impulse:
                from dexsim.engine.newton_physics import DifferentiableContactView

                contacts = DifferentiableContactView.from_state(state)
                delta = contacts.normal_force.detach().sum(-1) * self.dt
                impulse = delta if impulse is None else impulse + delta
                if usable is None:
                    usable = adjoint_contacts_valid(contacts)
            if usable is not None:
                # One undifferentiable interval makes the whole control step unusable.
                valid = usable if valid is None else valid & usable
        signals: dict[str, torch.Tensor] = {}
        if impulse is not None:
            signals["contact_impulse"] = impulse
        if valid is not None:
            signals["adjoint_valid"] = valid
        return state, signals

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
        if self.service is not None:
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
