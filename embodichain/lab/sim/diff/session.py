# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Public scene-bound session for Gym-free differentiable rollouts.

Exposes :class:`DifferentiableDynamicsSession` and
:class:`~embodichain.lab.sim.diff.session.DifferentiableRollout`
so trajectory optimization, system identification, and contact-implicit control
can step any prepared :class:`~embodichain.lab.sim.SimulationManager` with full
autograd support without constructing a Gym environment.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from embodichain.lab.differentiation import DifferentiationCfg

from ._mujoco_parameters import DiffMuJoCoParamBinding
from ._newton_fk import _newton_fk as _ORIG_NEWTON_FK
from .dynamics_view import DifferentiableDynamicsView

_newton_fk = _ORIG_NEWTON_FK

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from embodichain.lab.sim import SimulationManager

__all__ = [
    "DifferentiableDynamicsSession",
    "DifferentiableRollout",
]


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


@dataclass
class DifferentiableRollout:
    """Batched output of :meth:`DifferentiableDynamicsSession.rollout`.

    Attributes:
        final_state: Functional solver state after the final control step.
        states: Retained post-step functional states. Contains all ``H`` states
            when ``record_states=True``, or the last ``tail_states`` states
            otherwise.
        valid: Per-environment ``(num_envs,)`` boolean mask equal to the logical
            AND of ``adjoint_valid`` across every step in the rollout.
        signals: Optional per-step diagnostic signals (such as
            ``contact_impulse``) grouped by signal name.
    """

    final_state: FunctionalSolverState
    states: tuple[FunctionalSolverState, ...]
    valid: torch.Tensor
    signals: dict[str, tuple[torch.Tensor, ...]]


class DifferentiableDynamicsSession:
    """Scene-bound differentiable transition and rollout session.

    Owns a fixed topology binding and a detached reset template without mutating
    live simulation state. Works standalone on any prepared
    :class:`~embodichain.lab.sim.SimulationManager` (for trajectory optimization,
    system identification, or MPC) and also serves as the underlying transition
    executor for :class:`~embodichain.lab.gym.envs.differentiable_env.DifferentiableEnv`.

    Args:
        sim: Prepared simulation manager configured with ``NewtonPhysicsCfg``
            and ``requires_grad=True``.
        cfg: Differentiable mode, actuator/joint bindings, and optional
            differentiable physics parameters.
        intervals: Number of outer physics steps executed per control step.
            Defaults to ``1``.

    Raises:
        ValueError: If ``cfg`` validation fails, arena/world counts mismatch,
            particles are present, or the configured backend does not match
            ``cfg.mode``.
        RuntimeError: If ``cfg.mode == "dynamics"`` without a DexUni MuJoCo
            adjoint-capable DexSim build.
    """

    def __init__(
        self,
        sim: SimulationManager,
        cfg: DifferentiationCfg,
        intervals: int = 1,
    ) -> None:
        cfg.validate()
        if type(intervals) is not int or intervals < 1:
            raise ValueError(f"intervals must be an integer >= 1, got {intervals!r}.")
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
                "Differentiable transitions currently require rigid scenes."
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
                raise RuntimeError(
                    "dynamics requires a DexSim build with the DexUni MuJoCo adjoint."
                )
            from dexsim.engine.newton_physics import PureMuJoCoFunctionalDynamics

            if not isinstance(self.service, PureMuJoCoFunctionalDynamics):
                raise ValueError("dynamics requires the DexUni pure_mujoco adjoint.")
            self.binding = DiffMuJoCoParamBinding(self.service, cfg)
            # Bind either high-level controlled_joints (position actuators only,
            # auto-zeroing paired velocity-damping slots) or exact actuator_names.
            names = self.service.param_spec.actuator_names
            self._num_actuators = len(names)
            if cfg.controlled_joints:
                view = self.dynamics_view
                slots = view.position_actuator_indices(cfg.controlled_joints)
                self._controlled_slot_to_col = {
                    slot: col for col, slot in enumerate(slots)
                }
                self._controlled_num_joints = len(slots)
            else:
                if len(names) != len(set(names)) or set(cfg.actuator_names) != set(
                    names
                ):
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
        self._init_world_maps(meta, strict_local=False)

    @property
    def num_envs(self) -> int:
        """Number of parallel environments bound to this session."""
        return len(self.arenas)

    @property
    def step_dt(self) -> float:
        """Simulated seconds elapsed per :meth:`advance` call (``dt * intervals``)."""
        return self.dt * self.intervals

    @property
    def device(self) -> torch.device:
        """Compute device hosting functional state tensors."""
        if self.service is not None:
            svc_device = getattr(self.service, "device", None)
            if svc_device is None:
                solver = getattr(self.service, "solver", None)
                binding = getattr(solver, "binding", None)
                svc_device = getattr(binding, "device", None)
            if svc_device is not None:
                return torch.device(svc_device)
        if self.initial.physical:
            return next(iter(self.initial.physical.values())).device
        if self.initial.history:
            return next(iter(self.initial.history.values())).device
        return torch.device("cpu")

    def initial_state(self) -> FunctionalSolverState:
        """Return a fresh detached clone of the initial functional solver state.

        Returns:
            Detached copy of the template state safe for rollout initialization.
        """
        self.check_current()
        template = self.initial
        return type(template)(
            physical={k: v.detach().clone() for k, v in template.physical.items()},
            history={k: v.detach().clone() for k, v in template.history.items()},
            valid_history_lengths=(
                None
                if template.valid_history_lengths is None
                else template.valid_history_lengths.clone()
            ),
        )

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
        """Verify that the underlying scene, topology, and provider have not changed.

        Raises:
            RuntimeError: If the simulation scene was rebuilt or its topology
                or functional provider changed since session creation.
        """
        if (
            self.sim.spawn_result is not self.scene
            or self.scene.topology_revision != self.revision
        ):
            raise RuntimeError(
                "Differentiable scene changed. Recreate the session or environment."
            )
        if (
            self.service is not None
            and self.scene.functional_dynamics is not self.service
        ):
            raise RuntimeError(
                "Functional provider changed. Recreate the session or environment."
            )
        if (
            self.mode == "kinematics"
            and self.sim.differentiable_runtime.model is not self.model
        ):
            raise RuntimeError(
                "Newton model changed. Recreate the session or environment."
            )

    @property
    def dynamics_view(self) -> DifferentiableDynamicsView:
        """Lazily construct and return the read-only differentiable dynamics view."""
        self.check_current()
        if self.mode != "dynamics" or self.service is None:
            raise RuntimeError(
                "dynamics_view requires dynamics mode with DexUni pure_mujoco."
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
        fk_fn = _newton_fk
        if fk_fn is _ORIG_NEWTON_FK:
            from . import _transition as _compat

            compat_fn = getattr(_compat, "_newton_fk", _ORIG_NEWTON_FK)
            if compat_fn is not _ORIG_NEWTON_FK:
                fk_fn = compat_fn
        body, velocity = fk_fn(self.model, q, qd)
        return type(state)(
            physical=dict(joint_q=q, joint_qd=qd, body_q=body, body_qd=velocity)
        )

    def advance(
        self, state: FunctionalSolverState, control: Mapping[str, torch.Tensor]
    ) -> tuple[FunctionalSolverState, dict[str, torch.Tensor]]:
        """Advance ``state`` by one control step (``intervals`` physics steps).

        Args:
            state: Current functional solver state.
            control: Mode-specific control mapping (``{"target": ...}`` and/or
                ``{"wrench": ...}`` for ``dynamics``; ``{"joint_q", "joint_qd"}``
                for ``kinematics``; ``{"joint_f": ...}`` for ``ndm``).

        Returns:
            Tuple ``(next_state, signals)`` preserving the autograd graph.

        Raises:
            ValueError: If control keys or actuator/joint column counts do not
                match the session binding.
        """
        self.check_current()
        if self.mode == "kinematics":
            return self._fk(state, control), {}
        if self.mode == "ndm" and set(control) != {"joint_f"}:
            raise ValueError("Neural dynamics expects model-order joint_f.")
        if self.mode == "dynamics" and not set(control) <= {"target", "wrench"}:
            raise ValueError("Dynamics expects target and/or wrench controls.")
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
        step_valid: torch.Tensor | None = None
        for _ in range(self.intervals):
            # The provider already advances all configured solver substeps.
            state = self.scene.functional_step(
                state, control, parameters=parameters, dt=self.dt, publish=False
            )
            raw_valid = state.history.get("adjoint_valid")
            if raw_valid is not None:
                v_bool = raw_valid.detach().to(dtype=torch.bool)
                step_valid = (
                    v_bool
                    if step_valid is None
                    else (step_valid & v_bool.to(device=step_valid.device))
                )
            if self._compute_impulse:
                from dexsim.engine.newton_physics import DifferentiableContactView

                force = DifferentiableContactView.from_state(state).normal_force
                delta = force.detach().sum(-1) * self.dt
                impulse = delta if impulse is None else impulse + delta
        if step_valid is not None and self.intervals > 1:
            new_history = dict(state.history)
            ref_valid = state.history.get("adjoint_valid")
            if ref_valid is not None:
                new_history["adjoint_valid"] = step_valid.to(
                    device=ref_valid.device, dtype=ref_valid.dtype
                )
            else:
                new_history["adjoint_valid"] = step_valid
            state = type(state)(
                physical=state.physical,
                history=new_history,
                valid_history_lengths=state.valid_history_lengths,
            )
        return state, {} if impulse is None else {"contact_impulse": impulse}

    def rollout(
        self,
        initial_state: FunctionalSolverState,
        controls: (
            torch.Tensor
            | Sequence[Mapping[str, torch.Tensor]]
            | Callable[[int, FunctionalSolverState], Mapping[str, torch.Tensor]]
        ),
        *,
        horizon_steps: int | None = None,
        record_states: bool = False,
        tail_states: int = 1,
    ) -> DifferentiableRollout:
        """Execute a batched differentiable multi-step rollout.

        Args:
            initial_state: Starting functional solver state (typically from
                :meth:`initial_state` or :meth:`state_from_mujoco`).
            controls: Control source:

                - A ``(num_envs, H, C)`` tensor (dispatched as ``{"target": ...}``
                  in ``dynamics`` mode or flattened model-order ``{"joint_f": ...}``
                  of shape ``(num_envs * C,)`` in ``ndm`` mode);
                - A sequence of length ``H`` of control mappings accepted by
                  :meth:`advance`; or
                - A callable ``(step_idx, state) -> control_mapping`` paired
                  with an explicit ``horizon_steps``.
            horizon_steps: Explicit horizon ``H >= 1``. Required when
                ``controls`` is callable; otherwise validated against ``controls``
                if provided.
            record_states: If ``True``, retain every post-step state in
                ``DifferentiableRollout.states``.
            tail_states: Number of trailing post-step states to retain when
                ``record_states=False`` (must be ``>= 1``). Useful for terminal
                finite-difference objectives such as free-flight checks without
                retaining the full state history.

        Returns:
            :class:`~embodichain.lab.sim.diff.session.DifferentiableRollout`
            containing the final state, retained
            states, step-aggregated ``valid`` mask, and optional signals.

        Raises:
            ValueError: If horizon arguments, tensor shapes, or control types
                are invalid for the session mode.
        """
        self.check_current()
        if type(tail_states) is not int or tail_states < 1:
            raise ValueError(
                f"tail_states must be an integer >= 1, got {tail_states!r}."
            )

        control_getter: Callable[
            [int, FunctionalSolverState], Mapping[str, torch.Tensor]
        ]
        if isinstance(controls, torch.Tensor):
            if controls.ndim != 3 or controls.shape[0] != self.num_envs:
                raise ValueError(
                    f"Tensor controls must have shape ({self.num_envs}, H, C), "
                    f"got {tuple(controls.shape)}."
                )
            h_inferred = int(controls.shape[1])
            if horizon_steps is not None and horizon_steps != h_inferred:
                raise ValueError(
                    f"horizon_steps={horizon_steps} does not match controls "
                    f"horizon {h_inferred}."
                )
            h = h_inferred
            if self.mode == "dynamics":

                def control_getter(
                    step: int, _state: FunctionalSolverState
                ) -> Mapping[str, torch.Tensor]:
                    return {"target": controls[:, step, :]}

            elif self.mode == "ndm":

                def control_getter(
                    step: int, _state: FunctionalSolverState
                ) -> Mapping[str, torch.Tensor]:
                    return {"joint_f": controls[:, step, :].reshape(-1)}

            else:
                raise ValueError(
                    f"Tensor controls are only supported in 'dynamics' or 'ndm' "
                    f"mode, got {self.mode!r}. Pass control mappings for kinematics."
                )

        elif callable(controls):
            if type(horizon_steps) is not int or horizon_steps < 1:
                raise ValueError(
                    "horizon_steps >= 1 is required when controls is callable."
                )
            h = horizon_steps
            control_getter = controls
        else:
            ctrl_seq = list(controls)
            h_inferred = len(ctrl_seq)
            if horizon_steps is not None and horizon_steps != h_inferred:
                raise ValueError(
                    f"horizon_steps={horizon_steps} does not match sequence length "
                    f"{h_inferred}."
                )
            h = h_inferred

            def control_getter(
                step: int, _state: FunctionalSolverState
            ) -> Mapping[str, torch.Tensor]:
                return ctrl_seq[step]

        if h < 1:
            raise ValueError(f"Rollout horizon must be >= 1, got {h}.")

        state = initial_state
        valid = torch.ones((self.num_envs,), dtype=torch.bool, device=self.device)
        keep_from = 0 if record_states else max(0, h - tail_states)
        retained: list[FunctionalSolverState] = []
        signal_lists: dict[str, list[torch.Tensor]] = {}

        for step in range(h):
            ctrl = control_getter(step, state)
            state, step_signals = self.advance(state, ctrl)
            raw_valid = state.history.get("adjoint_valid")
            if raw_valid is not None:
                valid = valid & raw_valid.to(device=valid.device, dtype=torch.bool)
            if step >= keep_from:
                retained.append(state)
            for key, val in step_signals.items():
                signal_lists.setdefault(key, []).append(val)

        return DifferentiableRollout(
            final_state=state,
            states=tuple(retained),
            valid=valid,
            signals={k: tuple(v) for k, v in signal_lists.items()},
        )

    def functional_state_from_mujoco(
        self, mj_state: torch.Tensor
    ) -> FunctionalSolverState:
        """Convert batched MuJoCo ``(num_envs, nq + nv)`` state to ``FunctionalSolverState``.

        Args:
            mj_state: Batched MuJoCo generalized state tensor of shape
                ``(num_envs, nq + nv)``.

        Returns:
            Detached ``FunctionalSolverState`` aligned with this session's
            Newton topology and initial history buffers.

        Raises:
            RuntimeError: If this session is not in ``dynamics`` mode with the
                DexUni ``pure_mujoco`` provider or if the scene changed.
        """
        self.check_current()
        if self.mode != "dynamics" or self.service is None:
            raise RuntimeError(
                "functional_state_from_mujoco requires dynamics mode with DexUni pure_mujoco."
            )
        with torch.no_grad():
            mj_detached = mj_state.detach()
            joint_q, joint_qd, body_q, body_qd = self.service._codec.mujoco_to_newton(
                mj_detached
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

    def state_from_mujoco(self, mj_state: torch.Tensor) -> FunctionalSolverState:
        """Public alias for :meth:`functional_state_from_mujoco`.

        Args:
            mj_state: Batched MuJoCo generalized state tensor of shape
                ``(num_envs, nq + nv)``.

        Returns:
            Detached ``FunctionalSolverState`` aligned with this session.
        """
        return self.functional_state_from_mujoco(mj_state)

    def reset_rows(
        self,
        state: FunctionalSolverState,
        ids: torch.Tensor,
        rows: tuple[int, ...],
        *,
        reset_state: FunctionalSolverState | None = None,
    ) -> FunctionalSolverState:
        """Reset selected environment rows in ``state`` without touching live sim.

        Args:
            state: Current batched functional solver state.
            ids: 1-D integer tensor of environment indices to reset.
            rows: Tuple of Python environment indices matching ``ids``.
            reset_state: Optional detached template state used instead of
                ``self.initial``.

        Returns:
            Updated ``FunctionalSolverState`` with only the selected rows reset.
        """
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
        """Reset done rows purely on-device with zero CPU-GPU syncs.

        Args:
            state: Current batched functional solver state.
            done_mask: Boolean tensor of shape ``(num_envs,)`` marking rows to
                reset from ``reset_state`` (or ``self.initial``).
            reset_state: Optional detached template state used instead of
                ``self.initial``.

        Returns:
            Updated ``FunctionalSolverState`` with masked rows replaced
            branchlessly via ``torch.where``.
        """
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
