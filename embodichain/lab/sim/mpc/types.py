# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared contracts and state-broadcasting helpers for GPU MPC planners."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from embodichain.lab.sim.diff.session import (
        DifferentiableDynamicsSession,
        DifferentiableRollout,
    )

__all__ = [
    "MPCPlannerProtocol",
    "MPCProblem",
    "MPCStepResult",
    "broadcast_functional_state",
    "state_from_mujoco_repeated",
]


@dataclass
class MPCProblem:
    """Task-agnostic receding- or shrinking-horizon MPC problem definition.

    The problem callbacks operate on the planning session's batch size ``B``:

    - For :class:`GradientMPCPlanner`, ``B == N_ctrl`` (one rollout per
      controlled environment).
    - For :class:`SamplingMPCPlanner`, ``B == N_ctrl * num_samples`` (``S``
      candidate rollouts per controlled environment).

    Attributes:
        decode_controls: Callable mapping clamped parameters ``(B, ...)`` to
            ``(controls, decoded_aux)``, where ``controls`` is accepted by
            :meth:`DifferentiableDynamicsSession.rollout` and ``decoded_aux``
            is passed verbatim to ``evaluate_rollout``.
        evaluate_rollout: Callable ``(rollout, decoded_aux, aux_params)``
            returning ``(per_rollout_cost, metrics)`` where ``per_rollout_cost``
            has shape ``(B,)`` and ``metrics`` maps names to tensors with
            leading dimension ``B``.
        param_low: Optional lower box bound broadcastable to parameters.
        param_high: Optional upper box bound broadcastable to parameters.
        aux_bounds: Optional ``(low, high)`` clamp bounds per auxiliary
            parameter key.
        horizon_steps: Optional explicit horizon passed to ``session.rollout``.
        extract_control_tensor: Optional callable ``(controls, decoded_aux)``
            returning a ``(B, H, C)`` tensor when ``controls`` is not already a
            tensor.
    """

    decode_controls: Callable[
        [torch.Tensor],
        tuple[
            torch.Tensor
            | Sequence[Mapping[str, torch.Tensor]]
            | Callable[[int, FunctionalSolverState], Mapping[str, torch.Tensor]],
            Any,
        ],
    ]
    evaluate_rollout: Callable[
        [DifferentiableRollout, Any, dict[str, torch.Tensor]],
        tuple[torch.Tensor, dict[str, torch.Tensor]],
    ]
    param_low: torch.Tensor | None = None
    param_high: torch.Tensor | None = None
    aux_bounds: dict[str, tuple[float | torch.Tensor, float | torch.Tensor]] = field(
        default_factory=dict
    )
    horizon_steps: int | None = None
    extract_control_tensor: Callable[[Any, Any], torch.Tensor] | None = None


@dataclass
class MPCStepResult:
    """Output produced by a single online MPC planning tick.

    Attributes:
        action: First control step ``(N_ctrl, C)`` to execute immediately, or
            ``None`` when controls are non-tensor and no extractor was given.
        planned_controls: Full planned control sequence ``(N_ctrl, H, C)``, or
            ``None`` when controls are not extractable as a tensor.
        params: Updated nominal parameters ``(N_ctrl, ...)`` ready for warm
            starting the next tick.
        aux_params: Updated nominal auxiliary parameter tensors ``(N_ctrl, ...)``.
        best_cost: Per-environment best objective values ``(N_ctrl,)``.
        valid_mask: Per-environment boolean mask ``(N_ctrl,)`` indicating
            whether at least one valid finite rollout was evaluated.
        metrics: Per-environment metric tensors ``(N_ctrl, ...)`` from the
            selected rollout.
        elapsed_ms: Wall-clock duration of the planning tick in milliseconds.
    """

    action: torch.Tensor | None
    planned_controls: torch.Tensor | None
    params: torch.Tensor
    aux_params: dict[str, torch.Tensor]
    best_cost: torch.Tensor
    valid_mask: torch.Tensor
    metrics: dict[str, torch.Tensor]
    elapsed_ms: float


@runtime_checkable
class MPCPlannerProtocol(Protocol):
    """Protocol shared by Gym-free GPU MPC planners."""

    def reset(
        self,
        initial_params: torch.Tensor,
        *,
        aux_params: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        """Initialize or reset the planner's nominal warm-start parameters.

        Args:
            initial_params: Initial nominal parameter tensor of shape
                ``(N_ctrl, ...)``.
            aux_params: Optional mapping of auxiliary parameter tensors with
                leading dimension ``N_ctrl``.
        """

    def shift(
        self,
        shift_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        param_low: torch.Tensor | None = None,
        param_high: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance the nominal warm-start parameters by one receding step.

        Args:
            shift_fn: Callable mapping nominal parameters ``(N_ctrl, ...)`` to
                shifted parameters of the same shape.
            param_low: Optional lower clamp bound applied after shifting.
            param_high: Optional upper clamp bound applied after shifting.

        Returns:
            Detached copy of the shifted nominal parameters.
        """

    def plan(
        self,
        current_state: FunctionalSolverState,
        problem: MPCProblem,
        *,
        num_iters: int | None = None,
        horizon_steps: int | None = None,
        shift_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> MPCStepResult:
        """Solve one online MPC tick from ``current_state``.

        Args:
            current_state: Current detached ``FunctionalSolverState`` aligned
                with the planning session.
            problem: Task-specific decode and rollout-cost callbacks.
            num_iters: Optional override for the per-tick iteration budget.
            horizon_steps: Optional override for ``problem.horizon_steps``.
            shift_fn: Optional warm-start shift function invoked before
                subsequent ticks.

        Returns:
            :class:`MPCStepResult` containing the immediate control action,
            planned trajectory, updated warm-start parameters, and metrics.
        """


def state_from_mujoco_repeated(
    session: DifferentiableDynamicsSession,
    mj_state: torch.Tensor,
    repeats: int,
    *,
    free_pos_indices: Sequence[int] = (),
    origin_offsets: torch.Tensor | None = None,
) -> FunctionalSolverState:
    """Replicate ``(N_ctrl, nq + nv)`` MuJoCo states across ``repeats`` rollouts.

    Converts ``N_ctrl`` plant states into a detached ``FunctionalSolverState``
    aligned with ``session.num_envs == N_ctrl * repeats``. When planning arenas
    are spatially separated (``arena_space > 0``), supply ``free_pos_indices``
    (each free joint's starting ``qpos`` index) and ``origin_offsets``
    (``(N_ctrl * repeats, 3)`` delta from plant origin to each planning arena
    origin) to shift free-body world coordinates cleanly.

    Args:
        session: Planning session in ``dynamics`` mode with
            ``session.num_envs == mj_state.shape[0] * repeats``.
        mj_state: Plant MuJoCo generalized state tensor of shape
            ``(N_ctrl, nq + nv)``.
        repeats: Positive number of rollout copies per controlled environment.
        free_pos_indices: Optional starting ``qpos`` indices of 3-D free-body
            translations to offset by ``origin_offsets``.
        origin_offsets: Optional ``(N_ctrl * repeats, 3)`` translation offset
            added to every ``[idx : idx + 3]`` slice in ``free_pos_indices``.

    Returns:
        Detached ``FunctionalSolverState`` ready for ``session.rollout``.

    Raises:
        ValueError: If tensor dimensions or repeat counts do not match
            ``session.num_envs``.
    """
    if type(repeats) is not int or repeats < 1:
        raise ValueError(f"repeats must be an integer >= 1, got {repeats!r}.")
    if mj_state.ndim != 2:
        raise ValueError(
            f"mj_state must have shape (N_ctrl, nq + nv), got {tuple(mj_state.shape)}."
        )
    total = int(mj_state.shape[0]) * repeats
    if total != session.num_envs:
        raise ValueError(
            f"mj_state.shape[0] * repeats = {total} does not match "
            f"session.num_envs = {session.num_envs}."
        )
    repeated = (
        mj_state.detach()
        .to(device=session.device)
        .repeat_interleave(repeats, dim=0)
        .clone()
    )
    if free_pos_indices:
        if origin_offsets is None:
            raise ValueError(
                "origin_offsets must be provided when free_pos_indices is non-empty."
            )
        offsets = origin_offsets.detach().to(
            device=repeated.device, dtype=repeated.dtype
        )
        if offsets.shape != (total, 3):
            raise ValueError(
                f"origin_offsets must have shape ({total}, 3), got {tuple(offsets.shape)}."
            )
        for q_idx in free_pos_indices:
            idx = int(q_idx)
            repeated[:, idx : idx + 3] = repeated[:, idx : idx + 3] + offsets
    return session.state_from_mujoco(repeated)


def _repeat_world_batched(
    tensor: torch.Tensor,
    n_ctrl: int,
    repeats: int,
    name: str,
    *,
    expected_leading: int | None = None,
) -> torch.Tensor:
    """Repeat flat world-ordered or env-batched state tensors per world.

    Newton stores ``joint_q``/``joint_qd`` and ``body_q``/``body_qd`` in flat
    world-major order ``(n_ctrl * per_world, *tail)``. Reshaping to
    ``(n_ctrl, per_world, *tail)`` before repeating dimension ``0`` preserves
    each world's contiguous slice (``[q0, q1] -> [q0, q1, q0, q1]`` instead of
    ``[q0, q0, q1, q1]``) while handling per-env tensors (``per_world == 1``)
    identically.
    """
    t = tensor.detach()
    if t.ndim < 1:
        raise ValueError(
            f"State tensor {name!r} must have at least 1 dimension, "
            f"got {tuple(t.shape)}."
        )
    if t.shape[0] == 0:
        out = t.clone()
    else:
        if t.shape[0] % n_ctrl != 0:
            raise ValueError(
                f"State tensor {name!r} leading dim {t.shape[0]} is not "
                f"divisible by n_ctrl={n_ctrl} "
                f"(session.num_envs={n_ctrl * repeats}, repeats={repeats})."
            )
        per_world = t.shape[0] // n_ctrl
        tail = t.shape[1:]
        out = (
            t.reshape(n_ctrl, per_world, *tail)
            .repeat_interleave(repeats, dim=0)
            .reshape(n_ctrl * repeats * per_world, *tail)
            .clone()
        )
    if expected_leading is not None and out.shape[0] != expected_leading:
        raise ValueError(
            f"Broadcast state tensor {name!r} leading dim {out.shape[0]} does "
            f"not match session template leading dim {expected_leading}."
        )
    return out


def broadcast_functional_state(
    session: DifferentiableDynamicsSession,
    state: FunctionalSolverState,
    repeats: int,
    *,
    free_pos_indices: Sequence[int] = (),
    origin_offsets: torch.Tensor | None = None,
) -> FunctionalSolverState:
    """Broadcast a ``N_ctrl``-env functional state to ``N_ctrl * repeats`` rollouts.

    In ``dynamics`` mode (when ``state.history`` carries ``"mujoco_state"``),
    rebuilds the full solver state via :func:`state_from_mujoco_repeated` so
    Newton body/joint buffers remain exact. Otherwise preserves flat Newton
    world-major layout across ``state.physical`` (tiling each world's
    contiguous joint/body block rather than repeating individual scalar DOFs)
    and repeats leading environment dimensions of ``state.history``.

    Args:
        session: Planning session with ``session.num_envs == N_ctrl * repeats``.
        state: Functional solver state for ``N_ctrl`` controlled environments
            (or already matching ``session.num_envs`` when ``repeats == 1``).
        repeats: Positive number of rollout copies per controlled environment.
        free_pos_indices: Optional free-joint ``qpos`` translation indices
            (``dynamics`` mode only).
        origin_offsets: Optional ``(N_ctrl * repeats, 3)`` arena offsets
            (``dynamics`` mode only).

    Returns:
        Detached ``FunctionalSolverState`` matching ``session.num_envs``.

    Raises:
        ValueError: If ``repeats < 1``, ``session.num_envs`` is not divisible
            by ``repeats``, or state buffer shapes are incompatible with
            world-major broadcasting.
    """
    if type(repeats) is not int or repeats < 1:
        raise ValueError(f"repeats must be an integer >= 1, got {repeats!r}.")
    if session.num_envs % repeats != 0:
        raise ValueError(
            f"session.num_envs={session.num_envs} must be divisible by repeats={repeats}."
        )
    n_ctrl = session.num_envs // repeats
    history = getattr(state, "history", None) or {}
    if getattr(session, "mode", None) == "dynamics" and "mujoco_state" in history:
        return state_from_mujoco_repeated(
            session,
            history["mujoco_state"],
            repeats,
            free_pos_indices=free_pos_indices,
            origin_offsets=origin_offsets,
        )
    if repeats == 1:
        return type(state)(
            physical={k: v.detach().clone() for k, v in state.physical.items()},
            history={k: v.detach().clone() for k, v in history.items()},
            valid_history_lengths=(
                None
                if getattr(state, "valid_history_lengths", None) is None
                else state.valid_history_lengths.detach().clone()
            ),
        )
    template = getattr(session, "initial", None)
    template_physical = (
        getattr(template, "physical", None) if template is not None else None
    )
    template_history = (
        getattr(template, "history", None) if template is not None else None
    )
    physical = {
        k: _repeat_world_batched(
            v,
            n_ctrl,
            repeats,
            f"physical[{k!r}]",
            expected_leading=(
                int(template_physical[k].shape[0])
                if isinstance(template_physical, Mapping) and k in template_physical
                else None
            ),
        )
        for k, v in state.physical.items()
    }
    repeated_history = {
        k: _repeat_world_batched(
            v,
            n_ctrl,
            repeats,
            f"history[{k!r}]",
            expected_leading=(
                int(template_history[k].shape[0])
                if isinstance(template_history, Mapping) and k in template_history
                else None
            ),
        )
        for k, v in history.items()
    }
    raw_lengths = getattr(state, "valid_history_lengths", None)
    repeated_lengths = (
        None
        if raw_lengths is None
        else _repeat_world_batched(
            raw_lengths,
            n_ctrl,
            repeats,
            "valid_history_lengths",
            expected_leading=session.num_envs,
        )
    )
    return type(state)(
        physical=physical,
        history=repeated_history,
        valid_history_lengths=repeated_lengths,
    )
