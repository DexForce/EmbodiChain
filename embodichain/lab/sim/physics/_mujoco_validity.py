# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-world diagnostics for Newton solvers using MuJoCo Warp."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import warp as wp
from dexsim.engine.newton_physics.backend_registry import get_newton_backend
from dexsim.engine.newton_physics.runtime_control import (
    GraphRuntimeControl,
    RuntimeControlStage,
)

__all__: list[str] = []


@wp.kernel
def _accumulate_invalid(
    overflow: wp.array(dtype=int),
    count: wp.array(dtype=int),
    world: wp.array(dtype=int),
    distance: wp.array(dtype=float),
    position: wp.array(dtype=wp.vec3),
    frame: wp.array(dtype=wp.mat33),
    invalid: wp.array(dtype=int),
):
    i = wp.tid()
    if i < overflow.shape[0] and overflow[i] != 0:
        wp.atomic_or(invalid, i, 1)
    if i < count[0] and i < world.shape[0]:
        row = world[i]
        if row < 0 or row >= overflow.shape[0]:
            # Unattributable active contact. Never index outside a world buffer.
            for j in range(overflow.shape[0]):
                wp.atomic_or(invalid, j, 1)
        elif not (
            wp.isfinite(distance[i])
            and wp.isfinite(position[i])
            and wp.isfinite(frame[i])
        ):
            wp.atomic_or(invalid, row, 1)


class _MuJoCoValidity(GraphRuntimeControl):
    """Latch substep failures until the consumer starts a new control interval."""

    stage = RuntimeControlStage.POST_SUBSTEP

    def initialize(self, context: Any) -> None:
        """Bind the active solver buffers before graph capture."""
        backend = get_newton_backend(context.result.world)
        solver = backend.mujoco_solver if backend is not None else None
        if solver is None or solver.mjw_data is None:
            raise RuntimeError("Transition diagnostics require a MuJoCo Warp solver")
        data = solver.mjw_data
        self._dim = max(data.nworld, data.naconmax)
        status = wp.zeros(data.nworld, dtype=wp.int32, device=context.device)
        self.invalid = wp.to_torch(status)
        self._inputs = [
            data.overflow,
            data.nacon,
            data.contact.worldid,
            data.contact.dist,
            data.contact.pos,
            data.contact.frame,
            status,
        ]

    def __call__(
        self, context: Any, substep_index: int, substep_count: int, substep_dt: float
    ) -> None:
        """Read diagnostics before the next solver step clears them."""
        wp.launch(
            _accumulate_invalid,
            dim=self._dim,
            inputs=self._inputs,
            device=context.device,
        )

    def prepare_episode_reset(
        self, arena_indices: tuple[int, ...]
    ) -> Callable[[], None]:
        """Preserve the measured interval across automatic episode resets."""
        return lambda: None

    def close(self) -> None:
        """Release references to the finalized scene buffers."""
        self._inputs = []
        self.invalid = None
