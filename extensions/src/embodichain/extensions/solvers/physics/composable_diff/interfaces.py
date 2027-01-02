# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Modular protocols for composable differentiable rigid-body physics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch

__all__ = [
    "DiffContactBatch",
    "DiffCollisionModule",
    "DiffContactForceModule",
    "DiffIntegratorModule",
    "DiffParamBinder",
]


@dataclass
class DiffContactBatch:
    """Per-substep contact data produced by a :class:`DiffCollisionModule`.

    Warp-backed modules populate ``newton_contacts`` and differentiable Warp
    kinematics arrays (``distance_wp``, ``point0_world_wp``, ``point1_world_wp``).
    PyTorch-backed modules (such as smooth analytic SDF collision) populate
    ``torch_contacts`` for direct PyTorch autograd through normals and distances.
    """

    newton_contacts: Any | None = None
    distance_wp: Any | None = None
    point0_world_wp: Any | None = None
    point1_world_wp: Any | None = None
    torch_contacts: Mapping[str, Any] = field(default_factory=dict)
    is_torch_native: bool = False


@runtime_checkable
class DiffCollisionModule(Protocol):
    """Pluggable differentiable collision detector & contact kinematics module."""

    is_torch_native: bool

    def prepare(self, model: Any, device: Any, *, num_worlds: int) -> None:
        """Initialize per-model collision structures."""
        ...

    def collide_warp(
        self, model: Any, state_in: Any, *, dt: float, requires_grad: bool
    ) -> DiffContactBatch:
        """Run Warp collision detection + differentiable contact kinematics."""
        ...

    def collide_torch(
        self,
        body_q: torch.Tensor,
        body_qd: torch.Tensor,
        params: Mapping[str, torch.Tensor],
        *,
        dt: float,
    ) -> DiffContactBatch:
        """Run PyTorch-native differentiable collision detection."""
        ...


@runtime_checkable
class DiffContactForceModule(Protocol):
    """Pluggable differentiable contact response law."""

    uses_native_solver_contacts: bool

    def prepare(self, model: Any, device: Any, *, num_worlds: int) -> None:
        """Initialize per-model force buffers or lookup tables."""
        ...

    def compute_forces_warp(
        self,
        model: Any,
        state_in: Any,
        contacts: DiffContactBatch,
        param_wps: Mapping[str, Any],
        body_f_out: Any,
        normal_force_out: Any,
        *,
        dt: float,
    ) -> None:
        """Accumulate differentiable contact wrenches into ``body_f_out`` on wp.Tape."""
        ...

    def compute_forces_torch(
        self,
        body_q: torch.Tensor,
        body_qd: torch.Tensor,
        contacts: DiffContactBatch,
        params: Mapping[str, torch.Tensor],
        *,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(body_wrench [body_count, 6], normal_force [num_worlds, 1])``."""
        ...


@runtime_checkable
class DiffIntegratorModule(Protocol):
    """Pluggable differentiable time integrator / multi-body solver."""

    reduced_coordinates: bool

    def prepare(self, model: Any, device: Any, *, num_worlds: int) -> Any:
        """Construct and return the underlying Newton SolverBase instance."""
        ...

    def step(
        self,
        model: Any,
        state_in: Any,
        state_out: Any,
        control: Any,
        contacts: Any | None,
        dt: float,
    ) -> None:
        """Advance one substep on the active wp.Tape."""
        ...


@runtime_checkable
class DiffParamBinder(Protocol):
    """Pluggable differentiable physics/contact parameter binder."""

    @property
    def param_spec(self) -> Any: ...

    def parameters(self) -> Mapping[str, torch.Tensor]: ...
