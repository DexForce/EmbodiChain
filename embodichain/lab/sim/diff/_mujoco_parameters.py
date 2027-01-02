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

"""Bind named differentiable parameters to functional MuJoCo dynamics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import torch

from embodichain.lab.differentiation import DiffPhysicsParamSpec, _PAIR_WIDTH_KEYS

__all__ = ["DiffMuJoCoParamBinding"]


class _ParameterSelection(Protocol):
    params: tuple[DiffPhysicsParamSpec, ...]


class DiffMuJoCoParamBinding:
    """Resolve and patch named physics parameters on a DexSim functional dynamics service.

    Translates flat parameter dicts (as used by
    :class:`DifferentiablePhysicsParamsProtocol` and :class:`GradAdvDRController`)
    into non-mutating, autograd- and CUDA-Graph-safe ``param_spec.patch(...)``
    dictionaries for :class:`PureMuJoCoFunctionalDynamics`.
    """

    def __init__(
        self,
        dynamics: Any,
        cfg: _ParameterSelection,
    ) -> None:
        self._dynamics = dynamics
        self._param_spec = dynamics.param_spec
        self._device = torch.device(dynamics.device)
        self._worlds = int(dynamics.worlds)

        self._specs: dict[str, DiffPhysicsParamSpec] = {}
        self._resolved_indices: dict[str, int] = {}
        resolved = set()
        for spec in cfg.params:
            row = self._param_spec.index(spec.group, spec.entity)
            name = spec.resolved_name
            if (spec.group, row) in resolved or name in self._specs:
                raise ValueError(
                    f"Duplicate physics binding {name!r} for {spec.group}[{row}]."
                )
            resolved.add((spec.group, row))
            self._specs[name] = spec
            self._resolved_indices[name] = row

        self._active_params: dict[str, torch.Tensor] | None = None

    @property
    def param_names(self) -> tuple[str, ...]:
        """Ordered flat names of declared differentiable physics parameters."""
        return tuple(self._specs.keys())

    def physics_param_bounds(
        self,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Return ``{name: (lo, hi)}`` device tensors for all bounded parameters."""
        result: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name, spec in self._specs.items():
            if spec.bounds is None:
                continue
            lo = torch.as_tensor(
                spec.bounds[0], dtype=torch.float32, device=self._device
            )
            hi = torch.as_tensor(
                spec.bounds[1], dtype=torch.float32, device=self._device
            )
            if spec.group in _PAIR_WIDTH_KEYS:
                if lo.ndim == 0:
                    lo = lo.expand(2).clone()
                if hi.ndim == 0:
                    hi = hi.expand(2).clone()
            result[name] = (lo, hi)
        return result

    def default_physics_params(
        self,
        *,
        batched: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Return detached nominal values for every declared parameter."""
        groups_needed = tuple(dict.fromkeys(s.group for s in self._specs.values()))
        if not groups_needed:
            return {}
        defaults_by_group = self._param_spec.defaults(groups_needed, batched=False)
        out: dict[str, torch.Tensor] = {}
        for name, spec in self._specs.items():
            row = self._resolved_indices[name]
            val = defaults_by_group[spec.group][row].detach().clone()
            if batched and spec.batched:
                val = val.unsqueeze(0).expand(self._worlds, *val.shape).clone()
            out[name] = val
        return out

    def set_physics_params(
        self,
        params: Mapping[str, torch.Tensor] | None,
    ) -> None:
        """Bind active parameter tensors for subsequent simulation steps."""
        if params is None:
            self._active_params = None
            return
        self._active_params = self._validate_params(params)

    def _validate_params(
        self, params: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        validated: dict[str, torch.Tensor] = {}
        for name, tensor in params.items():
            if name not in self._specs:
                raise KeyError(
                    f"Unknown physics parameter {name!r}; declared: {self.param_names}."
                )
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"Physics parameter {name!r} must be a torch.Tensor, "
                    f"got {type(tensor).__name__}."
                )
            spec = self._specs[name]
            if not spec.batched:
                if spec.custom_group:
                    default_row = self._param_spec.defaults(
                        (spec.group,), batched=False
                    )[spec.group][self._resolved_indices[name]]
                    shape = tuple(default_row.shape)
                else:
                    shape = (2,) if spec.group in _PAIR_WIDTH_KEYS else ()
                if tensor.shape not in (shape, (1, *shape)):
                    raise ValueError(
                        f"Shared physics parameter {name!r} (batched=False) requires "
                        f"shape {shape} or {(1, *shape)}, got {tuple(tensor.shape)}."
                    )
            if tensor.device != self._device or tensor.dtype != torch.float32:
                tensor = tensor.to(device=self._device, dtype=torch.float32)
            validated[name] = tensor
        return validated

    def build_step_params(
        self,
        overrides: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """Assemble the DexSim ``params`` dict via out-of-place ``param_spec.patch``."""
        active = (
            self._validate_params(overrides)
            if overrides is not None
            else self._active_params
        )
        if not active:
            return None
        grouped: dict[str, dict[int, torch.Tensor]] = {}
        for name, tensor in active.items():
            spec = self._specs[name]
            row = self._resolved_indices[name]
            grouped.setdefault(spec.group, {})[row] = tensor
        # Explicit step parameters replace the entire native mapping. Patch
        # its live tensors so untouched groups and rows keep their gradients.
        return self._param_spec.patch(base=self._dynamics.parameters(), **grouped)
