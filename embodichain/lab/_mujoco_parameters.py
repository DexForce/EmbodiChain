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

"""Shared tensor bindings for Scene and independent MuJoCo transitions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

import torch

__all__ = ["DIFF_MUJOCO_PARAM_KEYS", "DiffMuJoCoParamBinding", "DiffPhysicsParamSpec"]


def _align_mujoco_adjoint_capacity(solver: Any) -> Any:
    """Keep dense MuJoCo Warp constraint arrays on the same per-world stride."""
    # DexSim's adjoint uses one stride for all constraints. MuJoCo Warp
    # pads J, D and state to 16 rows but leaves type and force unpadded.
    # Mismatched strides silently drop contact gradients after world zero.
    options = solver.mujoco_options
    rows = options.get("njmax")
    if rows is None:
        # Four pyramidal rows per contact plus space for joint limits.
        contacts = max(options.get("nconmax") or 64, solver.adjoint.max_contacts or 0)
        rows = 4 * contacts + 128
    aligned = (rows + 15) // 16 * 16
    if options.get("njmax") == aligned:
        return solver
    return replace(solver, mujoco_options={**options, "njmax": aligned})


DIFF_MUJOCO_PARAM_KEYS: tuple[str, ...] = (
    "body_mass",
    "dof_damping",
    "actuator_kp",
    "actuator_kv",
    "pair_friction",
    "geom_friction",
    "pair_solref",
    "geom_solref",
)
_PAIR_WIDTH_KEYS = frozenset({"pair_friction", "pair_solref", "geom_solref"})


@dataclass(frozen=True)
class DiffPhysicsParamSpec:
    """Declarative specification for one differentiable physics parameter entity.

    Args:
        group: Physics parameter group (one of :data:`DIFF_MUJOCO_PARAM_KEYS`).
        entity: Entity name (e.g. ``"pole"``, ``"box_geom"``, ``"hinge"``) or
            zero-based integer row index inside ``group``.
        bounds: Optional ``(lower, upper)`` bounds for Grad-AdvDR or constrained
            System ID. For 2-element groups (``pair_friction``, ``pair_solref``,
            ``geom_solref``), bounds may be scalar ``(lo, hi)`` or 2-tuples
            ``((lo0, lo1), (hi0, hi1))``.
        name: Optional flat key exposed via
            :class:`DifferentiablePhysicsParamsProtocol`. Defaults to
            ``f"{group}:{entity}"``.
        batched: When ``True``, expose a per-environment ``(num_envs, ...)``
            tensor; when ``False``, share one parameter value across all envs.
    """

    group: Literal[
        "body_mass",
        "dof_damping",
        "actuator_kp",
        "actuator_kv",
        "pair_friction",
        "geom_friction",
        "pair_solref",
        "geom_solref",
    ]
    entity: str | int
    bounds: tuple[Any, Any] | None = None
    name: str | None = None
    batched: bool = True

    def __post_init__(self) -> None:
        if self.group not in DIFF_MUJOCO_PARAM_KEYS:
            raise ValueError(
                f"Unknown physics parameter group {self.group!r}; "
                f"expected one of {DIFF_MUJOCO_PARAM_KEYS}."
            )
        if isinstance(self.entity, bool) or not isinstance(self.entity, (str, int)):
            raise TypeError(
                "DiffPhysicsParamSpec.entity must be a non-empty str or int."
            )
        if isinstance(self.entity, int) and self.entity < 0:
            raise ValueError("DiffPhysicsParamSpec.entity index must be non-negative.")
        if isinstance(self.entity, str) and not self.entity:
            raise ValueError("DiffPhysicsParamSpec.entity cannot be empty.")
        if not isinstance(self.batched, bool):
            raise TypeError("DiffPhysicsParamSpec.batched must be bool.")
        if self.name is not None and (not isinstance(self.name, str) or not self.name):
            raise ValueError("DiffPhysicsParamSpec.name must be None or non-empty str.")
        if self.bounds is not None:
            if not isinstance(self.bounds, tuple) or len(self.bounds) != 2:
                raise ValueError(
                    "DiffPhysicsParamSpec.bounds must be a (lower, upper) 2-tuple."
                )

            def _has_bool(val: Any) -> bool:
                if isinstance(val, bool):
                    return True
                if isinstance(val, (tuple, list)):
                    return any(_has_bool(item) for item in val)
                if isinstance(val, torch.Tensor):
                    return val.dtype == torch.bool
                return False

            if _has_bool(self.bounds[0]) or _has_bool(self.bounds[1]):
                raise TypeError("DiffPhysicsParamSpec.bounds cannot contain booleans.")
            lo_t = torch.as_tensor(self.bounds[0], dtype=torch.float32)
            hi_t = torch.as_tensor(self.bounds[1], dtype=torch.float32)
            allowed = ((), (2,)) if self.group in _PAIR_WIDTH_KEYS else ((),)
            if lo_t.shape not in allowed or hi_t.shape not in allowed:
                raise ValueError(f"Invalid bound shape for {self.group}.")
            if not torch.isfinite(lo_t).all() or not torch.isfinite(hi_t).all():
                raise ValueError("DiffPhysicsParamSpec.bounds must be finite.")
            if bool((lo_t > hi_t).any()):
                raise ValueError(
                    f"Lower bound exceeds upper bound for {self.resolved_name!r}."
                )

    @property
    def resolved_name(self) -> str:
        """Canonical flat parameter name used in protocol dicts."""
        return self.name if self.name is not None else f"{self.group}:{self.entity}"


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
