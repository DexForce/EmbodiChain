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

"""Differentiable environment contracts without Gym or simulation imports."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import MISSING, dataclass
from typing import Any, Literal

import torch

from embodichain.learning.rl.env import DifferentiationSpec
from embodichain.utils import configclass
from embodichain.utils.configclass import _validate

__all__ = [
    "DIFF_MUJOCO_PARAM_KEYS",
    "DiffPhysicsParamSpec",
    "DifferentiationCfg",
    "DifferentiationSpec",
]

_Mode = Literal["kinematics", "dynamics", "ndm"]
_MODES = ("kinematics", "dynamics", "ndm")


DIFF_MUJOCO_PARAM_KEYS: tuple[str, ...] = (
    "body_mass",
    "dof_damping",
    "actuator_kp",
    "actuator_kv",
    "pair_friction",
    "geom_friction",
    "pair_solref",
    "geom_solref",
    "gravity",
)
_PAIR_WIDTH_KEYS = frozenset({"pair_friction", "pair_solref", "geom_solref"})


@dataclass(frozen=True)
class DiffPhysicsParamSpec:
    """Declarative specification for one differentiable physics parameter entity.

    Args:
        group: Physics parameter group (one of :data:`DIFF_MUJOCO_PARAM_KEYS`).
        entity: Entity name (e.g. ``"pole"``, ``"box_geom"``, ``"hinge"``) or
            zero-based integer row index inside ``group``. For ``gravity``, select
            a single world axis (``"x"``, ``"y"``, ``"z"`` or index 0–2).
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

    group: str
    entity: str | int
    bounds: tuple[Any, Any] | None = None
    name: str | None = None
    batched: bool = True
    custom_group: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.custom_group, bool):
            raise TypeError("DiffPhysicsParamSpec.custom_group must be bool.")
        if self.custom_group:
            if not isinstance(self.group, str) or not self.group:
                raise ValueError(
                    "DiffPhysicsParamSpec.group must be a non-empty str when custom_group=True."
                )
        elif self.group not in DIFF_MUJOCO_PARAM_KEYS:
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
            if self.custom_group:
                if lo_t.ndim > 1 or hi_t.ndim > 1 or lo_t.shape != hi_t.shape:
                    raise ValueError(f"Invalid bound shape for {self.group}.")
            else:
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


@configclass
class DifferentiationCfg:
    """Select a Gym transition, with optional DexUni actuator and parameter bindings.

    ``mode`` selects kinematics, differentiable physics (``dynamics``), or
    learned dynamics (``ndm``). NewtonPhysicsCfg owns the solver.
    Use either ``controlled_joints`` (recommended for position-driven joints;
    automatically binds each joint's native position actuator and zeroes paired
    velocity-damping slots) or raw ``actuator_names`` (explicit full native
    actuator column order).
    """

    mode: _Mode = MISSING
    actuator_names: tuple[str, ...] = ()
    controlled_joints: tuple[str, ...] = ()
    params: tuple[DiffPhysicsParamSpec, ...] = ()

    def _validate_invariants(self, *, require_mode: bool = False) -> None:
        if require_mode and self.mode is MISSING:
            raise TypeError("DifferentiationCfg.mode is MISSING.")
        if self.mode is not MISSING and self.mode not in _MODES:
            raise ValueError(f"differentiation.mode must be one of {_MODES}.")
        if not isinstance(self.actuator_names, (tuple, list)) or not all(
            isinstance(x, str) and x for x in self.actuator_names
        ):
            raise TypeError("actuator_names must be a sequence of names.")
        self.actuator_names = tuple(self.actuator_names)
        if len(set(self.actuator_names)) != len(self.actuator_names):
            raise ValueError("Duplicate actuator_names.")
        if not isinstance(self.controlled_joints, (tuple, list)) or not all(
            isinstance(x, str) and x for x in self.controlled_joints
        ):
            raise TypeError("controlled_joints must be a sequence of joint names.")
        self.controlled_joints = tuple(self.controlled_joints)
        if len(set(self.controlled_joints)) != len(self.controlled_joints):
            raise ValueError("Duplicate controlled_joints.")
        if self.actuator_names and self.controlled_joints:
            raise ValueError(
                "Specify either actuator_names or controlled_joints, not both."
            )
        if not isinstance(self.params, (list, tuple)):
            raise TypeError("params must be a sequence of physics parameter specs.")
        params = []
        seen_names: set[str] = set()
        for item in self.params:
            if isinstance(item, Mapping):
                data = dict(item)
                if isinstance(data.get("bounds"), list):
                    data["bounds"] = tuple(
                        tuple(x) if isinstance(x, list) else x for x in data["bounds"]
                    )
                item = DiffPhysicsParamSpec(**data)
            if not isinstance(item, DiffPhysicsParamSpec):
                raise TypeError(
                    "Expected DiffPhysicsParamSpec in differentiation.params."
                )
            if item.resolved_name in seen_names:
                raise ValueError(
                    f"Duplicate DiffPhysicsParamSpec name {item.resolved_name!r}."
                )
            seen_names.add(item.resolved_name)
            params.append(item)
        self.params = tuple(params)
        if (
            self.mode is not MISSING
            and self.mode != "dynamics"
            and (self.params or self.actuator_names or self.controlled_joints)
        ):
            raise ValueError(
                "Named physics parameters and actuators require dynamics mode."
            )

    def __post_init__(self) -> None:
        self._validate_invariants(require_mode=False)


def _validate_differentiation_cfg(
    self: DifferentiationCfg, prefix: str = ""
) -> list[str]:
    """Validate MISSING fields and DifferentiationCfg invariants after assembly."""
    missing = _validate(self, prefix=prefix)
    if prefix == "":
        self._validate_invariants(require_mode=True)
    return missing


_validate_differentiation_cfg.__name__ = "validate"
_validate_differentiation_cfg.__qualname__ = "DifferentiationCfg.validate"
DifferentiationCfg.validate = _validate_differentiation_cfg  # type: ignore[method-assign]
