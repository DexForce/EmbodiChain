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
from dataclasses import MISSING
from typing import Literal

from embodichain.lab._mujoco_parameters import (
    DIFF_MUJOCO_PARAM_KEYS,
    DiffPhysicsParamSpec,
)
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
