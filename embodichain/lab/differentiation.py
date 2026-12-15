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

import math
from collections.abc import Mapping
from dataclasses import MISSING, dataclass
from typing import Literal

from embodichain.lab._mujoco_parameters import DiffPhysicsParamSpec
from embodichain.utils import configclass

__all__ = ["DifferentiationCfg", "DifferentiationSpec"]

_Mode = Literal["kinematics", "dynamics", "ndm"]
_MODES = ("kinematics", "dynamics", "ndm")


@dataclass(frozen=True)
class DifferentiationSpec:
    """Describe a bound transition and its rollout semantics.

    Args:
        mode: Source of the state transition, independent of the host.
        lifecycle: Same-step row replacement, independent finite horizons,
            or a legacy tape that must finish backward before reset.
        step_dt: Duration of one policy action in seconds.
        recurrent_grad: Whether state gradients propagate across steps.
        terminal_batch: Whether truncation exposes a full pre-reset observation.
        checkpoint_replay: Whether backward replay can restore the complete state.
        physics_params: Whether physical parameters can be bound by name.
        signals: Additional per-transition info fields consumed by the algorithm.
    """

    mode: _Mode
    lifecycle: Literal["same_step", "fixed_horizon", "deferred"]
    step_dt: float
    recurrent_grad: bool = True
    terminal_batch: bool = False
    checkpoint_replay: bool = False
    physics_params: bool = False
    signals: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.mode not in _MODES or self.lifecycle not in (
            "same_step",
            "fixed_horizon",
            "deferred",
        ):
            raise ValueError("Unknown differentiation mode or lifecycle.")
        if (
            isinstance(self.step_dt, bool)
            or not math.isfinite(self.step_dt)
            or self.step_dt <= 0
        ):
            raise ValueError("step_dt must be positive and finite.")
        for flag in (
            self.recurrent_grad,
            self.terminal_batch,
            self.checkpoint_replay,
            self.physics_params,
        ):
            if type(flag) is not bool:
                raise TypeError("Differentiation capabilities must be booleans.")
        if isinstance(self.signals, str) or any(
            not isinstance(key, str) or not key for key in self.signals
        ):
            raise TypeError("signals must contain nonempty field names.")
        object.__setattr__(self, "signals", frozenset(self.signals))


@configclass
class DifferentiationCfg:
    """Select a Gym transition, with optional DexUni actuator and parameter bindings.

    ``mode`` selects kinematics, differentiable physics (``dynamics``), or
    learned dynamics (``ndm``). NewtonPhysicsCfg owns the solver.
    Actuator names specify the order of target columns returned by the task.
    """

    mode: _Mode = MISSING
    actuator_names: tuple[str, ...] = ()
    params: tuple[DiffPhysicsParamSpec, ...] = ()

    def __post_init__(self) -> None:
        if self.mode is not MISSING and self.mode not in _MODES:
            raise ValueError(f"differentiation.mode must be one of {_MODES}.")
        if not isinstance(self.actuator_names, (tuple, list)) or not all(
            isinstance(x, str) and x for x in self.actuator_names
        ):
            raise TypeError("actuator_names must be a sequence of names.")
        self.actuator_names = tuple(self.actuator_names)
        if len(set(self.actuator_names)) != len(self.actuator_names):
            raise ValueError("Duplicate actuator_names.")
        if not isinstance(self.params, (list, tuple)):
            raise TypeError("params must be a sequence of physics parameter specs.")
        params = []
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
            params.append(item)
        self.params = tuple(params)
        if (
            self.mode is not MISSING
            and self.mode != "dynamics"
            and (self.params or self.actuator_names)
        ):
            raise ValueError(
                "Named physics parameters and actuators require dynamics mode."
            )
