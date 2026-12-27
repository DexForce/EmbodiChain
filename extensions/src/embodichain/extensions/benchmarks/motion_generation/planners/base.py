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

"""Dual-mode OfflinePlanner and OnlineController contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch

from ..config import MethodSpec
from ..contracts import (
    MotionCase,
    MotionLimitSpec,
    OfflinePlanOutput,
    OnlineStepCommand,
    OnlineTarget,
    ToleranceSpec,
)
from ..robots import BenchmarkRobot, BenchmarkRobotKinematics

__all__ = [
    "OfflinePlanner",
    "OnlineController",
    "PlannerContext",
]


@dataclass(frozen=True)
class PlannerContext:
    """Shared execution context provided to planners and controllers."""

    robot: BenchmarkRobot
    device: torch.device
    control_dt_s: float
    online_sample_dt_s: float | None = None
    compile: bool = False
    tolerances: ToleranceSpec = field(default_factory=ToleranceSpec)

    @property
    def kinematics(self) -> BenchmarkRobotKinematics:
        return self.robot.kinematics(device=self.device, dtype=torch.float32)


class OfflinePlanner(ABC):
    """Generates a complete timed trajectory batch for a ``MotionCase``."""

    def __init__(self, spec: MethodSpec, context: PlannerContext) -> None:
        self.spec = spec
        self.context = context

    def availability(self) -> tuple[bool, str | None]:
        return True, None

    def build(self) -> None:
        """Allocate reusable model or solver resources before timed trials."""

    @abstractmethod
    def plan(self, case: MotionCase) -> OfflinePlanOutput:
        """Solve one batched ``MotionCase`` and return a timed trajectory."""

    def close(self) -> None:
        """Release any owned resources."""


class OnlineController(ABC):
    """Reactive closed-loop controller producing single-tick joint commands."""

    def __init__(self, spec: MethodSpec, context: PlannerContext) -> None:
        self.spec = spec
        self.context = context

    def availability(self) -> tuple[bool, str | None]:
        return True, None

    def build(self) -> None:
        """Allocate reusable model resources before closed-loop rollouts."""

    @abstractmethod
    def reset(self, case: MotionCase) -> Any:
        """Initialize per-stream controller state at ``(case.start_qpos, case.start_qvel)``."""

    @abstractmethod
    def step(
        self,
        q: torch.Tensor,
        dq: torch.Tensor,
        tcp_pos: torch.Tensor,
        tcp_quat: torch.Tensor,
        target: OnlineTarget,
        limits: MotionLimitSpec,
        state: Any,
    ) -> tuple[OnlineStepCommand, Any]:
        """Compute one closed-loop control command and updated controller state."""

    def close(self) -> None:
        """Release any owned resources."""
