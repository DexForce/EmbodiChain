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

"""Allowlisted feedback semantic calls sharing the Atomic Cartesian lifecycle."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, ClassVar
from embodichain.lab.sim.atomic_skills import (
    ObservedCartesianControl,
    ObservedCartesianGoal,
    SkillOptions,
)
from embodichain.lab.task_program.compiler.lowering import (
    RegisteredSemanticLowerer,
    SemanticLowering,
)

__all__: list[str] = []
_FEEDBACK_CONTRACT = "observed_cartesian.current_state_receipts@1"


class _ObservedCartesianLowerer(RegisteredSemanticLowerer):
    """Own a fresh measured geometry source for one registered runtime."""

    target_descriptor: ClassVar = ObservedCartesianControl.descriptor()
    preserves_symbolic_state: ClassVar[bool] = True
    feedback_contract: ClassVar[str] = _FEEDBACK_CONTRACT

    def __init__(self, source: object, source_id: str) -> None:
        self._source = source
        self._source_id = source_id

    def lower(
        self, call: Any, *, context: Any, bound: Any, option_template: SkillOptions
    ) -> SemanticLowering:
        if type(option_template) is not SkillOptions or set(call.arguments) != {
            "controls"
        }:
            raise ValueError(
                "Observed feedback requires only a bounded controls argument and base SkillOptions"
            )
        return SemanticLowering(
            goal=ObservedCartesianGoal(self._source_id, call.arguments["controls"])
        )


@dataclass(frozen=True, slots=True)
class _StackCubeFeedbackFactory:
    call_id: ClassVar[str] = "simulation.stack_cube_feedback"
    revision: ClassVar[str] = "1"
    feedback_contract: ClassVar[str] = _FEEDBACK_CONTRACT
    target_descriptor: ClassVar = ObservedCartesianControl.descriptor()

    def create(self, **kwargs: Any) -> RegisteredSemanticLowerer:
        raise ValueError(
            "Observed StackCube feedback requires an explicit environment runtime"
        )

    def create_for_environment(
        self,
        *,
        environment: Any,
        simulation: Any,
        robot: Any,
        scene_registry: Any,
        engine: Any,
    ) -> RegisteredSemanticLowerer:
        from .stack_cube_feedback import _StackCubeFeedbackSource

        if (
            engine.robot is not robot
            or environment.unwrapped.sim is not simulation
            or environment.unwrapped.robot is not robot
        ):
            raise ValueError(
                "Feedback source must share the exact registered simulation/robot"
            )
        source = _StackCubeFeedbackSource(environment)
        source_id = self.call_id
        engine.planning_services.register_cartesian_feedback_source(source_id, source)

        class _Lowerer(_ObservedCartesianLowerer):
            call_id = "simulation.stack_cube_feedback"

        return _Lowerer(source, source_id)


@dataclass(frozen=True, slots=True)
class _PushCubeFeedbackFactory:
    call_id: ClassVar[str] = "simulation.push_cube_feedback"
    revision: ClassVar[str] = "2"
    feedback_contract: ClassVar[str] = _FEEDBACK_CONTRACT
    target_descriptor: ClassVar = ObservedCartesianControl.descriptor()

    def create(self, **kwargs: Any) -> RegisteredSemanticLowerer:
        raise ValueError(
            "Observed PushCube feedback requires an explicit environment runtime"
        )

    def create_for_environment(
        self,
        *,
        environment: Any,
        simulation: Any,
        robot: Any,
        scene_registry: Any,
        engine: Any,
    ) -> RegisteredSemanticLowerer:
        from .push_cube_feedback import _PushCubeFeedbackSource

        if (
            engine.robot is not robot
            or environment.unwrapped.sim is not simulation
            or environment.unwrapped.robot is not robot
        ):
            raise ValueError(
                "Feedback source must share the exact registered simulation/robot"
            )
        source = _PushCubeFeedbackSource(environment)
        source_id = self.call_id
        engine.planning_services.register_cartesian_feedback_source(source_id, source)

        class _Lowerer(_ObservedCartesianLowerer):
            call_id = "simulation.push_cube_feedback"

        return _Lowerer(source, source_id)
