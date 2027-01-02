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

"""Thin EmbodiChain planner-provider wrapper over ``gs_world.motion.nmg``."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from gs_world.motion.nmg._bundle import ModelBundle as _GsModelBundle
from gs_world.motion.nmg._model import NeuralMotionGenerator as _GsNeuralMotionGenerator
from gs_world.motion.nmg._model import (
    NMGCommand,
    NMGState,
    TaskConfig,
    _Limit,
    _select_format,
)

from embodichain.learning.inference.neural_planning import (
    NeuralModelSpec,
    NeuralPlanOutput,
    NeuralPlanRequest,
    NeuralSceneBinding,
    NeuralTrajectoryOptions,
)

from ._bundle import (
    ModelBundle,
    _tensor_graph_executor_factory,
    _to_neural_model_spec,
)

__all__ = [
    "NMGCommand",
    "NMGState",
    "NeuralMotionGenerator",
    "TaskConfig",
    "_select_format",
]


class NeuralMotionGenerator(_GsNeuralMotionGenerator):
    """EmbodiChain :class:`NeuralPlanningProvider` backed by ``gs_world.motion.nmg``.

    Delegates all bundle verification, kinodynamic integration, waypoint
    windowing, closed-loop tracking, and waypoint rollouts to
    :class:`gs_world.motion.nmg.NeuralMotionGenerator` while injecting
    EmbodiChain's :class:`TensorGraphExecutor` and planner bindings.
    """

    model_spec: NeuralModelSpec

    def __init__(
        self,
        bundle: ModelBundle | _GsModelBundle,
        *,
        format: str | None = None,
        device: str | torch.device = "cpu",
        task_config: TaskConfig | None = None,
        enable_grad: bool = False,
        compile: bool = False,
        stream: torch.cuda.Stream | None = None,
        scene_bindings: Mapping[str, NeuralSceneBinding] | None = None,
        trajectory: NeuralTrajectoryOptions | None = None,
        executor_factory: Any = None,
    ) -> None:
        super().__init__(
            bundle,
            format=format,
            device=device,
            task_config=task_config,
            enable_grad=enable_grad,
            compile=compile,
            stream=stream,
            executor_factory=executor_factory or _tensor_graph_executor_factory,
        )
        if not isinstance(self.model_spec, NeuralModelSpec):
            self.model_spec = _to_neural_model_spec(self.model_spec)
        self.scene_bindings: Mapping[str, NeuralSceneBinding] = dict(
            scene_bindings or {}
        )
        self.trajectory_options = trajectory or NeuralTrajectoryOptions(
            dt=bundle.control_dt_s, constraints={}
        )

    @classmethod
    def from_pretrained(
        cls,
        name: str,
        *,
        format: str | None = None,
        device: str | torch.device = "cpu",
        enable_grad: bool = False,
        compile: bool = False,
        task_config: TaskConfig | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        executor_factory: Any = None,
    ) -> NeuralMotionGenerator:
        """Open a pinned pretrained NMG export backed by :class:`TensorGraphExecutor`."""
        selected = _select_format(format, enable_grad, compile) or "onnx"
        bundle = ModelBundle.from_pretrained(
            name,
            format=selected,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        return cls(
            bundle,
            format=selected,
            device=device,
            enable_grad=enable_grad,
            compile=compile,
            task_config=task_config,
            executor_factory=executor_factory,
        )

    @classmethod
    def from_bundle(
        cls,
        bundle: ModelBundle | _GsModelBundle | str | Path,
        *,
        format: str | None = None,
        device: str | torch.device = "cpu",
        enable_grad: bool = False,
        compile: bool = False,
        task_config: TaskConfig | None = None,
        executor_factory: Any = None,
    ) -> NeuralMotionGenerator:
        """Open an already verified bundle or load a local manifest or directory."""
        resolved = (
            bundle if isinstance(bundle, _GsModelBundle) else ModelBundle.load(bundle)
        )
        return cls(
            resolved,
            format=format,
            device=device,
            enable_grad=enable_grad,
            compile=compile,
            task_config=task_config,
            executor_factory=executor_factory,
        )

    def rollout(
        self,
        initial_q: torch.Tensor,
        goal_position: torch.Tensor | None = None,
        goal_quaternion: torch.Tensor | None = None,
        goal_joint_position: torch.Tensor | None = None,
        goal_mask: torch.Tensor | None = None,
        goal_count: torch.Tensor | None = None,
        forward_kinematics: Callable[[torch.Tensor], torch.Tensor] | None = None,
        *,
        targets: Sequence[Mapping[str, torch.Tensor | bool]] | None = None,
        sample_dt: float | None = None,
        groups: Sequence[Sequence[int]] | None = None,
        velocity_limit: _Limit | None = None,
        acceleration_limit: _Limit | None = None,
        goal_stop_required: torch.Tensor | None = None,
    ) -> NeuralPlanOutput:
        """Follow ordered waypoints and return an EmbodiChain :class:`NeuralPlanOutput`."""
        out = super().rollout(
            initial_q,
            goal_position=goal_position,
            goal_quaternion=goal_quaternion,
            goal_joint_position=goal_joint_position,
            goal_mask=goal_mask,
            goal_count=goal_count,
            forward_kinematics=forward_kinematics,
            targets=targets,
            sample_dt=sample_dt,
            groups=groups,
            velocity_limit=velocity_limit,
            acceleration_limit=acceleration_limit,
            goal_stop_required=goal_stop_required,
        )
        return NeuralPlanOutput(
            positions=out.positions,
            lengths=out.lengths,
            arrival_indices=out.arrival_indices,
            completion_indices=out.completion_indices,
            success=out.success,
            steps=out.steps,
            forward_calls=out.forward_calls,
        )

    def plan(self, request: NeuralPlanRequest) -> NeuralPlanOutput:
        """Implement :class:`NeuralPlanningProvider` on this loaded model."""
        return self.rollout(
            request.initial_q,
            request.goal_position,
            request.goal_quaternion,
            request.goal_joint_position,
            request.goal_mask,
            request.goal_count,
            request.forward_kinematics,
            sample_dt=self.trajectory_options.dt,
            groups=request.groups,
            velocity_limit=request.velocity_limit,
            acceleration_limit=request.acceleration_limit,
        )
