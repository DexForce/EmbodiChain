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

"""Thin EmbodiChain adapter over ``gs_world.motion.nmg.ModelBundle``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from gs_world.motion.nmg._bundle import ModelBundle as _GsModelBundle
from gs_world.motion.nmg._bundle import NMGModelSpec
from gs_world.motion.nmg._executor import TensorSignature as _GsTensorSignature

from embodichain.learning.inference import (
    TensorGraphExecutor,
    TensorSignature,
    TensorSpec,
)
from embodichain.learning.inference.neural_planning import NeuralModelSpec

__all__ = ["ModelBundle", "_tensor_graph_executor_factory", "_to_neural_model_spec"]


def _to_neural_model_spec(spec: NMGModelSpec) -> NeuralModelSpec:
    """Convert a ``gs-world-core`` :class:`NMGModelSpec` to :class:`NeuralModelSpec`."""
    return NeuralModelSpec(
        identity=spec.identity,
        joint_names=spec.joint_names,
        lower=spec.lower,
        upper=spec.upper,
        reference_link=spec.reference_link,
        reference_offset=spec.reference_offset,
        tcp_link=spec.tcp_link,
        tcp_offset=spec.tcp_offset,
        modalities=spec.modalities,
        window_capacity=spec.window_capacity,
        goal_capacity=spec.goal_capacity,
        batch_size_range=spec.batch_size_range,
        velocity_limit_rad_s=spec.velocity_limit_rad_s,
        acceleration_limit_rad_s2=spec.acceleration_limit_rad_s2,
        supports_policy_limits=spec.supports_policy_limits,
    )


def _to_ec_signature(signature: _GsTensorSignature) -> TensorSignature:
    return TensorSignature(
        inputs={
            name: TensorSpec(spec.dtype, spec.shape)
            for name, spec in signature.inputs.items()
        },
        outputs={
            name: TensorSpec(spec.dtype, spec.shape)
            for name, spec in signature.outputs.items()
        },
    )


def _tensor_graph_executor_factory(
    path: Path,
    signature: _GsTensorSignature,
    *,
    format: str,
    device: str | torch.device = "cpu",
    stream: torch.cuda.Stream | None = None,
    expected_sha256: str | None = None,
    compile: bool = False,
) -> TensorGraphExecutor:
    """Construct EmbodiChain's :class:`TensorGraphExecutor` for a verified NMG export."""
    return TensorGraphExecutor(
        path,
        _to_ec_signature(signature),
        format=cast(Any, format),
        device=device,
        stream=stream,
        expected_sha256=expected_sha256,
        compile=compile,
    )


@dataclass(frozen=True)
class ModelBundle(_GsModelBundle):
    """Verified NMG bundle delegating validation to ``gs-world-core`` and execution to :class:`TensorGraphExecutor`."""

    def to_model_spec(self, *, goal_capacity: int) -> NeuralModelSpec:
        return _to_neural_model_spec(super().to_model_spec(goal_capacity=goal_capacity))

    def load_executor(
        self,
        format: str | None = None,
        *,
        device: str | torch.device = "cpu",
        stream: torch.cuda.Stream | None = None,
        compile: bool = False,
        executor_factory: Any = None,
    ) -> TensorGraphExecutor:
        """Open the verified policy using EmbodiChain's :class:`TensorGraphExecutor`."""
        return cast(
            TensorGraphExecutor,
            super().load_executor(
                format=format,
                device=device,
                stream=stream,
                compile=compile,
                executor_factory=executor_factory or _tensor_graph_executor_factory,
            ),
        )
