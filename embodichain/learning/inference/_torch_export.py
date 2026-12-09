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

"""Functional torch.export execution with explicit name and pytree validation."""

from __future__ import annotations

from collections.abc import Mapping
import inspect
from pathlib import Path

import torch
from torch.export.passes import move_to_device_pass

from .types import TensorSignature, _validate_artifact_specs


class _TorchExportGraph:
    def __init__(
        self, path: Path, signature: TensorSignature, device: torch.device
    ) -> None:
        # Functionalization makes input/buffer mutations explicit in the graph
        # signature, including artifacts that still contain in-place ATen ops.
        program = torch.export.load(path).run_decompositions({})
        if (
            program.graph_signature.buffers_to_mutate
            or program.graph_signature.user_inputs_to_mutate
        ):
            raise ValueError(
                "PT2 execution requires a functional graph without input/buffer mutation"
            )
        program = move_to_device_pass(program, device)
        module = program.module()
        examples = program.example_inputs
        if examples is None:
            raise ValueError(
                "PT2 artifact must retain its flat input call specification"
            )
        args, kwargs = examples
        if not all(
            isinstance(value, torch.Tensor) for value in (*args, *kwargs.values())
        ):
            raise ValueError("PT2 inputs must be flat positional or named tensors")
        parameters = tuple(inspect.signature(module.forward).parameters)
        if set(parameters) != set(signature.inputs) or len(parameters) != len(
            args
        ) + len(kwargs):
            raise ValueError("PT2 argument names do not match the tensor signature")
        self._positional_names = parameters[: len(args)]
        self._keyword_names = tuple(kwargs)
        if set(self._positional_names) | set(self._keyword_names) != set(parameters):
            raise ValueError("PT2 positional/keyword call structure is inconsistent")
        values = {node.name: node.meta.get("val") for node in program.graph.nodes}
        input_names = program.graph_signature.user_inputs
        if len(input_names) != len(parameters):
            raise ValueError("PT2 artifact contains non-tensor user inputs")
        input_metadata = {}
        for name, graph_name in zip(parameters, input_names, strict=True):
            value = values.get(graph_name)
            if not isinstance(value, torch.Tensor):
                raise ValueError("PT2 artifact contains non-tensor user inputs")
            input_metadata[name] = (value.dtype, _shape(value))
        symbols: dict[str, int | str] = {}
        _validate_artifact_specs(
            signature.inputs, input_metadata, label="inputs", symbols=symbols
        )
        leading = [shape[0] for _, shape in input_metadata.values() if shape]
        self.batch_size_range: tuple[int, int | None] | None = None
        if leading and all(axis == leading[0] for axis in leading):
            bounds = {
                str(symbol): value
                for symbol, value in program.range_constraints.items()
            }
            if leading[0] in bounds:
                bound = bounds[leading[0]]
                try:
                    upper = int(bound.upper)
                except (TypeError, ValueError, OverflowError):
                    upper = None
                self.batch_size_range = (int(bound.lower), upper)

        output_spec = program.call_spec.out_spec
        children = (
            output_spec.children()
            if hasattr(output_spec, "children")
            else output_spec.children_specs
        )
        if output_spec.is_leaf():
            self._output_kind = "tensor"
            output_names = tuple(signature.outputs)
            if len(output_names) != 1:
                raise ValueError("PT2 tensor output requires one declared output")
        elif output_spec.type is tuple and all(child.is_leaf() for child in children):
            self._output_kind = "tuple"
            output_names = tuple(signature.outputs)
        elif output_spec.type is dict and all(child.is_leaf() for child in children):
            self._output_kind = "dict"
            output_names = tuple(output_spec.context)
            if set(output_names) != set(signature.outputs):
                raise ValueError("PT2 dict output names do not match the signature")
        else:
            raise ValueError(
                "PT2 outputs must be a tensor, flat tensor tuple or named tensor dict"
            )
        stored_outputs = program.graph_signature.user_outputs
        if len(stored_outputs) != len(output_names):
            raise ValueError("PT2 output count does not match the signature")
        output_metadata = {}
        for name, graph_name in zip(output_names, stored_outputs, strict=True):
            value = values.get(graph_name)
            if not isinstance(value, torch.Tensor):
                raise ValueError("PT2 artifact contains non-tensor outputs")
            output_metadata[name] = (value.dtype, _shape(value))
        _validate_artifact_specs(
            signature.outputs, output_metadata, label="outputs", symbols=symbols
        )
        self._output_names = output_names
        self._module = module

    def __call__(
        self, inputs: Mapping[str, torch.Tensor], symbols: dict[str, int]
    ) -> dict[str, torch.Tensor]:
        result = self._module(
            *(inputs[name] for name in self._positional_names),
            **{name: inputs[name] for name in self._keyword_names},
        )
        if self._output_kind == "tensor":
            outputs = {self._output_names[0]: result}
        elif self._output_kind == "tuple":
            outputs = dict(zip(self._output_names, result, strict=True))
        else:
            outputs = result
        # Identity outputs may alias inputs even for a purely functional graph.
        # Cloning provides stable ownership without detaching the input gradient.
        return {name: value.clone() for name, value in outputs.items()}

    def close(self) -> None:
        self._module = None


def _shape(value: torch.Tensor) -> tuple[int | str, ...]:
    return tuple(size if type(size) is int else str(size) for size in value.shape)
