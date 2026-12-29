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
import io
from pathlib import Path
from typing import Any

import torch
from torch.export.passes import move_to_device_pass

from .types import TensorSignature, _validate_artifact_specs


def _needs_functionalization(program: torch.export.ExportedProgram) -> bool:
    """Return True only when unfunctionalized mutable ATen ops remain in the graph."""
    sig = program.graph_signature
    if sig.buffers_to_mutate or sig.user_inputs_to_mutate:
        return False
    for node in program.graph.nodes:
        if node.op == "call_function":
            schema = getattr(node.target, "_schema", None)
            if getattr(schema, "is_mutable", False):
                return True
    return False


def _symbol_bounds(bound: Any) -> tuple[int, int | None]:
    lower = int(bound.lower)
    try:
        upper: int | None = int(bound.upper)
    except (TypeError, ValueError, OverflowError):
        upper = None
    return lower, upper


class _TorchExportGraph:
    def __init__(
        self,
        source: Path | io.BytesIO,
        signature: TensorSignature,
        device: torch.device,
        *,
        compile: bool = False,
    ) -> None:
        # Only run decompositions when mutable ATen ops are present; forcing
        # run_decompositions({}) on already-functional symbolic-stride PT2
        # graphs triggers a PyTorch 2.7 symbolic_shapes assertion.
        program = torch.export.load(source)
        if _needs_functionalization(program):
            program = program.run_decompositions({})
        if (
            program.graph_signature.buffers_to_mutate
            or program.graph_signature.user_inputs_to_mutate
        ):
            raise ValueError(
                "PT2 execution requires a functional graph without input/buffer mutation"
            )
        program = move_to_device_pass(program, device)
        module = program.module()
        module.requires_grad_(False)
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
        bounds = {
            str(symbol): _symbol_bounds(value)
            for symbol, value in program.range_constraints.items()
        }
        for name, spec in signature.inputs.items():
            _, stored_shape = input_metadata[name]
            for declared, stored in zip(spec.shape, stored_shape, strict=True):
                if (
                    type(declared) is int
                    and isinstance(stored, str)
                    and stored in bounds
                ):
                    lower, upper = bounds[stored]
                    if declared < lower or (upper is not None and declared > upper):
                        raise ValueError(
                            f"Signature input {name!r} fixed axis {declared} violates "
                            f"artifact range [{lower}, {upper}] for {stored!r}"
                        )
        leading = [shape[0] for _, shape in input_metadata.values() if shape]
        self.batch_size_range: tuple[int, int | None] | None = None
        if leading and all(axis == leading[0] for axis in leading):
            if isinstance(leading[0], str) and leading[0] in bounds:
                self.batch_size_range = bounds[leading[0]]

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
        for name, spec in signature.outputs.items():
            _, stored_shape = output_metadata[name]
            for declared, stored in zip(spec.shape, stored_shape, strict=True):
                if (
                    type(declared) is int
                    and isinstance(stored, str)
                    and stored in bounds
                ):
                    lower, upper = bounds[stored]
                    if declared < lower or (upper is not None and declared > upper):
                        raise ValueError(
                            f"Signature output {name!r} fixed axis {declared} violates "
                            f"artifact range [{lower}, {upper}] for {stored!r}"
                        )
        self._output_names = output_names
        if compile:
            try:
                import dexsim.utility  # noqa: F401
            except ImportError:
                pass
            self._module = torch.compile(module, dynamic=True)
        else:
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
