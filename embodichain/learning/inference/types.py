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

"""Immutable value contracts for tensor graph inputs, outputs and capabilities."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import torch

__all__ = ["TensorSpec", "TensorSignature", "GraphCapabilities"]

_SUPPORTED_DTYPES = frozenset(
    (torch.float16, torch.float32, torch.float64, torch.bool, torch.int32, torch.int64)
)


@dataclass(frozen=True)
class TensorSpec:
    """One tensor's dtype and axes, with shared names for dynamic dimensions.

    Args:
        dtype: Exact supported Torch dtype; execution never silently casts.
        shape: Fixed nonnegative sizes, shared symbolic names, or independent
            dynamic axes represented by None.
    """

    dtype: torch.dtype
    shape: tuple[int | str | None, ...]

    def __post_init__(self) -> None:
        if self.dtype not in _SUPPORTED_DTYPES:
            raise ValueError(f"Unsupported graph tensor dtype: {self.dtype}")
        shape = tuple(self.shape)
        for axis in shape:
            if axis is None or (isinstance(axis, str) and axis):
                continue
            if type(axis) is int and axis >= 0:
                continue
            raise ValueError("Tensor axes must be nonnegative ints, names or None")
        object.__setattr__(self, "shape", shape)


@dataclass(frozen=True)
class TensorSignature:
    """Named flat tensor inputs and outputs; mapping order defines tuple outputs.

    Args:
        inputs: Exact graph input names and their tensor specifications.
        outputs: Output names and specifications. PT2 tuple outputs use this
            declaration order; PT2 dict and ONNX outputs bind by name.
    """

    inputs: Mapping[str, TensorSpec]
    outputs: Mapping[str, TensorSpec]

    def __post_init__(self) -> None:
        for field in ("inputs", "outputs"):
            values = dict(getattr(self, field))
            if not values or any(
                not isinstance(name, str)
                or not name
                or not isinstance(spec, TensorSpec)
                for name, spec in values.items()
            ):
                raise ValueError(f"{field} requires named TensorSpec entries")
            object.__setattr__(self, field, MappingProxyType(values))


@dataclass(frozen=True)
class GraphCapabilities:
    """Execution contract, with no policy-specific quantities.

    ``batch_size_range`` reports inclusive bounds on a common leading input
    axis, when known; an upper bound of None is unbounded. PT2 autograd support
    preserves the artifact's differentiable operations, rather than promising
    derivatives for every possible exported operator.
    """

    backend: str
    device: torch.device
    supports_autograd: bool
    fixed_batch_size: int | None
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    batch_size_range: tuple[int, int | None] | None = None
    accepts_noncontiguous_inputs: bool = True
    outputs_are_owned: bool = True


def _validate_values(
    values: Mapping[str, torch.Tensor],
    specs: Mapping[str, TensorSpec],
    device: torch.device,
    symbols: dict[str, int],
    *,
    label: str,
) -> None:
    if not isinstance(values, Mapping):
        raise TypeError(f"{label} values must be a named tensor mapping")
    if set(values) != set(specs):
        raise ValueError(
            f"{label} names differ: missing={sorted(set(specs) - set(values))}, "
            f"unexpected={sorted(set(values) - set(specs))}"
        )
    for name, spec in specs.items():
        value = values[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{label} {name!r} must be a tensor")
        if value.dtype != spec.dtype or value.device != device:
            raise ValueError(
                f"{label} {name!r} requires {spec.dtype} on {device}; "
                f"received {value.dtype} on {value.device}"
            )
        if value.ndim != len(spec.shape):
            raise ValueError(f"{label} {name!r} has incorrect rank")
        for wanted, actual in zip(spec.shape, value.shape, strict=True):
            if type(wanted) is int and wanted != actual:
                raise ValueError(f"{label} {name!r} has incorrect shape")
            if isinstance(wanted, str):
                previous = symbols.setdefault(wanted, actual)
                if previous != actual:
                    raise ValueError(
                        f"{label} {name!r} violates shared dimension {wanted!r}"
                    )


def _validate_artifact_specs(
    specs: Mapping[str, TensorSpec],
    actual: Mapping[str, tuple[torch.dtype, tuple[int | str | None, ...]]],
    *,
    label: str,
    symbols: dict[str, int | str] | None = None,
) -> None:
    if symbols is None:
        symbols = {}
    if set(specs) != set(actual):
        raise ValueError(f"Artifact {label} names do not match the signature")
    for name, spec in specs.items():
        dtype, shape = actual[name]
        if dtype != spec.dtype or len(shape) != len(spec.shape):
            raise ValueError(f"Artifact {label} {name!r} dtype/rank mismatch")
        for declared, stored in zip(spec.shape, shape, strict=True):
            if type(stored) is int and declared != stored:
                raise ValueError(
                    f"Artifact {label} {name!r} fixes an axis to {stored}; "
                    f"signature declares {declared!r}"
                )
            if isinstance(declared, str) and isinstance(stored, str) and stored:
                previous = symbols.setdefault(declared, stored)
                if previous != stored:
                    raise ValueError(
                        f"Artifact {label} {name!r} disagrees with shared "
                        f"dimension {declared!r}: {previous!r} versus {stored!r}"
                    )
