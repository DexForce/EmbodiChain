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

"""Value-only ports for composing GS-World models in an EmbodiChain host.

A deployment binds concrete input/output types (including drive mode, joint order,
units and frames). Execution and prediction can bind different Physics instances.
Mutable solver and policy history belongs to the instance for its own stream.
The host serializes calls to each stateful instance on its bound device stream.
"""

from __future__ import annotations

import math
from numbers import Real
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar

if TYPE_CHECKING:
    import torch

__all__ = [
    "StateFrame",
    "PinholeViews",
    "JointFeedback",
    "Motion",
    "Physics",
    "Renderer",
    "StateDecoder",
    "FieldDecoder",
]

_Value = TypeVar("_Value", covariant=True)
_Result = TypeVar("_Result", covariant=True)
_Input = TypeVar("_Input", contravariant=True)
_Context = TypeVar("_Context", contravariant=True)
_State = TypeVar("_State")
_Field = TypeVar("_Field")
_New = TypeVar("_New")


@dataclass(frozen=True, slots=True, eq=False)
class JointFeedback:
    """Measured joint positions [B,J] and TCP pose [B,7] in the bound reference frame (XYZ, XYZW)."""

    qpos: torch.Tensor
    tcp_pose: torch.Tensor


@dataclass(frozen=True, slots=True, eq=False)
class PinholeViews:
    """Calibrated camera batch, in the requested output order.

    Intrinsics have shape [V,3,3] in pixels. The [V,4,4] extrinsics map
    world points into right/down/forward optical coordinates. Near and far
    are in metres, as scalars or one value per row. Explicit view identities,
    when supplied, follow the rows of both tensors.
    """

    intrinsics: torch.Tensor
    world_to_optical: torch.Tensor
    width: int
    height: int
    near: float | tuple[float, ...] = 0.01
    far: float | tuple[float, ...] = 1000.0
    view_ids: tuple[str | int, ...] | None = None

    def __post_init__(self) -> None:
        if (
            type(self.width) is not int
            or type(self.height) is not int
            or self.width <= 0
            or self.height <= 0
        ):
            raise ValueError("Camera dimensions must be positive integers")
        for name in ("near", "far"):
            value = getattr(self, name)
            if isinstance(value, Real) and not isinstance(value, bool):
                value = float(value)
            elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                if any(
                    not isinstance(item, Real) or isinstance(item, bool)
                    for item in value
                ):
                    raise TypeError(
                        "Clipping planes must contain ordinary real numbers"
                    )
                value = tuple(float(item) for item in value)
            else:
                raise TypeError("Clipping planes must be a scalar or sequence")
            object.__setattr__(self, name, value)
        if self.view_ids is not None:
            object.__setattr__(self, "view_ids", tuple(self.view_ids))


@dataclass(frozen=True, slots=True, eq=False)
class StateFrame(Generic[_Value]):
    """Published data at one accepted step. The producer owns its storage.

    Args:
        stream: Identity of the episode and branch.
        step: Zero-based committed step in that stream.
        time_s: Elapsed physical seconds in the stream.
        value: Published view. Treat its contents as read-only. The producer
            must not overwrite retained values on later steps.
    """

    stream: str
    step: int
    time_s: float
    value: _Value

    def __post_init__(self) -> None:
        if (
            not isinstance(self.stream, str)
            or not self.stream
            or type(self.step) is not int
            or self.step < 0
        ):
            raise ValueError("A frame requires a stream and a nonnegative integer step")
        if not math.isfinite(self.time_s) or self.time_s < 0:
            raise ValueError("Frame time must be finite and nonnegative")

    def with_value(self, value: _New) -> StateFrame[_New]:
        """Publish another view of exactly this source frame."""
        return StateFrame(self.stream, self.step, self.time_s, value)


class Motion(Protocol[_Input, _Context, _Result]):
    """Generate one controller-ready command from a reference and policy feedback."""

    def act(self, reference: _Input, observation: _Context, tick: int) -> _Result:
        """Return the command for the given control tick."""
        ...


class Physics(Protocol[_Input, _Context, _Result]):
    """Stateful transition for one independent execution or prediction stream."""

    def advance(
        self, command: _Input, dt: float, inputs: _Context
    ) -> StateFrame[_Result]:
        """Advance by dt seconds and publish the accepted state."""
        ...


class Renderer(Protocol[_Input, _Context, _Result]):
    """Observe a published view with the requested cameras and image channels."""

    def render(
        self, view: StateFrame[_Input], cameras: _Context, channels: Sequence[str]
    ) -> StateFrame[_Result]:
        """Render at the view's source time without advancing physics."""
        ...


class StateDecoder(Protocol[_Input, _Result]):
    """Project declared state fields while preserving source identity."""

    def decode(
        self, state: StateFrame[_Input], fields: Sequence[str]
    ) -> StateFrame[Mapping[str, _Result]]:
        """Decode only the requested fields."""
        ...


class FieldDecoder(Generic[_State, _Field]):
    """Decode named fields with deployment-supplied readers."""

    def __init__(self, readers: Mapping[str, Callable[[_State], _Field]]) -> None:
        self._readers = dict(readers)

    def decode(
        self, state: StateFrame[_State], fields: Sequence[str]
    ) -> StateFrame[Mapping[str, _Field]]:
        """Return a read-only field mapping, failing on an unbound field."""
        readers = {key: self._readers[key] for key in fields}
        return state.with_value(
            MappingProxyType({k: read(state.value) for k, read in readers.items()})
        )
