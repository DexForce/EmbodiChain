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

"""Backend-agnostic protocols for differentiable dynamics services."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import torch

__all__ = [
    "DifferentiableContactProviderProtocol",
    "DifferentiableParamSpecProtocol",
    "MuJoCoDynamicsServiceProtocol",
    "NewtonDynamicsServiceProtocol",
]


@runtime_checkable
class DifferentiableParamSpecProtocol(Protocol):
    """Parameter resolution and non-mutating patching contract."""

    @property
    def actuator_names(self) -> Sequence[str]: ...

    def index(self, group: str, entity: str | int) -> int: ...

    def defaults(
        self, groups: Sequence[str], *, batched: bool = False
    ) -> Mapping[str, torch.Tensor]: ...

    def patch(
        self, base: Mapping[str, torch.Tensor], **grouped: Mapping[int, torch.Tensor]
    ) -> dict[str, torch.Tensor]: ...


@runtime_checkable
class DifferentiableContactProviderProtocol(Protocol):
    """Optional contact view / impulse reporting contract for functional states."""

    def contacts_from_state(self, state: Any) -> Any: ...

    def contact_normal_force(self, state: Any) -> torch.Tensor: ...


@runtime_checkable
class MuJoCoDynamicsServiceProtocol(Protocol):
    """Public surface for MuJoCo-backed functional dynamics services."""

    @property
    def mj_model(self) -> Any: ...

    @property
    def device(self) -> Any: ...

    @property
    def worlds(self) -> int: ...


@runtime_checkable
class NewtonDynamicsServiceProtocol(Protocol):
    """Public surface for Newton-native functional dynamics services."""

    @property
    def newton_model(self) -> Any: ...

    @property
    def device(self) -> Any: ...

    @property
    def worlds(self) -> int: ...

    def state_from_generalized(self, generalized_state: torch.Tensor) -> Any: ...
