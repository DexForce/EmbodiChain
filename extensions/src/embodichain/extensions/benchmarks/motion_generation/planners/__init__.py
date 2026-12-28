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

"""Planner and controller registries for Motion Generation Benchmark."""

from __future__ import annotations

from ..config import MethodSpec
from .base import OfflinePlanner, OnlineController, PlannerContext
from .curobo import CuroboOfflinePlanner
from .nmg import NmgOfflinePlanner, NmgOnlineController
from .servo import DlsServoOnlineController
from .toppra import ToppraOfflinePlanner

__all__ = [
    "CuroboOfflinePlanner",
    "DlsServoOnlineController",
    "NmgOfflinePlanner",
    "NmgOnlineController",
    "OfflinePlanner",
    "OnlineController",
    "PlannerContext",
    "ToppraOfflinePlanner",
    "create_offline_planner",
    "create_online_controller",
    "register_offline_planner",
    "register_online_controller",
]

_OFFLINE_REGISTRY: dict[str, type[OfflinePlanner]] = {
    "nmg_offline": NmgOfflinePlanner,
    "nmg_nominal": NmgOfflinePlanner,
    "toppra": ToppraOfflinePlanner,
    "curobo": CuroboOfflinePlanner,
}

_ONLINE_REGISTRY: dict[str, type[OnlineController]] = {
    "nmg_online": NmgOnlineController,
    "dls_servo": DlsServoOnlineController,
}


def register_offline_planner(name: str, cls: type[OfflinePlanner]) -> None:
    if not name or not issubclass(cls, OfflinePlanner):
        raise ValueError("Invalid offline planner registration")
    _OFFLINE_REGISTRY[name] = cls


def register_online_controller(name: str, cls: type[OnlineController]) -> None:
    if not name or not issubclass(cls, OnlineController):
        raise ValueError("Invalid online controller registration")
    _ONLINE_REGISTRY[name] = cls


def create_offline_planner(spec: MethodSpec, context: PlannerContext) -> OfflinePlanner:
    if spec.adapter not in _OFFLINE_REGISTRY:
        raise ValueError(
            f"Unknown offline adapter {spec.adapter!r}; available: {sorted(_OFFLINE_REGISTRY)}"
        )
    return _OFFLINE_REGISTRY[spec.adapter](spec, context)


def create_online_controller(
    spec: MethodSpec, context: PlannerContext
) -> OnlineController:
    if spec.adapter not in _ONLINE_REGISTRY:
        raise ValueError(
            f"Unknown online adapter {spec.adapter!r}; available: {sorted(_ONLINE_REGISTRY)}"
        )
    return _ONLINE_REGISTRY[spec.adapter](spec, context)
