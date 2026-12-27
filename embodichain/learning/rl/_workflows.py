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

"""Resolve task-owned orchestration without importing optional tasks in the SDK."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from types import ModuleType
from importlib import import_module
from typing import Any

__all__: list[str] = []

_PROVIDERS: dict[str, str] = {}
_PRESETS: dict[str, Callable[[], Iterable[str]]] = {}


def register_workflow(
    name: str, module: str, *, presets: Callable[[], Iterable[str]] | None = None
) -> None:
    """Associate a registered policy family with a lazy train/evaluate provider."""
    key = name.lower()
    if _PROVIDERS.setdefault(key, module) != module:
        raise ValueError(f"Conflicting RL workflow registration for {name!r}")
    if presets is not None:
        _PRESETS[key] = presets


def resolve_workflow(config: dict[str, Any]) -> ModuleType | None:
    """Only explicit workflow blocks select a task-owned training loop."""
    trainer = config.get("trainer", {})
    if "workflow" not in config and "workflow" not in trainer:
        return None
    if "workflow" in config and "workflow" in trainer:
        raise ValueError("Specify only one workflow block")
    workflow = config.get("workflow", trainer.get("workflow"))
    if not isinstance(workflow, dict):
        raise ValueError("Expected a workflow mapping")
    name = str(config.get("policy", {}).get("name", "")).lower()
    if name not in _PROVIDERS:
        from embodichain.lab.gym.utils.registration import discover_task_packages

        discover_task_packages()
    if not name:
        preset = workflow.get("preset")
        matches = [key for key, choices in _PRESETS.items() if preset in choices()]
        if len(matches) != 1:
            raise ValueError(
                f"Specify policy.name to resolve workflow preset {preset!r}"
            )
        name = matches[0]
    if name not in _PROVIDERS:
        raise ValueError(
            f"No training workflow registered for policy {name!r}. Check installed task extensions."
        )
    return import_module(_PROVIDERS[name])
