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

"""Public, simulator-free planner and neural-provider factory registration."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from importlib import import_module, metadata
import inspect
from threading import RLock
from typing import Any

__all__ = [
    "register_planner_type",
    "planner_type_names",
    "resolve_planner_type",
    "register_neural_provider",
    "create_neural_provider",
    "neural_provider_names",
]

_REGISTRY_LOCK = RLock()
_PLANNERS: dict[str, tuple[Any, Any]] = {
    name: (
        f"embodichain.lab.sim.motion.planners.{module}:{kind}",
        f"embodichain.lab.sim.motion.planners.{module}:{kind}Cfg",
    )
    for name, module, kind in (
        ("toppra", "toppra_planner", "ToppraPlanner"),
        ("trapezoidal", "trapezoidal_planner", "TrapezoidalPlanner"),
        ("neural", "neural_planner", "NeuralPlanner"),
        ("curobo", "curobo.curobo_planner", "CuroboPlanner"),
    )
}
_PROVIDERS: dict[str, Callable[..., Any]] = {}
_BUILTIN_PROVIDERS: dict[str, str] = {
    "nmg": "embodichain.learning.inference.nmg._provider:create_provider",
}


def _same_factory(existing: Callable[..., Any], candidate: Callable[..., Any]) -> bool:
    if existing is candidate:
        return True
    if inspect.ismethod(existing) and inspect.ismethod(candidate):
        return existing == candidate
    return False


def _resolve_target(value: Any) -> Any:
    if isinstance(value, str):
        module, attr = value.split(":")
        return getattr(import_module(module), attr)
    return value


def register_planner_type(
    name: str, planner_class: type, planner_cfg_class: type
) -> None:
    """Register a concrete planner/config pair shared by all public frontends."""
    if (
        not isinstance(name, str)
        or not name
        or not isinstance(planner_class, type)
        or not isinstance(planner_cfg_class, type)
    ):
        raise TypeError("Planner registration requires a nonempty name and two classes")
    with _REGISTRY_LOCK:
        _PLANNERS[name] = (planner_class, planner_cfg_class)


def planner_type_names() -> tuple[str, ...]:
    """List supported planner keys without importing a simulator."""
    with _REGISTRY_LOCK:
        return tuple(sorted(_PLANNERS))


def resolve_planner_type(name: str) -> tuple[type, type]:
    """Resolve a registered planner and its configuration class lazily."""
    with _REGISTRY_LOCK:
        if name not in _PLANNERS:
            raise ValueError(
                f"Unknown planner {name!r}; supported: {planner_type_names()}"
            )
        entry = _PLANNERS[name]
    return (_resolve_target(entry[0]), _resolve_target(entry[1]))


def register_neural_provider(name: str, factory: Callable[..., Any]) -> None:
    """Register a factory accepting ``(config, *, device)``; reject accidental replacement."""
    if not isinstance(name, str) or not name or not callable(factory):
        raise TypeError("Provider registration requires a nonempty name and callable")
    with _REGISTRY_LOCK:
        if name in _PROVIDERS and not _same_factory(_PROVIDERS[name], factory):
            raise ValueError(f"Neural provider {name!r} is already registered")
        _PROVIDERS[name] = factory


def neural_provider_names() -> tuple[str, ...]:
    """List built-in, entry-point, and explicitly registered provider names."""
    with _REGISTRY_LOCK:
        registered = set(_PROVIDERS)
    discovered = {
        entry.name
        for entry in metadata.entry_points(group="embodichain.neural_providers")
    }
    return tuple(sorted(registered | discovered | set(_BUILTIN_PROVIDERS)))


def create_neural_provider(
    name: str, config: Mapping[str, object], *, device: Any
) -> Any:
    """Construct a neural provider from explicit registrations, built-ins, or entry points."""
    if not isinstance(name, str) or not name:
        raise ValueError("Neural provider name must be a nonempty string")
    if not isinstance(config, Mapping):
        raise TypeError("provider_config must be a mapping")
    with _REGISTRY_LOCK:
        factory = _PROVIDERS.get(name)
    if factory is None and name in _BUILTIN_PROVIDERS:
        factory = _resolve_target(_BUILTIN_PROVIDERS[name])
    if factory is None:
        candidates = [
            entry
            for entry in metadata.entry_points(group="embodichain.neural_providers")
            if entry.name == name
        ]
        if len(candidates) > 1:
            raise ValueError(f"Multiple entry points claim neural provider {name!r}")
        if candidates:
            loaded = candidates[0].load()
            register_neural_provider(name, loaded)
            with _REGISTRY_LOCK:
                factory = _PROVIDERS[name]
    if factory is None:
        raise RuntimeError(
            f"Neural provider {name!r} is unavailable. Install its provider package or call register_neural_provider before constructing NeuralPlanner."
        )
    return factory(deepcopy(dict(config)), device=device)
