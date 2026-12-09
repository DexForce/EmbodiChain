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
from typing import Any

__all__ = [
    "register_planner_type",
    "planner_type_names",
    "resolve_planner_type",
    "register_neural_provider",
    "create_neural_provider",
    "neural_provider_names",
]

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
    _PLANNERS[name] = (planner_class, planner_cfg_class)


def planner_type_names() -> tuple[str, ...]:
    """List supported planner keys without importing a simulator."""
    return tuple(sorted(_PLANNERS))


def resolve_planner_type(name: str) -> tuple[type, type]:
    """Resolve a registered planner and its configuration class lazily."""
    if name not in _PLANNERS:
        raise ValueError(f"Unknown planner {name!r}; supported: {planner_type_names()}")

    def resolve(value: Any) -> type:
        if isinstance(value, str):
            module, attr = value.split(":")
            return getattr(import_module(module), attr)
        return value

    return tuple(resolve(value) for value in _PLANNERS[name])


def register_neural_provider(name: str, factory: Callable[..., Any]) -> None:
    """Register a factory accepting ``(config, *, device)``; reject accidental replacement."""
    if not isinstance(name, str) or not name or not callable(factory):
        raise TypeError("Provider registration requires a nonempty name and callable")
    if name in _PROVIDERS and _PROVIDERS[name] is not factory:
        raise ValueError(f"Neural provider {name!r} is already registered")
    _PROVIDERS[name] = factory


def neural_provider_names() -> tuple[str, ...]:
    """List installed entry-point and explicitly registered provider names."""
    return tuple(
        sorted(
            set(_PROVIDERS)
            | {
                entry.name
                for entry in metadata.entry_points(group="embodichain.neural_providers")
            }
        )
    )


def create_neural_provider(
    name: str, config: Mapping[str, object], *, device: Any
) -> Any:
    """Construct an optional provider, importing its package only when requested."""
    if not isinstance(config, Mapping):
        raise TypeError("provider_config must be a mapping")
    factory = _PROVIDERS.get(name)
    if factory is None:
        candidates = [
            entry
            for entry in metadata.entry_points(group="embodichain.neural_providers")
            if entry.name == name
        ]
        if len(candidates) > 1:
            raise ValueError(f"Multiple entry points claim neural provider {name!r}")
        if candidates:
            factory = candidates[0].load()
            register_neural_provider(name, factory)
    if factory is None:
        raise RuntimeError(
            f"Neural provider {name!r} is unavailable. Install its provider package or call register_neural_provider before constructing NeuralPlanner."
        )
    return factory(deepcopy(dict(config)), device=device)
