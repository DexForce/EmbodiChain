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
"""Differentiable locomotion benchmark package for DexSim + EmbodiChain."""

from __future__ import annotations

from typing import Any

__all__ = [
    "CONFIGS_ROOT",
    "DIFF_LOCO_ROOT",
    "LocoTaskSpec",
    "TASK_REGISTRY",
    "get_task_spec",
    "list_algorithm_configs",
    "list_suite_configs",
    "list_tasks",
    "load_algorithm_config",
    "load_suite_config",
    "load_task_configs",
    "resolve_train_defaults",
]


def __getattr__(name: str) -> Any:
    """Resolve package shortcuts without loading task data for policy updates."""
    if name in {"TASK_REGISTRY", "LocoTaskSpec", "get_task_spec", "list_tasks"}:
        from .envs import robots

        return getattr(robots, name)
    if name in __all__:
        from . import config

        return getattr(config, name)
    raise AttributeError(name)
