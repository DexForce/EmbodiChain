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
"""Differentiable velocity locomotion environments, task specs, rewards, and actuators."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .spec import (
    DEFAULT_EVAL_INTERVAL_STEPS,
    DEFAULT_TOTAL_STEPS,
    CommandSpec,
    DRSpec,
    LocoTaskSpec,
    RewardSpec,
)

if TYPE_CHECKING:
    from .env import IsaacVelocityDiffEnv
    from .rewards import (
        compute_diff_smooth_v2_terms,
        compute_smooth_reward,
        resolve_quad_diagonal_pairs,
    )
    from .robots import TASK_REGISTRY, get_task_spec, list_tasks


def __getattr__(name: str) -> Any:
    """Defer heavy simulator/tensor imports while reading the task registry offline."""
    if name == "IsaacVelocityDiffEnv":
        from . import env

        return env.IsaacVelocityDiffEnv
    if name in {"TASK_REGISTRY", "get_task_spec", "list_tasks"}:
        from . import robots

        return getattr(robots, name)
    if name in {
        "compute_diff_smooth_v2_terms",
        "compute_smooth_reward",
        "resolve_quad_diagonal_pairs",
    }:
        from . import rewards

        return getattr(rewards, name)
    raise AttributeError(name)


__all__ = [
    "CommandSpec",
    "DEFAULT_EVAL_INTERVAL_STEPS",
    "DEFAULT_TOTAL_STEPS",
    "DRSpec",
    "IsaacVelocityDiffEnv",
    "LocoTaskSpec",
    "RewardSpec",
    "TASK_REGISTRY",
    "compute_diff_smooth_v2_terms",
    "compute_smooth_reward",
    "get_task_spec",
    "list_tasks",
    "resolve_quad_diagonal_pairs",
]
